"""
Day 10: Diagnose, tune and properly benchmark the Triton matmul on a T4.

  Exp A  Diagnosis: for each tile config, print registers, spills, shared memory and whether the
         compiled code contains tensor-core (mma) instructions. Find out WHY big tiles collapsed.
  Exp B  Auto-tuning: let Triton pick the best config per problem size and compare with cuBLAS
         for the batching sweep (M tokens through a 4096 x 4096 weight matrix).
  Exp C  Sustained vs burst: does the T4 slow down on long runs? (clock, power, temperature)
Results go to results/ (CSV table + one picture).
"""
import csv
import os
import subprocess
import time

os.environ["TRITON_PRINT_AUTOTUNING"] = "1"      # print the winner of every auto-tune (set BEFORE importing triton)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import triton
import triton.language as tl

assert torch.cuda.is_available(), "Turn on the GPU (T4) in the Kaggle settings first."
DEVICE = "cuda"
torch.manual_seed(0)
print("GPU   :", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
print("torch :", torch.__version__, "| triton:", triton.__version__)
os.makedirs("results", exist_ok=True)

REGS_PER_SM = 65536          # T4: 65,536 registers per SM (Day 1 memory ladder)
MAX_THREADS_PER_SM = 1024    # T4: up to 1,024 resident threads per SM
ROAD_SPEED = 242e9           # measured copy speed on Day 2 (bytes/s)


# ------------------------------------------------------------------
# The same tiled matmul kernel as Day 9 (plain version, settings given at launch)
# ------------------------------------------------------------------
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_K), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_K) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# ------------------------------------------------------------------
# The same kernel again, but Triton tries many configs and keeps the fastest
# ------------------------------------------------------------------
TUNE_TUPLES = [  # BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages
    (16, 16, 16, 1, 2), (16, 64, 32, 2, 2), (16, 128, 32, 4, 2),
    (32, 32, 32, 2, 2), (32, 64, 32, 2, 2), (32, 128, 32, 4, 2),
    (64, 64, 16, 4, 2), (64, 64, 32, 4, 2), (64, 64, 32, 4, 3),
    (64, 128, 32, 4, 2), (64, 128, 32, 8, 2),
    (128, 64, 32, 4, 2), (128, 128, 32, 8, 2),
]
TUNE_CONFIGS = [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
                for (bm, bn, bk, w, s) in TUNE_TUPLES]


@triton.autotune(configs=TUNE_CONFIGS, key=["M", "N", "K"])
@triton.jit
def matmul_kernel_tuned(a_ptr, b_ptr, c_ptr, M, N, K,
                        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_K), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_K) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def launch_plain(a, b, c, bm, bn, bk, warps, stages):
    M, K = a.shape
    _, N = b.shape
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    return matmul_kernel[grid](a, b, c, M, N, K,
                               a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                               BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps, num_stages=stages)


def launch_tuned(a, b, c):
    M, K = a.shape
    _, N = b.shape
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]), triton.cdiv(N, META["BLOCK_N"]))
    matmul_kernel_tuned[grid](a, b, c, M, N, K,
                              a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1))


def bench(fn, warmup=25, rep=100):
    # median (not mean): one slow outlier cannot spoil it. do_bench also clears the L2 cache before each run.
    return triton.testing.do_bench(fn, warmup=warmup, rep=rep, return_mode="median")


def tflops(M, N, K, ms):
    return 2 * M * N * K / (ms * 1e-3) / 1e12


def kernel_info(compiled):
    """Registers, spills, shared memory, tensor-core instruction count, local-memory (spill) traffic."""
    regs = getattr(compiled, "n_regs", None)
    spills = getattr(compiled, "n_spills", None)
    shared = getattr(getattr(compiled, "metadata", None), "shared", None)
    try:
        ptx = compiled.asm["ptx"]
    except Exception:
        ptx = ""
    n_mma = ptx.count("mma.sync") + ptx.count("wmma.mma")
    n_local = ptx.count("st.local") + ptx.count("ld.local")
    return regs, spills, shared, n_mma, n_local, len(ptx) > 0


rows = []


def record(exp, setting, ms=0.0, tf=0.0, gb_s=0.0, regs="", spills="", mma="", note=""):
    rows.append({"experiment": exp, "setting": setting, "ms": round(ms, 4), "TFLOPs": round(tf, 2),
                 "GB_per_s": round(gb_s, 1), "regs": regs, "spills": spills, "mma_instr": mma, "note": note})


# ------------------------------------------------------------------
# Correctness (tuned kernel, including odd shapes)
# ------------------------------------------------------------------
print("\n=== Correctness of the tuned kernel (relative error; below 0.01 is fine for fp16) ===")
for (M, N, K) in [(1000, 1100, 900), (33, 4096, 4096)]:
    a = torch.randn(M, K, device=DEVICE, dtype=torch.float16)
    b = torch.randn(K, N, device=DEVICE, dtype=torch.float16)
    c = torch.empty(M, N, device=DEVICE, dtype=torch.float16)
    launch_tuned(a, b, c)
    ref = a.float() @ b.float()
    err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
    print(f"  M={M:5d} N={N:5d} K={K:5d} -> relative error {err:.5f} -> {'OK' if err < 0.01 else 'BAD'}")

# ------------------------------------------------------------------
# Experiment A: diagnosis of the tile configs at 4096^3 fp16
# ------------------------------------------------------------------
print("\n=== Experiment A: why did big tiles collapse? (4096 x 4096 x 4096, fp16) ===")
S = 4096
a = torch.randn(S, S, device=DEVICE, dtype=torch.float16)
b = torch.randn(S, S, device=DEVICE, dtype=torch.float16)
c = torch.empty(S, S, device=DEVICE, dtype=torch.float16)
ms_cublas = bench(lambda: torch.matmul(a, b))
tf_cublas = tflops(S, S, S, ms_cublas)
record("A_diag", "cuBLAS", ms_cublas, tf_cublas)
print(f"cuBLAS: {ms_cublas:.2f} ms | {tf_cublas:.2f} TFLOP/s\n")

DIAG = [  # BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages
    (16, 16, 16, 1, 2), (32, 32, 32, 2, 2),
    (64, 64, 16, 4, 2), (64, 64, 32, 4, 2), (64, 64, 64, 4, 2), (64, 64, 32, 4, 3),
    (64, 128, 32, 4, 2), (64, 128, 32, 8, 2), (64, 128, 16, 8, 2),
    (128, 128, 32, 8, 2), (128, 128, 16, 8, 2),
]
header = (f"{'tile':>13} {'warps':>5} {'stg':>3} | {'regs':>4} {'spill':>5} {'smemKB':>6} {'mma':>5} {'localops':>8} "
          f"| {'thr/SM':>6} | {'ms':>8} {'TFLOP/s':>8} {'%cuBLAS':>8}")
print(header)
print("-" * len(header))
d_names, d_tf, d_regs = [], [], []
for (bm, bn, bk, w, st) in DIAG:
    name = f"{bm}x{bn}x{bk}"
    try:
        compiled = launch_plain(a, b, c, bm, bn, bk, w, st)
        regs, spills, shared, n_mma, n_local, ok_ptx = kernel_info(compiled)
        ms = bench(lambda: launch_plain(a, b, c, bm, bn, bk, w, st))
        tf = tflops(S, S, S, ms)
        thr = min(MAX_THREADS_PER_SM, REGS_PER_SM // regs) if regs else -1
        print(f"{name:>13} {w:>5} {st:>3} | {str(regs):>4} {str(spills):>5} "
              f"{(shared / 1024 if shared else 0):>6.1f} {n_mma:>5} {n_local:>8} | {thr:>6} | "
              f"{ms:>8.2f} {tf:>8.2f} {100 * tf / tf_cublas:>7.1f}%")
        d_names.append(f"{name}\nw{w}s{st}")
        d_tf.append(tf)
        d_regs.append(regs)
        record("A_diag", f"{name} w{w} s{st}", ms, tf, regs=regs, spills=spills, mma=n_mma,
               note=f"smemKB={(shared or 0) / 1024:.1f} localops={n_local}")
    except Exception as e:
        print(f"{name:>13} {w:>5} {st:>3} | skipped: {str(e)[:70]}")
print("\nHow to read: regs = registers per thread | spill = bytes pushed out of registers into slow local memory")
print("mma = tensor-core instructions found in the compiled code (0 means NO tensor cores) | localops = local-memory loads/stores")
print("thr/SM = how many threads fit on one SM given the register use (T4: 65,536 registers, max 1,024 threads)")
del a, b, c

# ------------------------------------------------------------------
# Experiment B: auto-tuned Triton vs cuBLAS, batching sweep
# ------------------------------------------------------------------
print("\n=== Experiment B: auto-tuned Triton vs cuBLAS, M tokens through a 4096 x 4096 weight matrix (fp16) ===")
print("(each new M triggers an auto-tune: Triton tries every config. This takes a few minutes in total.)\n")
K = N = 4096
W = torch.randn(K, N, device=DEVICE, dtype=torch.float16)
Ms = [1, 16, 64, 128, 256, 1024, 4096]
b_M, b_tri, b_cub = [], [], []
for M in Ms:
    X = torch.randn(M, K, device=DEVICE, dtype=torch.float16)
    Y = torch.empty(M, N, device=DEVICE, dtype=torch.float16)
    launch_tuned(X, W, Y)                      # first call = auto-tune for this M
    best = matmul_kernel_tuned.best_config
    err = ((Y.float() - X.float() @ W.float()).abs().max() / (X.float() @ W.float()).abs().max()).item()
    ms_tri = bench(lambda: launch_tuned(X, W, Y))
    ms_cub = bench(lambda: torch.matmul(X, W))
    bytes_moved = (K * N + M * K + M * N) * 2
    gb = bytes_moved / (ms_tri * 1e-3) / 1e9
    tf = tflops(M, N, K, ms_tri)
    ratio = ms_cub / ms_tri                    # 1.0 = as fast as cuBLAS; 0.5 = twice as slow
    b_M.append(M)
    b_tri.append(ms_tri)
    b_cub.append(ms_cub)
    cfg = f"{best.kwargs} warps={best.num_warps} stages={best.num_stages}"
    record("B_tuned", f"M={M}", ms_tri, tf, gb, note=f"cublas_ms={ms_cub:.4f} speed_vs_cublas={ratio:.2f} err={err:.5f} best={cfg}")
    print(f"M={M:5d} | triton {ms_tri:8.3f} ms | cuBLAS {ms_cub:8.3f} ms | triton speed = {100 * ratio:5.1f}% of cuBLAS"
          f" | {tf:6.2f} TFLOP/s | {gb:6.1f} GB/s ({100 * gb * 1e9 / ROAD_SPEED:5.1f}% of road speed) | err {err:.4f}")
    print(f"        best config: {cfg}")
    del X, Y
del W

# ------------------------------------------------------------------
# Experiment C: sustained vs burst (does the T4 slow down on long runs? or is it the matrix SHAPE?)
# ------------------------------------------------------------------
print("\n=== Experiment C: sustained vs burst, long back-to-back loops of cuBLAS fp16 matmuls ===")


def smi_line():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu",
             "--format=csv,noheader"], text=True, timeout=10)
        return out.strip()
    except Exception as e:
        return f"nvidia-smi unavailable ({type(e).__name__})"


def throttle_reasons():
    try:
        out = subprocess.check_output(["nvidia-smi", "-q", "-d", "PERFORMANCE"], text=True, timeout=10)
        active = [ln.strip() for ln in out.splitlines() if ln.strip().endswith(": Active")]
        return active if active else ["none active"]
    except Exception as e:
        return [f"unavailable ({type(e).__name__})"]


def sustained(label, x, y, per, n_chunks=120):
    """Run n_chunks x per matmuls back to back; return TFLOP/s of every chunk. Sample the GPU state while it works."""
    Mx, Kx = x.shape
    Nx = y.shape[1]
    torch.matmul(x, y)
    torch.cuda.synchronize()
    time.sleep(5)                                   # let the GPU rest first
    print(f"\n[{label}] idle (sm clock MHz, max clock, power W, power limit W, temp C): {smi_line()}")
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_chunks)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_chunks)]
    t0 = time.time()
    for i in range(n_chunks):
        starts[i].record()
        for _ in range(per):
            torch.matmul(x, y)
        ends[i].record()
    samples = []
    while not ends[-1].query():                     # the GPU is busy; sample its state while it works
        samples.append((time.time() - t0, smi_line(), throttle_reasons()))
        time.sleep(0.3)
    torch.cuda.synchronize()
    tf = [2 * Mx * Nx * Kx * per / (starts[i].elapsed_time(ends[i]) * 1e-3) / 1e12 for i in range(n_chunks)]
    for (t, line, why) in samples[:: max(1, len(samples) // 6)]:
        print(f"  t={t:4.1f}s  {line}  | throttle: {', '.join(why)}")
    first, last = sum(tf[:5]) / 5, sum(tf[-20:]) / 20
    print("  TFLOP/s per chunk (chunk index: value): " +
          " | ".join(f"{i}: {tf[i]:.1f}" for i in [0, 1, 2, 5, 10, 20, 40, 60, 80, 100, n_chunks - 1]))
    print(f"  first 5 chunks average {first:.2f} TFLOP/s | last 20 chunks average {last:.2f} TFLOP/s "
          f"| change {100 * (last - first) / first:+.1f}%")
    record("C_sustained", f"{label}: first 5 chunks", tf=first)
    record("C_sustained", f"{label}: last 20 chunks", tf=last)
    return tf


a = torch.randn(S, S, device=DEVICE, dtype=torch.float16)
b = torch.randn(S, S, device=DEVICE, dtype=torch.float16)
chunk_big = sustained("4096x4096x4096", a, b, per=10)                 # each chunk about 65 ms
time.sleep(15)                                                         # cool down between the two tests
x256 = torch.randn(256, K, device=DEVICE, dtype=torch.float16)
w = torch.randn(K, N, device=DEVICE, dtype=torch.float16)
chunk_256 = sustained("M=256 x 4096 x 4096", x256, w, per=250)         # each chunk about 65 ms
N_CHUNKS = len(chunk_big)
del a, b, x256, w

# ------------------------------------------------------------------
# Save table and picture
# ------------------------------------------------------------------
with open("results/day10_results.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=["experiment", "setting", "ms", "TFLOPs", "GB_per_s", "regs", "spills", "mma_instr", "note"])
    wr.writeheader()
    wr.writerows(rows)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes[0][0].bar(range(len(d_tf)), d_tf)
axes[0][0].set_xticks(range(len(d_tf)))
axes[0][0].set_xticklabels(d_names, fontsize=7)
axes[0][0].axhline(tf_cublas, linestyle="--", color="gray")
axes[0][0].set_title("A: Triton configs vs speed (dashed = cuBLAS)")
axes[0][0].set_ylabel("TFLOP/s")

pts = [(r, t, n) for r, t, n in zip(d_regs, d_tf, d_names) if r]
if pts:
    axes[0][1].scatter([p[0] for p in pts], [p[1] for p in pts])
    for r, t, n in pts:
        axes[0][1].annotate(n.replace("\n", " "), (r, t), fontsize=6)
axes[0][1].set_yscale("log")
axes[0][1].set_title("A: registers per thread vs speed")
axes[0][1].set_xlabel("registers per thread")
axes[0][1].set_ylabel("TFLOP/s (log)")

axes[1][0].loglog(b_M, b_tri, "o-", label="Triton (auto-tuned)")
axes[1][0].loglog(b_M, b_cub, "s--", label="cuBLAS")
axes[1][0].set_title("B: time vs M (lower is better)")
axes[1][0].set_xlabel("M (tokens in the batch)")
axes[1][0].set_ylabel("ms")
axes[1][0].legend()

axes[1][1].plot(range(N_CHUNKS), chunk_big, label="4096x4096x4096")
axes[1][1].plot(range(N_CHUNKS), chunk_256, label="M=256 x 4096 x 4096")
axes[1][1].legend()
axes[1][1].set_title("C: speed over a long run (cuBLAS)")
axes[1][1].set_xlabel("chunk (about 65 ms each)")
axes[1][1].set_ylabel("TFLOP/s")

plt.tight_layout()
plt.savefig("results/day10_plots.png", dpi=150)
print("\nSaved: results/day10_results.csv and results/day10_plots.png")
