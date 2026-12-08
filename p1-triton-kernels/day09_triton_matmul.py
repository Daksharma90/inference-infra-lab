"""
Day 9: Matrix multiplication on a T4.
  - A Triton "tiled" matmul kernel (each program computes one tile of the answer)
  - Experiment A: tile size sweep at 4096 x 4096 x 4096 (fp16) vs cuBLAS (torch.matmul)
  - Experiment B: the LLM batching experiment: (M x 4096) @ (4096 x 4096) for M = 1 ... 4096
  - Experiment C: fp32 (CUDA cores) vs fp16 (tensor cores)
Results go to results/ (CSV table + one picture).
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import triton
import triton.language as tl

assert torch.cuda.is_available(), "Turn on the GPU (T4) in the Kaggle settings first."
DEVICE = "cuda"
torch.manual_seed(0)
print("GPU   :", torch.cuda.get_device_name(0))
print("torch :", torch.__version__, "| triton:", triton.__version__)
os.makedirs("results", exist_ok=True)


# ------------------------------------------------------------------
# Tiled matmul: each program computes ONE BLOCK_M x BLOCK_N tile of C.
# It walks along K, loading a tile of A and a tile of B each step.
# ------------------------------------------------------------------
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(axis=0)                              # which tile row?
    pid_n = tl.program_id(axis=1)                              # which tile column?
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)       # running total, kept in fp32
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_K), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_K) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)                                    # tensor cores multiply the two tiles
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def triton_matmul(a, b, c, bm, bn, bk, warps, stages):
    M, K = a.shape
    _, N = b.shape
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    matmul_kernel[grid](a, b, c, M, N, K,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps, num_stages=stages)


def bench(fn):
    return triton.testing.do_bench(fn)          # milliseconds


def tflops(M, N, K, ms):
    return 2 * M * N * K / (ms * 1e-3) / 1e12


rows = []


def record(exp, setting, ms, tf, gb_s=0.0, note=""):
    rows.append({"experiment": exp, "setting": setting, "ms": round(ms, 4),
                 "TFLOPs": round(tf, 2), "GB_per_s": round(gb_s, 1), "note": note})


# ------------------------------------------------------------------
# Check 1: correctness, including shapes that are not multiples of the tile
# ------------------------------------------------------------------
print("\n=== Correctness (relative error vs fp32 reference; below 0.01 is fine for fp16) ===")
for (M, N, K) in [(1000, 1100, 900), (512, 512, 512), (33, 4096, 4096)]:
    a = torch.randn(M, K, device=DEVICE, dtype=torch.float16)
    b = torch.randn(K, N, device=DEVICE, dtype=torch.float16)
    c = torch.empty(M, N, device=DEVICE, dtype=torch.float16)
    triton_matmul(a, b, c, 64, 64, 32, 4, 2)
    ref = a.float() @ b.float()
    err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
    print(f"  M={M:5d} N={N:5d} K={K:5d} -> relative error {err:.5f} -> {'OK' if err < 0.01 else 'BAD'}")

# ------------------------------------------------------------------
# Experiment A: tile size sweep, 4096 x 4096 x 4096 fp16
# ------------------------------------------------------------------
print("\n=== Experiment A: tile sizes, 4096 x 4096 x 4096, fp16 ===")
S = 4096
a = torch.randn(S, S, device=DEVICE, dtype=torch.float16)
b = torch.randn(S, S, device=DEVICE, dtype=torch.float16)
c = torch.empty(S, S, device=DEVICE, dtype=torch.float16)

ms_cublas = bench(lambda: torch.matmul(a, b))
tf_cublas = tflops(S, S, S, ms_cublas)
record("A_tiles", "cuBLAS (torch.matmul)", ms_cublas, tf_cublas)
print(f"cuBLAS (torch.matmul): {ms_cublas:7.2f} ms | {tf_cublas:6.2f} TFLOP/s")

configs = [  # BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages
    (16, 16, 16, 1, 2),
    (32, 32, 32, 2, 2),
    (64, 64, 32, 4, 2),
    (64, 128, 32, 4, 2),
    (128, 64, 32, 4, 2),
    (128, 128, 32, 8, 2),
]
a_names, a_tf = [], []
for (bm, bn, bk, w, st) in configs:
    name = f"{bm}x{bn}x{bk}"
    try:
        ms = bench(lambda: triton_matmul(a, b, c, bm, bn, bk, w, st))
        tf = tflops(S, S, S, ms)
        intensity = bm * bn / (bm + bn)          # fp16: flops per byte loaded, per tile
        a_names.append(name)
        a_tf.append(tf)
        record("A_tiles", f"triton {name}", ms, tf, note=f"tile intensity {intensity:.1f}")
        print(f"tile {name:10s} warps {w} | {ms:8.2f} ms | {tf:6.2f} TFLOP/s | "
              f"{100 * tf / tf_cublas:5.1f}% of cuBLAS | tile intensity {intensity:5.1f} flops/byte")
    except Exception as e:
        print(f"tile {name:10s} skipped: {str(e)[:80]}")
del a, b, c

# ------------------------------------------------------------------
# Experiment B: the LLM batching experiment (cuBLAS, fp16)
# Weights W are 4096 x 4096; X holds M tokens. y = X @ W
# ------------------------------------------------------------------
print("\n=== Experiment B: M tokens through one 4096 x 4096 weight matrix (fp16, cuBLAS) ===")
K = N = 4096
W = torch.randn(K, N, device=DEVICE, dtype=torch.float16)
Ms = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
b_M, b_ms, b_tf = [], [], []
t1 = None
for M in Ms:
    X = torch.randn(M, K, device=DEVICE, dtype=torch.float16)
    ms = bench(lambda: torch.matmul(X, W))
    tf = tflops(M, N, K, ms)
    bytes_moved = (K * N + M * K + M * N) * 2
    gb = bytes_moved / (ms * 1e-3) / 1e9
    intensity = 2 * M * N * K / bytes_moved
    if t1 is None:
        t1 = ms
    rel_throughput = (M / ms) / (1 / t1)          # tokens per second vs M=1
    b_M.append(M)
    b_ms.append(ms)
    b_tf.append(tf)
    record("B_batch", f"M={M}", ms, tf, gb, f"intensity {intensity:.1f}")
    print(f"M={M:5d} | {ms:7.3f} ms | {tf:6.2f} TFLOP/s | {gb:6.1f} GB/s | intensity {intensity:7.1f}"
          f" | throughput vs M=1: {rel_throughput:7.1f}x")
    del X

pred_ms = (K * N * 2) / (242e9) * 1000
print(f"\nPrediction for M=1: weights are {K * N * 2 / 1e6:.1f} MB -> at 242 GB/s about {pred_ms:.3f} ms")
del W

# ------------------------------------------------------------------
# Experiment C: fp32 (CUDA cores) vs fp16 (tensor cores), 4096^3
# ------------------------------------------------------------------
print("\n=== Experiment C: fp32 vs fp16 matmul, 4096 x 4096 x 4096 (cuBLAS) ===")
c_labels, c_tf = [], []
for dtype, label in [(torch.float32, "fp32 (CUDA cores)"), (torch.float16, "fp16 (tensor cores)")]:
    x = torch.randn(S, S, device=DEVICE, dtype=dtype)
    y = torch.randn(S, S, device=DEVICE, dtype=dtype)
    ms = bench(lambda: torch.matmul(x, y))
    tf = tflops(S, S, S, ms)
    c_labels.append(label)
    c_tf.append(tf)
    record("C_dtype", label, ms, tf)
    print(f"{label:22s}: {ms:8.2f} ms | {tf:6.2f} TFLOP/s")
    del x, y
print(f"fp16 is {c_tf[1] / c_tf[0]:.1f}x faster than fp32")

# ------------------------------------------------------------------
# Save table and picture
# ------------------------------------------------------------------
with open("results/day09_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["experiment", "setting", "ms", "TFLOPs", "GB_per_s", "note"])
    w.writeheader()
    w.writerows(rows)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes[0][0].bar(a_names, a_tf)
axes[0][0].axhline(tf_cublas, linestyle="--", color="gray")
axes[0][0].set_title("A: Triton tile size vs speed (dashed = cuBLAS)")
axes[0][0].set_ylabel("TFLOP/s")
axes[0][0].tick_params(axis="x", rotation=30)

axes[0][1].loglog(b_M, b_ms, "o-")
axes[0][1].set_title("B: time vs number of tokens M")
axes[0][1].set_xlabel("M (tokens in the batch)")
axes[0][1].set_ylabel("ms (lower is better)")

axes[1][0].semilogx(b_M, b_tf, "o-")
axes[1][0].set_title("B: calculating speed vs M")
axes[1][0].set_xlabel("M (tokens in the batch)")
axes[1][0].set_ylabel("TFLOP/s")

axes[1][1].bar(c_labels, c_tf)
axes[1][1].set_title("C: fp32 vs fp16 matmul (4096^3)")
axes[1][1].set_ylabel("TFLOP/s")

plt.tight_layout()
plt.savefig("results/day09_plots.png", dpi=150)
print("\nSaved: results/day09_results.csv and results/day09_plots.png")
