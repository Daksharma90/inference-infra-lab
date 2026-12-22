"""
Day 11: Profile. Look at the kernels from the inside.

Two modes:
  --mode bench   (Kaggle T4, no special permissions needed)
      1. Kernel 2: a fused RMSNorm + residual-add kernel in Triton, checked against PyTorch.
      2. GB/s sweep over hidden sizes 1k..16k: fused Triton vs eager PyTorch, against the T4 road speed.
      3. Machine-code (SASS) check of the compiled kernels: tensor-core (HMMA) vs ordinary maths (FFMA/HFMA2) vs spills (LDL/STL).
      4. torch.profiler tables: which GPU kernels actually ran, and for how long.
  --mode target  (used under Nsight Compute: `ncu ... python day11_profile.py --mode target --kernel ...`)
      Runs ONE kernel type a few times so that ncu can profile it.
Results go to results/.
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import tempfile

import torch
import triton
import triton.language as tl

ROAD_GBS_DEFAULT = 242.0   # measured copy speed of the Kaggle T4 (Day 2)


# ------------------------------------------------------------------
# Kernel 1 (same as Days 9 and 10): tiled matmul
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


def launch_matmul(a, b, c, bm, bn, bk, warps, stages):
    M, K = a.shape
    _, N = b.shape
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    return matmul_kernel[grid](a, b, c, M, N, K,
                               a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                               BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps, num_stages=stages)


# ------------------------------------------------------------------
# Kernel 2 (new): fused residual-add + RMSNorm.   h = x + res ;  y = h / rms(h) * w
# One program handles one row. Everything happens in ONE pass over memory:
# read x, read res, write h, write y  (4 tensors).
# ------------------------------------------------------------------
@triton.jit
def rmsnorm_residual_kernel(x_ptr, res_ptr, w_ptr, h_ptr, y_ptr, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    base = row.to(tl.int64) * n_cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    h16 = (x + r).to(tl.float16)                       # the new residual stream, rounded to fp16 like PyTorch does
    tl.store(h_ptr + base + offs, h16, mask=mask)
    hf = h16.to(tl.float32)
    var = tl.sum(hf * hf, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = hf * rstd * w
    tl.store(y_ptr + base + offs, y.to(tl.float16), mask=mask)


def launch_rms(x, res, w, h, y, eps=1e-6):
    rows, cols = x.shape
    block = triton.next_power_of_2(cols)
    warps = min(max(block // 256, 1), 8)
    return rmsnorm_residual_kernel[(rows,)](x, res, w, h, y, cols, eps, BLOCK=block, num_warps=warps)


def rms_eager(x, res, w, eps=1e-6):
    """The same maths written the normal PyTorch way: many small kernels, each one a full pass over memory."""
    h = x + res
    hf = h.float()
    y = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
    return h, y


def make_rms_inputs(cols, device="cuda"):
    rows = 2 ** 25 // cols                              # about 33.5 million numbers per tensor (67 MB in fp16)
    x = torch.randn(rows, cols, device=device, dtype=torch.float16)
    res = torch.randn(rows, cols, device=device, dtype=torch.float16)
    w = torch.randn(cols, device=device, dtype=torch.float16)
    h = torch.empty_like(x)
    y = torch.empty_like(x)
    return rows, x, res, w, h, y


# ------------------------------------------------------------------
# Machine-code check (SASS): what instructions did the compiler really emit?
# HMMA/IMMA = tensor core | FFMA/HFMA2 = ordinary CUDA-core multiply-add | LDL/STL = local memory (spills)
# ------------------------------------------------------------------
def sass_counts(compiled):
    cubin = compiled.asm["cubin"]
    tool = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")
    if not os.path.exists(tool):
        tool = shutil.which("cuobjdump")
    if not tool:
        raise RuntimeError("cuobjdump not found")
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(cubin)
        path = f.name
    try:
        out = subprocess.check_output([tool, "-sass", path], text=True, timeout=120)
    finally:
        os.unlink(path)
    ops = ["HMMA", "IMMA", "FFMA", "HFMA2", "LDG", "STG", "LDL", "STL"]
    return {op: len(re.findall(r"\b" + op + r"\b", out)) for op in ops}


def sass_line(label, compiled):
    try:
        c = sass_counts(compiled)
        verdict = "TENSOR CORES (HMMA/IMMA present)" if (c["HMMA"] + c["IMMA"]) > 0 else "NO tensor-core instructions"
        spill = " | SPILLS (LDL/STL present)" if (c["LDL"] + c["STL"]) > 0 else ""
        return (f"{label:<34} HMMA={c['HMMA']:<4} IMMA={c['IMMA']:<3} FFMA={c['FFMA']:<5} HFMA2={c['HFMA2']:<5} "
                f"LDG={c['LDG']:<4} STG={c['STG']:<3} LDL={c['LDL']:<4} STL={c['STL']:<4} -> {verdict}{spill}")
    except Exception as e:
        return f"{label:<34} SASS dump unavailable ({type(e).__name__}: {str(e)[:90]})"


# ------------------------------------------------------------------
# torch.profiler helper
# ------------------------------------------------------------------
def profiler_table(title, fn, n=3):
    from torch.profiler import profile, ProfilerActivity
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    avg = prof.key_averages()
    try:
        table = avg.table(sort_by="device_time_total", row_limit=10, max_name_column_width=70)
    except Exception:
        table = avg.table(sort_by="cuda_time_total", row_limit=10, max_name_column_width=70)
    return f"\n##### {title} ({n} calls)\n{table}\n"


# ------------------------------------------------------------------
# MODE: bench
# ------------------------------------------------------------------
def mode_bench(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("results", exist_ok=True)
    road = args.road_gbs
    print("GPU   :", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
    print("torch :", torch.__version__, "| triton:", triton.__version__)

    # ---- 1. correctness of the new kernel ----
    print("\n=== Kernel 2 correctness: fused residual-add + RMSNorm vs PyTorch ===")
    for cols in [1000, 4096, 8192]:                     # 1000 is not a power of two, on purpose
        rows = 64
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float16)
        res = torch.randn(rows, cols, device="cuda", dtype=torch.float16)
        w = torch.randn(cols, device="cuda", dtype=torch.float16)
        h = torch.empty_like(x)
        y = torch.empty_like(x)
        launch_rms(x, res, w, h, y)
        h_ref, y_ref = rms_eager(x, res, w)
        e_h = (h.float() - h_ref.float()).abs().max().item()
        e_y = (y.float() - y_ref.float()).abs().max().item()
        print(f"  hidden={cols:5d}  max error: residual {e_h:.5f} | output {e_y:.5f} -> {'OK' if max(e_h, e_y) < 0.02 else 'BAD'}")

    # ---- 2. bandwidth sweep ----
    print(f"\n=== Kernel 2 speed: GB/s vs hidden size (road speed {road:.0f} GB/s) ===")
    print("GB/s here counts only the MINIMUM bytes: read x, read res, write h, write y (fp16). Same number for both versions,")
    print("so a lower GB/s means the version moves extra bytes (extra passes over memory).\n")
    hdr = f"{'hidden':>7} {'rows':>7} | {'fused ms':>9} {'fused GB/s':>11} {'%road':>6} | {'eager ms':>9} {'eager GB/s':>11} {'%road':>6} | {'fused speedup':>13}"
    if args.with_compile:
        hdr += f" | {'compile ms':>10} {'GB/s':>7}"
    print(hdr)
    print("-" * len(hdr))
    rows_out, sizes, g_fused, g_eager, g_comp = [], [], [], [], []
    comp_fn = torch.compile(rms_eager, dynamic=False) if args.with_compile else None
    for cols in [1024, 2048, 4096, 8192, 16384]:
        rows, x, res, w, h, y = make_rms_inputs(cols)
        min_bytes = 4 * rows * cols * 2 + cols * 2
        ms_f = triton.testing.do_bench(lambda: launch_rms(x, res, w, h, y), warmup=25, rep=100, return_mode="median")
        ms_e = triton.testing.do_bench(lambda: rms_eager(x, res, w), warmup=25, rep=100, return_mode="median")
        gb_f = min_bytes / (ms_f * 1e-3) / 1e9
        gb_e = min_bytes / (ms_e * 1e-3) / 1e9
        line = (f"{cols:>7} {rows:>7} | {ms_f:>9.3f} {gb_f:>11.1f} {100 * gb_f / road:>5.0f}% | {ms_e:>9.3f} {gb_e:>11.1f} "
                f"{100 * gb_e / road:>5.0f}% | {ms_e / ms_f:>12.1f}x")
        row = {"hidden": cols, "rows": rows, "fused_ms": round(ms_f, 4), "fused_GBs": round(gb_f, 1),
               "eager_ms": round(ms_e, 4), "eager_GBs": round(gb_e, 1)}
        if args.with_compile:
            comp_fn(x, res, w)
            ms_c = triton.testing.do_bench(lambda: comp_fn(x, res, w), warmup=25, rep=100, return_mode="median")
            gb_c = min_bytes / (ms_c * 1e-3) / 1e9
            line += f" | {ms_c:>10.3f} {gb_c:>7.1f}"
            row.update({"compile_ms": round(ms_c, 4), "compile_GBs": round(gb_c, 1)})
            g_comp.append(gb_c)
        print(line)
        rows_out.append(row)
        sizes.append(cols)
        g_fused.append(gb_f)
        g_eager.append(gb_e)
        del x, res, w, h, y
        torch.cuda.empty_cache()

    with open("results/day11_rmsnorm.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        wr.writeheader()
        wr.writerows(rows_out)
    plt.figure(figsize=(8, 5))
    plt.plot(sizes, g_fused, "o-", label="fused Triton (1 kernel)")
    plt.plot(sizes, g_eager, "s--", label="eager PyTorch (many kernels)")
    if g_comp:
        plt.plot(sizes, g_comp, "^:", label="torch.compile")
    plt.axhline(road, color="gray", linestyle="--", label=f"road speed {road:.0f} GB/s")
    plt.xscale("log", base=2)
    plt.xlabel("hidden size")
    plt.ylabel("GB/s (minimum bytes / time)")
    plt.title("Fused residual-add + RMSNorm")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/day11_rmsnorm.png", dpi=150)

    # ---- 3. machine-code check ----
    print("\n=== Machine-code (SASS) check: what did the compiler really emit? ===")
    S = 2048
    a = torch.randn(S, S, device="cuda", dtype=torch.float16)
    b = torch.randn(S, S, device="cuda", dtype=torch.float16)
    c = torch.empty(S, S, device="cuda", dtype=torch.float16)
    lines = []
    for (bm, bn, bk, w_, st) in [(64, 64, 16, 4, 2), (64, 128, 32, 4, 2)]:
        comp = launch_matmul(a, b, c, bm, bn, bk, w_, st)
        lines.append(sass_line(f"Triton matmul {bm}x{bn}x{bk} w{w_}", comp))
    rows, x, res, w, h, y = make_rms_inputs(4096)
    lines.append(sass_line("Triton fused RMSNorm (hidden 4096)", launch_rms(x, res, w, h, y)))
    for ln in lines:
        print(ln)
    with open("results/day11_sass.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("HMMA/IMMA = tensor core | FFMA/HFMA2 = ordinary CUDA-core maths | LDL/STL = local-memory (spill) traffic | LDG/STG = global memory")
    del a, b, c, x, res, w, h, y

    # ---- 4. torch.profiler ----
    print("\n=== torch.profiler: which GPU kernels ran? (works without any special permission) ===")
    S = 4096
    a = torch.randn(S, S, device="cuda", dtype=torch.float16)
    b = torch.randn(S, S, device="cuda", dtype=torch.float16)
    c = torch.empty(S, S, device="cuda", dtype=torch.float16)
    rows, x, res, w, h, y = make_rms_inputs(8192)
    out = []
    out.append(profiler_table("cuBLAS fp16 matmul 4096^3", lambda: torch.matmul(a, b)))
    out.append(profiler_table("Triton matmul 64x64x16 (4096^3)", lambda: launch_matmul(a, b, c, 64, 64, 16, 4, 2)))
    out.append(profiler_table("fused Triton RMSNorm+residual (hidden 8192)", lambda: launch_rms(x, res, w, h, y)))
    out.append(profiler_table("eager PyTorch RMSNorm+residual (hidden 8192)", lambda: rms_eager(x, res, w)))
    text = "".join(out)
    with open("results/day11_torch_profiler.txt", "w") as f:
        f.write(text)
    print(text)
    print("Saved: results/day11_rmsnorm.csv, day11_rmsnorm.png, day11_sass.txt, day11_torch_profiler.txt")


# ------------------------------------------------------------------
# MODE: target (for Nsight Compute)
# ------------------------------------------------------------------
def mode_target(args):
    print("GPU:", torch.cuda.get_device_name(0), "| cc", torch.cuda.get_device_capability(0),
          "| torch", torch.__version__, "| triton", triton.__version__)
    k = args.kernel
    n = args.size
    if k in ("cublas", "triton_matmul"):
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)
        c = torch.empty(n, n, device="cuda", dtype=torch.float16)
        if k == "cublas":
            fn = lambda: torch.matmul(a, b)
        else:
            bm, bn, bk, w_, st = [int(v) for v in args.tile.split(",")]
            print(f"Triton matmul tile {bm}x{bn}x{bk}, warps {w_}, stages {st}, size {n}^3")
            fn = lambda: launch_matmul(a, b, c, bm, bn, bk, w_, st)
    elif k == "rmsnorm":
        rows, x, res, w, h, y = make_rms_inputs(n)
        print(f"fused RMSNorm+residual: {rows} rows x hidden {n}")
        fn = lambda: launch_rms(x, res, w, h, y)
    else:
        raise SystemExit("unknown kernel")
    fn()                                                # launch 1 = warm-up (ncu skips it with -s 1)
    torch.cuda.synchronize()
    for _ in range(args.iters):                         # launch 2.. = the ones ncu profiles
        fn()
    torch.cuda.synchronize()
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "target"], required=True)
    ap.add_argument("--kernel", choices=["cublas", "triton_matmul", "rmsnorm"], default="cublas")
    ap.add_argument("--size", type=int, default=4096, help="matrix size N (N x N x N), or hidden size for rmsnorm")
    ap.add_argument("--tile", default="64,64,16,4,2", help="BLOCK_M,BLOCK_N,BLOCK_K,num_warps,num_stages")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--road-gbs", type=float, default=ROAD_GBS_DEFAULT)
    ap.add_argument("--with-compile", action="store_true", help="also benchmark torch.compile (slower to run)")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "No GPU found."
    torch.manual_seed(0)
    if args.mode == "bench":
        mode_bench(args)
    else:
        mode_target(args)
