"""
Day 8: Fused softmax in Triton on a T4.
  - Correctness (odd shapes, fp32 and fp16) and why we subtract the row max
  - Experiment A: naive softmax (many kernels) vs torch.softmax vs one Triton kernel
  - Experiment B: predicted time (bytes / road speed) vs measured time
  - Experiment C: fp32 vs fp16 (half the bytes -> about half the time?)
  - Experiment D (bonus): torch.compile on the naive version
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
# The fused softmax kernel: ONE program handles ONE ROW of the matrix.
# ------------------------------------------------------------------
@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)                           # which row am I?
    cols = tl.arange(0, BLOCK_SIZE)                       # column positions
    mask = cols < n_cols                                  # row may be shorter than BLOCK_SIZE
    x = tl.load(in_ptr + row * in_row_stride + cols, mask=mask, other=-float("inf"))
    x = x.to(tl.float32)                                  # do the maths in fp32 for accuracy
    x = x - tl.max(x, axis=0)                             # 1) subtract the row max (stability)
    num = tl.exp(x)                                       # 2) exponentials
    den = tl.sum(num, axis=0)                             # 3) add them up (a "reduction")
    y = num / den                                         # 4) divide
    tl.store(out_ptr + row * out_row_stride + cols,
             y.to(out_ptr.dtype.element_ty), mask=mask)   # write the row back ONCE


def triton_softmax(x, out):
    n_rows, n_cols = x.shape
    block = triton.next_power_of_2(n_cols)                # Triton wants a power of 2
    warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
    softmax_kernel[(n_rows,)](out, x, x.stride(0), out.stride(0), n_cols,
                              BLOCK_SIZE=block, num_warps=warps)


def naive_softmax(x):
    """The 'textbook' version: every line is a separate GPU kernel."""
    x_max = x.max(dim=1, keepdim=True)[0]       # reads the matrix
    z = x - x_max                               # reads + writes the matrix
    num = torch.exp(z)                          # reads + writes the matrix
    den = num.sum(dim=1, keepdim=True)          # reads the matrix
    return num / den                            # reads + writes the matrix


def bench(fn):
    return triton.testing.do_bench(fn)          # milliseconds


def gbs(bytes_moved, ms):
    return bytes_moved / (ms * 1e-3) / 1e9


rows = []


def record(exp, setting, ms, gb_s, note=""):
    rows.append({"experiment": exp, "setting": setting, "ms": round(ms, 4),
                 "effective_GB_per_s": round(gb_s, 1), "note": note})


# ------------------------------------------------------------------
# Reference road speed (plain copy), same as Day 7
# ------------------------------------------------------------------
n_ref = 1 << 26
src = torch.rand(n_ref, device=DEVICE)
dst = torch.empty_like(src)
CEILING = gbs(2 * n_ref * 4, bench(lambda: dst.copy_(src)))
print(f"\nREFERENCE copy speed (my road speed): {CEILING:.0f} GB/s")
del src, dst

# ------------------------------------------------------------------
# Check 1: correctness, including odd shapes and fp16
# ------------------------------------------------------------------
print("\n=== Correctness (compare with torch.softmax) ===")
for shape, dtype in [((1823, 781), torch.float32), ((4096, 1024), torch.float32),
                     ((7, 5000), torch.float32), ((1823, 781), torch.float16),
                     ((4096, 4096), torch.float16)]:
    x = torch.randn(shape, device=DEVICE, dtype=dtype)
    out = torch.empty_like(x)
    triton_softmax(x, out)
    ref = torch.softmax(x, dim=1)
    tol = 1e-5 if dtype == torch.float32 else 2e-3
    ok = torch.allclose(out.float(), ref.float(), atol=tol)
    print(f"  shape {str(shape):14s} {str(dtype):15s} -> {ok}")

# ------------------------------------------------------------------
# Check 2: why subtract the row max?
# ------------------------------------------------------------------
print("\n=== Why subtract the row max? ===")
big = torch.tensor([[100.0, 101.0, 102.0]], device=DEVICE)
unstable = torch.exp(big) / torch.exp(big).sum(dim=1, keepdim=True)
print("  without subtracting max:", unstable.tolist(), "(exp(100) is too big for fp32 -> nan)")
print("  with subtracting max   :", naive_softmax(big).tolist())
out_big = torch.empty_like(big)
triton_softmax(big, out_big)
print("  my Triton kernel       :", out_big.tolist())

# ------------------------------------------------------------------
# Experiment A: naive vs torch.softmax vs Triton (fp32, 4096 rows)
# "Effective GB/s" = USEFUL bytes (read the matrix once + write once) / time.
# ------------------------------------------------------------------
print("\n=== Experiment A: softmax on 4096 rows, fp32 (effective GB/s = useful bytes / time) ===")
M = 4096
Ns = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
res = {"naive": [], "torch": [], "triton": []}
times_at_4096 = {}
for N in Ns:
    x = torch.randn(M, N, device=DEVICE)
    out = torch.empty_like(x)
    useful = 2 * M * N * 4
    t_naive = bench(lambda: naive_softmax(x))
    t_torch = bench(lambda: torch.softmax(x, dim=1))
    t_tri = bench(lambda: triton_softmax(x, out))
    for name, t in [("naive", t_naive), ("torch", t_torch), ("triton", t_tri)]:
        res[name].append(gbs(useful, t))
        record("A_softmax_fp32", f"N={N} {name}", t, gbs(useful, t))
    if N == 4096:
        times_at_4096 = {"naive": t_naive, "torch": t_torch, "triton": t_tri}
    print(f"N={N:6d} | naive {t_naive:7.3f} ms {gbs(useful, t_naive):6.1f} GB/s"
          f" | torch {t_torch:7.3f} ms {gbs(useful, t_torch):6.1f} GB/s"
          f" | triton {t_tri:7.3f} ms {gbs(useful, t_tri):6.1f} GB/s"
          f" | triton vs naive {t_naive / t_tri:4.1f}x, vs torch {t_torch / t_tri:4.2f}x")
    del x, out

# ------------------------------------------------------------------
# Experiment B: predict time from bytes, compare with reality (N=4096)
# ------------------------------------------------------------------
print("\n=== Experiment B: predicted vs measured, 4096 x 4096 fp32 ===")
useful_bytes = 2 * M * 4096 * 4
naive_bytes = 8 * M * 4096 * 4     # 5 reads + 3 writes of the matrix
pred_fused = useful_bytes / (CEILING * 1e9) * 1000
pred_naive = naive_bytes / (CEILING * 1e9) * 1000
print(f"  Fused : moves {useful_bytes / 1e6:6.1f} MB -> predicted {pred_fused:6.3f} ms | "
      f"measured {times_at_4096['triton']:6.3f} ms")
print(f"  Naive : moves {naive_bytes / 1e6:6.1f} MB -> predicted {pred_naive:6.3f} ms | "
      f"measured {times_at_4096['naive']:6.3f} ms")
print(f"  torch.softmax measured: {times_at_4096['torch']:.3f} ms")

# ------------------------------------------------------------------
# Experiment C: fp32 vs fp16 (half the bytes per number)
# ------------------------------------------------------------------
print("\n=== Experiment C: fp32 vs fp16, Triton softmax, 4096 rows ===")
c_N, c32, c16 = [], [], []
for N in [1024, 4096, 8192]:
    x32 = torch.randn(M, N, device=DEVICE)
    x16 = x32.half()
    o32 = torch.empty_like(x32)
    o16 = torch.empty_like(x16)
    t32 = bench(lambda: triton_softmax(x32, o32))
    t16 = bench(lambda: triton_softmax(x16, o16))
    c_N.append(N)
    c32.append(t32)
    c16.append(t16)
    record("C_dtype", f"N={N} fp32", t32, gbs(2 * M * N * 4, t32))
    record("C_dtype", f"N={N} fp16", t16, gbs(2 * M * N * 2, t16))
    print(f"N={N:6d} | fp32 {t32:7.3f} ms | fp16 {t16:7.3f} ms | fp16 is {t32 / t16:4.2f}x faster "
          f"(bytes ratio 2.0x)")
    del x32, x16, o32, o16

# ------------------------------------------------------------------
# Experiment D (bonus): can torch.compile fuse the naive version?
# ------------------------------------------------------------------
print("\n=== Experiment D (bonus): torch.compile on the naive version ===")
try:
    compiled = torch.compile(naive_softmax)
    for N in [1024, 4096]:
        x = torch.randn(M, N, device=DEVICE)
        compiled(x)                                   # first call compiles
        t_c = bench(lambda: compiled(x))
        t_t = bench(lambda: torch.softmax(x, dim=1))
        record("D_compile", f"N={N} compile(naive)", t_c, gbs(2 * M * N * 4, t_c))
        print(f"N={N:6d} | torch.compile(naive) {t_c:7.3f} ms | torch.softmax {t_t:7.3f} ms")
        del x
except Exception as e:
    print("torch.compile skipped:", str(e)[:100])

# ------------------------------------------------------------------
# Save table and picture
# ------------------------------------------------------------------
with open("results/day08_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["experiment", "setting", "ms", "effective_GB_per_s", "note"])
    w.writeheader()
    w.writerows(rows)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].semilogx(Ns, res["naive"], "o-", label="naive (many kernels)")
axes[0].semilogx(Ns, res["torch"], "s--", label="torch.softmax")
axes[0].semilogx(Ns, res["triton"], "^-", label="triton fused")
axes[0].axhline(CEILING, linestyle="--", color="gray")
axes[0].set_title("A: effective speed vs row length (4096 rows, fp32)")
axes[0].set_xlabel("columns (row length)")
axes[0].set_ylabel("effective GB/s")
axes[0].legend()

axes[1].plot(c_N, c32, "o-", label="fp32")
axes[1].plot(c_N, c16, "s-", label="fp16")
axes[1].set_title("C: Triton softmax time, fp32 vs fp16")
axes[1].set_xlabel("columns (row length)")
axes[1].set_ylabel("ms (lower is better)")
axes[1].legend()

plt.tight_layout()
plt.savefig("results/day08_plots.png", dpi=150)
print("\nSaved: results/day08_results.csv and results/day08_plots.png")
