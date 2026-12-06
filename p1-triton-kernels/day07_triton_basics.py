"""
Day 7: Triton basics on a T4.
Three experiments:
  A) How block size changes speed of a vector add
  B) How array size changes speed (small jobs vs big jobs)
  C) Fusion: 3 separate PyTorch ops vs 1 Triton kernel
Everything is written to results/ (a CSV table and one picture).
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
print("GPU   :", torch.cuda.get_device_name(0))
print("torch :", torch.__version__, "| triton:", triton.__version__)
os.makedirs("results", exist_ok=True)


# ------------------------------------------------------------------
# Kernel 1: vector add.  One "program" handles BLOCK_SIZE numbers.
# ------------------------------------------------------------------
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)                          # which block am I?
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)  # my BLOCK_SIZE seat numbers
    mask = offsets < n                                   # the "if i < n" safety check
    x = tl.load(x_ptr + offsets, mask=mask)              # read from VRAM
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)        # write to VRAM


def triton_add(x, y, out, block_size=1024):
    n = x.numel()
    grid = (triton.cdiv(n, block_size),)                 # round UP, like before
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size)


# ------------------------------------------------------------------
# Kernel 2: fused  out = relu(a * x + b)  in ONE pass over memory.
# ------------------------------------------------------------------
@triton.jit
def fused_kernel(x_ptr, out_ptr, n, a, b, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.maximum(x * a + b, 0.0)                       # all maths stays in fast registers
    tl.store(out_ptr + offsets, y, mask=mask)


def triton_fused(x, out, a, b, block_size=1024):
    n = x.numel()
    grid = (triton.cdiv(n, block_size),)
    fused_kernel[grid](x, out, n, a, b, BLOCK_SIZE=block_size)


def torch_unfused(x, a, b):
    return torch.relu(x * a + b)       # 3 separate GPU kernels: multiply, add, relu


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def bench(fn):
    """Timing with warm-up and cache flush. Returns milliseconds."""
    return triton.testing.do_bench(fn)


def gbs(bytes_moved, ms):
    return bytes_moved / (ms * 1e-3) / 1e9


rows = []


def record(exp, setting, ms, gb_s, extra=""):
    rows.append({"experiment": exp, "setting": setting, "ms": round(ms, 4),
                 "GB_per_s": round(gb_s, 1), "note": extra})


# ------------------------------------------------------------------
# Reference: how fast can this GPU copy memory? (the "road speed")
# ------------------------------------------------------------------
n_ref = 1 << 26
src = torch.rand(n_ref, device=DEVICE)
dst = torch.empty_like(src)
ms = bench(lambda: dst.copy_(src))
CEILING = gbs(2 * n_ref * 4, ms)
print(f"\nREFERENCE copy speed (my road speed): {CEILING:.0f} GB/s")
record("reference", "device copy 2^26", ms, CEILING)
del src, dst

# ------------------------------------------------------------------
# Check 1: correctness BEFORE speed.  n is not a multiple of the block size.
# ------------------------------------------------------------------
n = 1_000_003
x = torch.rand(n, device=DEVICE)
y = torch.rand(n, device=DEVICE)
out = torch.empty_like(x)
triton_add(x, y, out, 1024)
print("\nCorrectness, vector add (n=1,000,003):", torch.allclose(out, x + y))

xf = torch.randn(n, device=DEVICE)
outf = torch.empty_like(xf)
triton_fused(xf, outf, 2.0, -1.0, 1024)
print("Correctness, fused relu(2x-1)        :", torch.allclose(outf, torch.relu(xf * 2.0 - 1.0)))
del x, y, out, xf, outf

# ------------------------------------------------------------------
# Experiment A: block size sweep
# ------------------------------------------------------------------
print("\n=== Experiment A: block size (vector add, 33 million numbers) ===")
n = 1 << 25
x = torch.rand(n, device=DEVICE)
y = torch.rand(n, device=DEVICE)
out = torch.empty_like(x)
bytes_moved = 3 * n * 4          # read x, read y, write out; 4 bytes each

block_sizes = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
a_x, a_y = [], []
for bs in block_sizes:
    ms = bench(lambda: triton_add(x, y, out, bs))
    g = gbs(bytes_moved, ms)
    a_x.append(bs)
    a_y.append(g)
    record("A_block_size", f"BLOCK_SIZE={bs}", ms, g)
    print(f"BLOCK_SIZE {bs:5d} | programs {triton.cdiv(n, bs):9d} | {ms:7.3f} ms | "
          f"{g:6.1f} GB/s | {100 * g / CEILING:5.1f}% of road speed")

ms_t = bench(lambda: torch.add(x, y, out=out))
g_t = gbs(bytes_moved, ms_t)
record("A_block_size", "torch.add", ms_t, g_t)
print(f"torch.add (reference)  |                   | {ms_t:7.3f} ms | {g_t:6.1f} GB/s | "
      f"{100 * g_t / CEILING:5.1f}% of road speed")
del x, y, out

# ------------------------------------------------------------------
# Experiment B: array size sweep
# ------------------------------------------------------------------
print("\n=== Experiment B: array size (vector add, BLOCK_SIZE=1024) ===")
b_x, b_tri, b_torch = [], [], []
for p in [14, 16, 18, 20, 22, 24, 26, 27]:
    n = 1 << p
    x = torch.rand(n, device=DEVICE)
    y = torch.rand(n, device=DEVICE)
    out = torch.empty_like(x)
    bm = 3 * n * 4
    ms_a = bench(lambda: triton_add(x, y, out, 1024))
    ms_b = bench(lambda: torch.add(x, y, out=out))
    ga, gb = gbs(bm, ms_a), gbs(bm, ms_b)
    b_x.append(n)
    b_tri.append(ga)
    b_torch.append(gb)
    record("B_size", f"n=2^{p} triton", ms_a, ga)
    record("B_size", f"n=2^{p} torch", ms_b, gb)
    print(f"n = 2^{p:<2d} ({bm / 1e6:8.1f} MB moved) | triton {ms_a * 1000:9.1f} us {ga:6.1f} GB/s"
          f" | torch {ms_b * 1000:9.1f} us {gb:6.1f} GB/s")
    del x, y, out

# ------------------------------------------------------------------
# Experiment C: fusion
# ------------------------------------------------------------------
print("\n=== Experiment C: fusion, out = relu(2*x - 1) on 67 million numbers ===")
n = 1 << 26
x = torch.randn(n, device=DEVICE)
out = torch.empty_like(x)
a, b = 2.0, -1.0

ms_un = bench(lambda: torch_unfused(x, a, b))
ms_fu = bench(lambda: triton_fused(x, out, a, b, 1024))
bytes_un = 6 * n * 4     # 3 kernels x (read n + write n)
bytes_fu = 2 * n * 4     # 1 kernel: read n + write n
g_un, g_fu = gbs(bytes_un, ms_un), gbs(bytes_fu, ms_fu)
record("C_fusion", "unfused (3 torch ops)", ms_un, g_un, "6 passes over memory")
record("C_fusion", "fused (1 triton kernel)", ms_fu, g_fu, "2 passes over memory")
print(f"Unfused (3 PyTorch ops)  : {ms_un:8.3f} ms | moves {bytes_un / 1e9:5.2f} GB | {g_un:6.1f} GB/s real traffic")
print(f"Fused   (1 Triton kernel): {ms_fu:8.3f} ms | moves {bytes_fu / 1e9:5.2f} GB | {g_fu:6.1f} GB/s real traffic")
print(f"Speedup from fusion: {ms_un / ms_fu:.2f}x  (bytes ratio: {bytes_un / bytes_fu:.1f}x)")

ms_co = None
try:
    compiled = torch.compile(torch_unfused)
    compiled(x, a, b)                               # first call compiles (can take a minute)
    ms_co = bench(lambda: compiled(x, a, b))
    record("C_fusion", "torch.compile", ms_co, gbs(bytes_fu, ms_co), "compiler fused it")
    print(f"torch.compile (automatic fusion): {ms_co:.3f} ms")
except Exception as e:
    print("torch.compile skipped:", str(e)[:100])

# ------------------------------------------------------------------
# Save table and picture
# ------------------------------------------------------------------
with open("results/day07_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["experiment", "setting", "ms", "GB_per_s", "note"])
    w.writeheader()
    w.writerows(rows)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].semilogx(a_x, a_y, "o-")
axes[0].axhline(CEILING, linestyle="--", color="gray")
axes[0].set_title("A: block size vs speed")
axes[0].set_xlabel("BLOCK_SIZE")
axes[0].set_ylabel("GB/s")

axes[1].semilogx(b_x, b_tri, "o-", label="triton")
axes[1].semilogx(b_x, b_torch, "s--", label="torch")
axes[1].axhline(CEILING, linestyle="--", color="gray")
axes[1].set_title("B: array size vs speed")
axes[1].set_xlabel("numbers in the array")
axes[1].set_ylabel("GB/s")
axes[1].legend()

labels = ["3 torch ops", "1 triton kernel"]
times = [ms_un, ms_fu]
if ms_co is not None:
    labels.append("torch.compile")
    times.append(ms_co)
axes[2].bar(labels, times)
axes[2].set_title("C: fusion (lower is better)")
axes[2].set_ylabel("ms")

plt.tight_layout()
plt.savefig("results/day07_plots.png", dpi=150)
print("\nSaved: results/day07_results.csv and results/day07_plots.png")
