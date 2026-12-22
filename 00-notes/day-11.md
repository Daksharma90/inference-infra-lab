# Day 11: Look inside the GPU (profiling), kernel 2, and what the machine code proves

Run on: Kaggle Tesla T4 (compute capability 7.5), torch 2.11, Triton 3.6.0.
Files: `p1-triton-kernels/day11_profile.py`, `results/day11_rmsnorm.csv`, `results/day11_rmsnorm.png`, `results/day11_sass.txt`, `results/day11_torch_profiler.txt` (these were written by the second run, the one with `--with-compile`).
Status: Kaggle part done. The paid Nsight Compute step on a rented GPU is **pending** (planned as one combined paid-GPU session later, with more kernels to profile).

## One-paragraph summary

A fused residual-add + RMSNorm kernel (kernel 2) in Triton runs at **93 to 99% of the T4's road speed** and is **5.4 to 6x faster** than eager PyTorch, because the speed-up is just the ratio of bytes moved (about 47 vs 8 bytes per element). torch.compile matches it, because it generates Triton itself. The machine code (SASS) of the Triton matmul has **zero tensor-core instructions (HMMA = 0)** and only ordinary fp32 multiply-adds (FFMA), which confirms Day 10 from the GPU's own instructions, and the collapsed 64x128x32 tile shows over 2,000 local-memory loads and stores (spills). Nsight Compute is installed on Kaggle but blocked (`ERR_NVGPUCTRPERM`), so real counters need a rented machine with sudo.

## Concepts (in simple words)

### 1. Why profile
From outside you see only time, TFLOP/s and GB/s. A profiler reads **hardware counters inside the GPU**: bytes through DRAM, which pipelines were busy, how many warps were resident, why they waited. Outside = car speed. Inside = engine RPM and fuel flow.

### 2. Why Kaggle blocks Nsight Compute (ncu)
Counters are shared hardware, so NVIDIA makes them admin-only by default (`ERR_NVGPUCTRPERM`). The fix on Linux is `sudo` or the CAP_SYS_ADMIN capability. Kaggle is a shared container with no root. A rented VM gives root, so `sudo ncu` works. ncu needs Volta or newer (the T4 is Turing, so it is supported).

### 3. How ncu works (two traps)
- **Replay passes:** the GPU can count only a few things at once, so ncu runs each kernel launch many times (about 30 to 40 passes for `--set full`). A 5 ms kernel can take seconds. So profile **one or two launches** (`-s 1 -c 1` skips the warm-up and profiles one).
- **Base clock:** by default ncu locks the GPU to a fixed base clock for repeatable numbers. Its times and TFLOP/s will not match `do_bench`. **Read the percentages, not the times.**
- **Percent of peak:** ncu's DRAM % is against the card's rated bandwidth. On the T4 the rated figure is 320 GB/s and the measured road speed is 242 (Day 2), so a perfect streaming kernel shows about 75 to 80% (239.6 / 320 = 75%).

### 4. Where to look in ncu (one number each)
| Section | Number | Ties to |
| --- | --- | --- |
| GPU Speed Of Light | Compute (SM) %, Memory %, DRAM % | Day 3 three states, Day 9 roofline |
| Launch Statistics | Registers per thread | Day 10 registers |
| Occupancy | Theoretical vs achieved % | Day 10 (occupancy is not speed) |
| Memory Workload Analysis | DRAM bytes, hit rates, local-memory traffic | Day 1 ladder, spills |
| Compute Workload Analysis | Busiest pipeline, tensor pipe use | Day 10 `mma` |
| Warp State Statistics | Top stall reason (Long Scoreboard = waiting for memory) | Why M=1 reached only 60% of road speed |

Raw names: `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `sm__warps_active.avg.pct_of_peak_sustained_active` (achieved occupancy), `launch__registers_per_thread`.

Rule of thumb (mine, not NVIDIA's): DRAM % high and SM % low = memory-bound. SM % high and DRAM % low = compute-bound. Both below about 50% = under-used. **"Memory-bound" must be earned by a high DRAM % / GB/s number. Slow does not mean memory-bound.**

### 5. Fusion
Eager PyTorch RMSNorm + residual runs about nine small kernels (add, cast to fp32, square, mean, rsqrt, two multiplies, cast back). Each is a full trip through memory and the fp32 temporaries are twice the size: about **47 bytes per element** in total. The fused Triton kernel reads x, reads res, writes h, writes y: **8 bytes per element**. If both are memory-bound the speed-up is the byte ratio: 47 / 8 = about 5.9x.

### 6. SASS: the real machine code (a free check, no counters needed)
PTX is the intermediate code. SASS is what the GPU runs. Opcodes: `HMMA`/`IMMA` = tensor core, `FFMA`/`HFMA2` = ordinary CUDA-core multiply-add, `LDL`/`STL` = local memory (spills), `LDG`/`STG` = global memory. Triton ships `cuobjdump` to print it.

## Results

### Kernel 2: fused residual-add + RMSNorm (road speed 242 GB/s)
Correctness vs PyTorch: output error 0.0005 to 0.002, residual error 0 (OK).

| Hidden | Fused GB/s (% road) | Eager GB/s (% road) | Speed-up | torch.compile GB/s |
| --- | --- | --- | --- | --- |
| 1024 | 239.6 (99%) | 41.5 (17%) | 5.8x | 237.3 |
| 2048 | 235.3 (97%) | 41.2 (17%) | 5.7x | 233.2 |
| 4096 | 228.8 (95%) | 41.3 (17%) | 5.5x | 235.7 |
| 8192 | 225.5 (93%) | 41.3 (17%) | 5.5x | 232.1 |
| 16384 | 226.8 (94%) | 41.3 (17%) | 5.5x | 233.7 |

(GB/s counts only the minimum bytes: read x, read res, write h, write y, all fp16. The first run gave the same picture: 5.4 to 6.0x.)

What it means:
- The fused kernel is at the road speed. That is "optimal" for a memory-bound kernel; the only way to go faster is to move fewer bytes.
- Each eager kernel itself runs at about the road speed (multiply 242 GB/s, add 247, square 235). The problem is the **number** of kernels (each a full pass), not any one kernel.
- The fused kernel's whole job (1.145 ms) costs about one eager multiply step (1.109 ms).
- torch.compile matches the hand-written kernel (within about 3%) because Inductor generates Triton kernels and fuses the same steps. For simple memory-bound chains, let the compiler fuse. Hand-write where compilers can't (attention, custom quantisation).
- Fused GB/s drifts about 6% down from hidden 1024 to 8192 (cause unknown, not chased).

### SASS (machine code) on the T4
| Kernel | HMMA | FFMA | HFMA2 | LDL / STL |
| --- | --- | --- | --- | --- |
| Triton matmul 64x64x16, 4 warps | **0** | 512 | 0 | 0 / 0 |
| Triton matmul 64x128x32, 4 warps | **0** | 2048 | 0 | **1221 / 1069** |
| Triton fused RMSNorm (hidden 4096) | 0 | 16 | 0 | 0 / 0 |

- **No tensor cores:** `HMMA` = 0 everywhere.
- **The FFMA counts are exact:** 64x64x16 = 65,536 multiply-adds per K-step, divided by 128 threads = **512 per thread**. 64x128x32 = 262,144 / 128 = **2,048**. So `tl.dot` became one-by-one scalar fp32 multiply-adds. One Turing tensor-core instruction (HMMA 16x8x8) does 1,024 multiply-adds at once.
- No `HFMA2` either: Triton converts fp16 to fp32 first, so its ceiling is fp32 CUDA-core speed.
- **Back-of-envelope:** the T4 has 2,560 CUDA cores, each 2 flops per clock. At about 650 MHz (the power-capped clock from Day 10) that is about 3.3 TFLOP/s, right where Triton (3.3 to 3.5) and cuBLAS fp32 (3.64) sit.
- **Spills confirmed:** the 64x128x32 tile has over 2,000 local-memory loads and stores in its loop, the clean tile has none.

### torch.profiler
- Read only the kernel names and "CUDA time avg". Ignore the CPU columns, `cudaDeviceSynchronize` (the CPU waiting) and `Activity Buffer Request` (profiler overhead).
- cuBLAS kernel `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn`: `turing` = architecture, `s1688` = tensor-core instruction shape (16x8x8), `256x128` = its tile (about 4x the area of the 64x64 tile Triton could afford).
- Eager RMSNorm = many kernels. Fused = one row.
- **Compute-bound kernels change with the GPU's clock/power state, memory-bound ones don't:**

| Kernel | Run 1 | Run 2 |
| --- | --- | --- |
| cuBLAS 4096^3 per call | 6.54 ms (about 21 TFLOP/s) | 2.87 ms (about 48 TFLOP/s) |
| Triton matmul 4096^3 | 64.9 ms | 42.9 ms |
| Fused RMSNorm | 1.145 ms | 1.147 ms |
| Eager RMSNorm | 6.42 ms | 6.42 ms |

(My guess for the difference: run 2 had CPU pauses from torch.compile beforehand, so the GPU was cooler. Not proven.) Rule: compare compute-bound numbers only within the same run, and record the GPU state.

### Nsight Compute on Kaggle
`ncu` is installed (2025.3.1.0) but returns `ERR_NVGPUCTRPERM`. The script itself runs; only profiling is denied. Blocked, as the roadmap predicted.

## Connections to earlier days
| Earlier topic | Meaning today |
| --- | --- |
| Day 1 memory ladder | Spills = values pushed from registers down to VRAM (LDL/STL in SASS). |
| Day 2 road speed | Fused kernel reaches 93 to 99% of the measured 242, which is about 75% of the rated 320. |
| Day 3 three states | Fused RMSNorm is memory-bound (done well). Collapsed matmul tiles are under-used. |
| Day 9 intensity / ridge | Fusion = fewer bytes per result. Triton's CUDA-core ridge is about 14, cuBLAS's tensor-core ridge is 87 to 143. |
| Day 10 no tensor cores | Now confirmed in the machine code (HMMA = 0, FFMA = exact tile maths). |
| Day 10 clock throttling | Compute-bound kernel times moved 1.5 to 2.3x between two runs, memory-bound ones did not. |

## What optimal looks like
- **Memory-bound kernel:** at the road speed (about 93 to 99% of the measured 242, about 75% in ncu's rated-320 view). Further gains come only from moving fewer bytes (more fusion, lower precision).
- **Compute-bound kernel on a T4 with this Triton:** capped by fp32 CUDA cores (about 3.3 to 3.6 TFLOP/s), not tensor cores.
- **Triton can stream at the road speed** (RMSNorm 99%), so the M=1 matmul shortfall from Day 10 (60% of road speed vs cuBLAS 87%) comes from the matmul kernel's structure, not from Triton. My unverified guess: too few bytes in flight. The ncu stall reasons would test it.

## Answers to the six questions (model answers: rewrite in your own words)

1. **Nsight Compute / why blocked on Kaggle:** NVIDIA's profiler that reads hardware counters for each kernel. Counters are admin-only by default (`ERR_NVGPUCTRPERM`) because the hardware is shared. Kaggle is a shared container without root; a rented VM with `sudo` works.
2. **Replay passes:** ncu runs each kernel many times because the GPU counts only a few things at once. So it is slow (profile one or two launches, e.g. `-s 1 -c 1`) and it locks the base clock (read percentages, not times).
3. **Four sections and a number each:** Speed Of Light (SM % and DRAM %), Launch Statistics (registers per thread), Occupancy (theoretical vs achieved), Compute Workload Analysis (tensor pipe use). Also: Memory Workload (local-memory traffic), Warp State (top stall reason).
4. **States:** memory-bound = DRAM % high, SM % low. Compute-bound = SM % high, DRAM % low. Under-used = both low (below about 50%).
5. **Fused vs eager:** eager makes about nine full passes over memory with fp32 temporaries (about 47 bytes per element) while fused makes one pass (8 bytes per element), so it is faster by the byte ratio (about 5.9x predicted, 5.4 to 6.0x measured). Each eager kernel is already at road speed.
6. **Profiling loop:** make a hypothesis, choose the counter or instruction that would confirm or deny it, measure, then accept or reject (example: "Triton uses no tensor cores" -> count HMMA in SASS -> 0 -> confirmed).

## Mistakes to watch (for the final mixed test)
- Not finishing a division, or mixing units: MB per ms is GB per s (268 MB / 1.2 ms = 223 GB/s, which is 92% of road speed, not 5.3%). Sanity-check every percentage.
- "Memory-bound" without a high GB/s or DRAM % number.
- Rounding down whole blocks: 65,536 / 96 = 682 threads, 5 whole blocks of 128 = 640 threads = 62.5%.
- Counting bytes with the wrong dtype (accumulator is fp32, 4 bytes).
- Comparing compute-bound times taken at different GPU clock/power states.

## Pending (do later, in one paid-GPU session)
- Real Nsight Compute report on a rented machine with `sudo` (Lambda cheapest single GPU, about $1, terminate the instance afterwards): profile cuBLAS, Triton matmul, fused RMSNorm and the spill tile, plus kernels from later projects.
- Check in counters: tensor pipe use, DRAM % and SM % per kernel, theoretical vs achieved occupancy, top stall reason (test the "too few bytes in flight" idea for M=1).
- Keep `day11_profile.py` (tested on Kaggle) ready.

## GitHub (Day 11)
```
00-notes/day-11.md                          NEW (this file)
p1-triton-kernels/README.md                 UPDATE (Day 11 rows below)
p1-triton-kernels/day11_profile.py          NEW
p1-triton-kernels/results/day11_rmsnorm.csv NEW
p1-triton-kernels/results/day11_rmsnorm.png NEW
p1-triton-kernels/results/day11_sass.txt    NEW
p1-triton-kernels/results/day11_torch_profiler.txt NEW
```

README rows:

| Item | Finding |
| --- | --- |
| Nsight Compute on Kaggle | Blocked (ERR_NVGPUCTRPERM). Real report pending on a rented sudo machine |
| Fused RMSNorm+residual vs eager, hidden 4096 | 228.8 GB/s (95% of road) vs 41.3 GB/s (17%); 5.5x faster |
| torch.compile, hidden 4096 | 235.7 GB/s (matches the hand-written kernel) |
| Triton matmul SASS on T4 | HMMA = 0, FFMA = 512 (64x64x16) / 2048 (64x128x32), LDL/STL = 1221/1069 on the spill tile |
| Why eager is slower | about 47 bytes/element moved vs 8 for the fused kernel |