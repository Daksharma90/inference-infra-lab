# Day 10: Why did the big tiles collapse? Tuning and benchmarking properly

Run on: Kaggle Tesla T4 (compute capability 7.5), torch 2.11, Triton 3.6.0. Files: `p1-triton-kernels/day10_triton_tuning.py`, `results/day10_results.csv`, `results/day10_plots.png`.

## One-paragraph summary

The Day 9 collapse (tiles of 64x128 and bigger running about 250x slower than cuBLAS) was **register spilling**: the compiler ran out of registers and pushed about 1 KB per thread into slow local memory (which is really VRAM). Separately, the compiled code contained **zero tensor-core (`mma`) instructions in every config**, so Triton on the T4 runs `tl.dot` on ordinary CUDA cores. That caps it near cuBLAS-fp32 speed (about 3.5 TFLOP/s) instead of the tensor-core speed (about 19 to 35). Auto-tuning could only find the best config *inside* that limit. Finally, the T4 slows its clock hard under load (power cap), so benchmark numbers depend on how hot the GPU already is.

## Key numbers to remember (T4)

| Item | Value |
| --- | --- |
| Registers per SM | 65,536 (max 255 per thread; max 1,024 threads per SM) |
| Shared memory per block | about 48 KB |
| Road speed (copy) | 242 GB/s |
| cuBLAS fp16 4096^3 | 19.4 to 24.3 TFLOP/s depending on GPU heat (5.66 ms cool, 7.09 ms hot) |
| cuBLAS fp16, M=256 short burst | 35.6 TFLOP/s |
| cuBLAS fp16 sustained (long run) | about 18.5 to 19 TFLOP/s, for both shapes |
| cuBLAS fp32 | 3.64 TFLOP/s |
| Best Triton (CUDA-core path) | 3.47 TFLOP/s (64x128x16, 8 warps) |
| Clock under load | 510 to 645 MHz (max 1,590), SW Power Cap active, 66 to 67 W of 70 W |

## Concepts (in simple words)

### 1. Three reasons a program is slow
- **Memory-bound:** waiting for VRAM. GB/s is near the road speed (242).
- **Compute-bound:** the maths units are busy. TFLOP/s is near the limit of the unit being used.
- **Under-used:** both numbers far below their limits. Causes include overhead (launch costs) and wasted resources (spilling).

### 2. Registers, occupancy, spilling
- One SM is a workshop with 65,536 tool slots (registers) shared by all its threads.
- Slots per thread decide how many threads fit: 64 slots gives 1,024 threads, 128 gives 512, 255 gives 257.
- **Occupancy** = how many threads are resident. More threads help hide memory waiting, but **more is not automatically faster**.
- **Spilling:** a thread can use at most 255 registers. If it needs more (or the compiler caps it lower), values go to **local memory, which physically lives in slow VRAM**. A value touched on every pass of the K loop (like the running total `acc`) then makes a VRAM trip every pass.
- **Accumulator maths:** a tile of BM x BN holds BM*BN fp32 numbers (4 bytes each). Per thread that is BM*BN / (warps*32). 64x128 with 4 warps = 8,192 / 128 = **64 numbers per thread**.

### 3. Tensor cores and `mma`
- A normal core does one multiply-add per clock. A tensor core does a small block of a matrix multiply in one instruction, called `mma` in the compiled code.
- fp16 tensor cores were about 6x faster than fp32 CUDA cores (Day 9).
- Check: count `mma` in the compiled PTX. **0 means no tensor cores.**

### 4. Auto-tuning
- You give Triton a list of configs (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages). On the first call for a new shape (the `key`), it runs all of them, keeps the fastest and caches it.
- The best config changes with M: small M wants small tiles (little real work, low memory-bound cost), big M wants bigger tiles (more reuse).
- `num_stages` = pipelining (fetch the next chunk while computing on this one). Each stage costs shared memory: (BM*BK + BK*BN) * 2 bytes per stage.
- Autotuning only finds the best **of your list**, and it costs time (10 to 46 s per new shape here). Real servers tune and warm up **before** taking traffic.

### 5. Benchmarking rules (a number is only useful if you can trust it)
1. Check correctness first.
2. Warm up (the first call includes compilation).
3. Use the **median**, not the mean (3.1, 3.1, 3.2, 3.1, 40 ms has a mean of 10.5 but a median of 3.1).
4. Flush the L2 cache (T4 L2 is 4 MB) so small matrices don't read from cache and fake a speed above the road speed.
5. Synchronise before reading the timer (launches are asynchronous).
6. Compare against the right baseline (cuBLAS measured on your GPU, not the data-sheet peak).
7. Record the GPU clock and power. **The same cuBLAS matmul took 5.66 ms in Experiment A and 7.09 ms in Experiment B.** The GPU had heated up in between.
8. Record the config, shape and library versions.

## Results

### Experiment A: why did the big tiles collapse? (4096^3 fp16)

| Tile (warps) | regs | spill (bytes) | mma | TFLOP/s | % of cuBLAS |
| --- | --- | --- | --- | --- | --- |
| 16x16x16 (1) | 110 | 0 | 0 | 1.14 | 4.7% |
| 32x32x32 (2) | 200 | 0 | 0 | 2.04 | 8.4% |
| 64x64x16 (4) | 200 | 0 | 0 | 3.31 | 13.6% |
| 64x64x32 (4) | 255 | 84 | 0 | 1.02 | 4.2% |
| 64x64x64 (4) | 168 | 502 | 0 | 0.24 | 1.0% |
| 64x128x32 (4) | 64 | 1010 | 0 | **0.09** | 0.4% |
| 64x128x32 (8) | 255 | 84 | 0 | 1.19 | 4.9% |
| 64x128x16 (8) | 202 | 0 | 0 | **3.47** | 14.3% |
| 128x128x32 (8) | 64 | 980 | 0 | **0.08** | 0.3% |
| 128x128x16 (8) | 255 | 140 | 0 | 0.54 | 2.2% |

What it shows:
- **Collapse = spilling.** Both collapsed configs hold 64 accumulator numbers per thread, the compiler gave each thread only 64 registers in total, and about 1 KB per thread spilled. Configs with 32 numbers per thread or fewer worked.
- **Full occupancy (1,024 threads) did not save them.** 64 registers x 1,024 threads = 65,536. The compiler probably squeezed registers to keep the SM full, and that backfired (my guess, not verified).
- **BLOCK_K is a cheap lever.** Halving it from 32 to 16 removed the spills (84 to 0) and made the kernel about 3x faster, for both 64x64 and 64x128.
- **Small tiles sit under the memory ceiling** (ceiling = tile intensity x 242 GB/s): 16x16 has intensity 8, so the ceiling is 1.9 TFLOP/s and it got 59%. 32x32 has intensity 16, so the ceiling is 3.9 and it got 53%.
- **The best clean configs sit at about 3.3 to 3.5 TFLOP/s**, about 91 to 95% of cuBLAS fp32 (3.64). That is the CUDA-core roof, because `mma` = 0 everywhere.

### Experiment B: auto-tuned Triton vs cuBLAS (M tokens through a 4096x4096 weight)

| M | Triton (ms) | cuBLAS (ms) | Triton as % of cuBLAS | Winning config |
| --- | --- | --- | --- | --- |
| 1 | 0.231 | 0.159 | 68.8% | 16x128x32, w4 |
| 16 | 0.240 | 0.160 | 66.5% | 16x128x32, w4 |
| 64 | 0.668 | 0.147 | 22.0% | 64x64x16, w4 |
| 128 | 1.312 | 0.156 | 11.9% | 64x64x16, w4 |
| 256 | 2.445 | 0.241 | 9.8% | 64x64x16, w4 |
| 1024 | 10.08 | 1.141 | 11.3% | 64x64x16, w4 |
| 4096 | 50.07 | 7.088 | 14.2% | 64x64x16, w4 |

- cuBLAS is flat until M = 128, then bends at 256: the Day 9 finding replicated.
- **Triton's knee is at M of about 16**, because its compute roof is about 3.5 TFLOP/s. Effective ridge = 3.5 TFLOP/s / 242 GB/s = about 14 flops/byte. cuBLAS's ridge is about 87 to 143. **The ridge depends on which compute unit you use.**
- At M = 1, Triton reaches 145 GB/s (60% of road speed). cuBLAS reaches about 211 GB/s (87%). Cause of the 30% gap: unknown (candidates: only 2 pipeline stages, a special small-M kernel in cuBLAS). Day 11 can check.
- Autotuning took 10 to 46 s per new shape. Correctness error was about 0.0004 everywhere.

### Experiment C: sustained vs burst

- Clock under load: **510 to 645 MHz** (max 1,590), `SW Power Cap: Active`, 66 to 67 W of 70 W.
- 4096^3: 20.7, then 19.0 and 18.9, ending near 18.3 TFLOP/s (-4.6% over the run). The drop happens in the first second, then it plateaus.
- M=256: starts at 16.9 (GPU still ramping up from idle), settles at 18.7 to 19.5. Same level as 4096^3.
- **Burst vs sustained:** M=256 ran at 35.6 TFLOP/s in a short do_bench burst and about 18.7 when sustained.
- **Shape is not the explanation** for Day 9's M=256 vs 4096^3 difference. GPU heat and power state is.
- Kaggle gave 2 T4s. The second line in each nvidia-smi sample is the unused GPU (300 MHz, about 10 W). The script ran on the first.

## Connections to earlier days

| Earlier topic | What it meant today |
| --- | --- |
| Day 1 memory ladder | Registers are the top rung; spilling pushes values down to VRAM. |
| Day 3 three states | 0.09 TFLOP/s and 5 GB/s are far below both limits, so "under-used". |
| Day 9 tile intensity | Gave the memory ceilings (1.9 and 3.9 TFLOP/s) that small tiles approached. |
| Effective ridge | Triton CUDA-core ridge about 14; cuBLAS tensor-core ridge about 87 to 143. |
| Day 9 batching (M) | Triton can batch about 16 tokens for free; cuBLAS about 128. This is why tensor cores matter for serving. |
| Day 8 benchmarking | GPU power state changed the same kernel by 25%. |

## Answers to the six questions (model answers: rewrite in your own words)

1. **Resource cliff.** A sudden large slowdown when a small change makes some on-chip resource run out. Two ways a big tile runs out: **registers** (the accumulator and A/B pieces don't fit, so the compiler spills to local memory) and **shared memory** (tile size x pipeline stages exceeds about 48 KB per block). Registers also limit occupancy even before spilling.
2. **Spilling.** The compiler can't keep all values in registers (limit 255 per thread, or a cap it chose), so it stores some in local memory, which is physically slow VRAM. Detect it from the compiled kernel: the `n_spills` value is above 0, the PTX has many `st.local` / `ld.local` instructions (the `localops` column), and registers are at or near 255 (or capped low with spills).
3. **No tensor cores.** Count the `mma` instructions in the compiled PTX. 0 means `tl.dot` fell back to ordinary multiply-adds. Second signal: speed stuck near cuBLAS fp32 (about 3.6 TFLOP/s) instead of fp16 tensor-core speed (about 19+).
4. **Auto-tuning.** It tries a list of configs the first time it sees a shape (the key), keeps the fastest and caches it. The best config changes with M because small M has little real work (small tiles waste less and the job is memory-bound), while large M has plenty of work and benefits from reuse in bigger tiles, if they fit in registers and shared memory.
5. **Trustworthy benchmark (any four):** correct result; warm-up; median; L2 flushed; synchronised; right baseline (cuBLAS on the same GPU); stable or recorded clock and power; config and versions recorded.
6. **One-sentence diagnosis:** compute the arithmetic intensity and both limits, then check the compiled kernel for spills, register use, occupancy and tensor-core instructions, and check whether the GPU clock was throttled.

## Warm-up answers (corrected)

- M = tokens (or users) sharing one read of the weights. Time stays flat for small M because the weight read (about 32 MB) costs the same and the extra maths is tiny, so it is memory-bound.
- Effective ridge = peak TFLOP/s / road speed: about 21 / 242 = **87** (sustained) and about 35 / 242 = **143** (burst).
- 32x32 fp16 tile ceiling = 16 x 242 GB/s = 3,872 GFLOP/s = **3.87 TFLOP/s**.
- Accumulator 64x128 fp32 = 8,192 numbers x **4 bytes** = **32,768 bytes**; per thread with 128 threads = **64 numbers**; 65,536 / 128 registers = **512 threads per SM**.

## Mistakes to watch (for the final mixed test)

- Counting bytes with the wrong dtype: the accumulator is **fp32 (4 bytes)**, not fp16 (2 bytes). Check each tensor's dtype.
- Decimal and unit slips: 3.87 TFLOP/s, not "387 GB/s". A ceiling must be below the chip's peak.
- Calling an under-used kernel "memory-bound": earn it with the GB/s number.
- Assuming more occupancy means faster: the collapsed configs had full occupancy (1,024 threads).
- Trusting one benchmark number: record the clock and power; the same matmul varied by 25% in one script.
- My own: I expected Triton to reach 60% of cuBLAS at M=4096. On a T4 it reached 14%, because Triton did not use tensor cores.

## Still unknown (Day 11: Nsight Compute)

- Confirm "no tensor cores" with the GPU's own tensor-pipe counter.
- Why Triton reaches only 60% of road speed at M=1 while cuBLAS reaches 87%.
- Does the same kernel use `mma` on a newer GPU (Ampere or later)? Re-run `day10_triton_tuning.py` on a rented GPU and compare.

## GitHub (Day 10)

```
00-notes/day-10.md                        NEW (this file)
p1-triton-kernels/README.md               UPDATE (Day 10 rows below)
p1-triton-kernels/day10_triton_tuning.py  NEW
p1-triton-kernels/results/day10_results.csv  NEW
p1-triton-kernels/results/day10_plots.png    NEW
```

README rows:

| Experiment | Finding |
| --- | --- |
| Cause of the Day 9 collapse | Register spilling: about 1 KB per thread in local memory when each thread holds 64 accumulator numbers (64x128 w4, 128x128 w8) |
| Tensor-core (mma) instructions found | 0 in all 11 configs, so Triton ran on CUDA cores; best 3.47 TFLOP/s, about cuBLAS fp32 |
| Best auto-tuned Triton vs cuBLAS, M=4096 | 14.2% (2.74 vs about 19.4 TFLOP/s) |
| Best auto-tuned Triton vs cuBLAS, M=1 | 68.8% of cuBLAS, 59.9% of road speed (cuBLAS about 87%) |
| Sustained vs burst (4096^3) | first chunks 19.25 TFLOP/s, last 18.37 (-4.6%); clock 510 MHz vs 1,590 max, power cap active |
| Sustained vs burst (M=256) | first chunks 18.57, last 18.67; short-burst benchmark gave 35.6 |