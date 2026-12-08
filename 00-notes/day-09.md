# Day 9: Matrix multiplication (tiling, tensor cores, batching)

## 1. Warm-up answers
1. **fp16 softmax was 2.01x faster than fp32.** Softmax does very little maths per number, so it is memory-bound. Memory-bound time = bytes moved ÷ road speed. fp16 is 2 bytes per number instead of 4, so the bytes are half, the road speed is the same, and the time is half. If it were compute-bound, halving bytes would not give 2x.
2. **2048 x 2048 fp16 matmul.**
   - Calculations: 2 x 2048^3 = about 17.2 billion.
   - Bytes: 3 matrices x 2048^2 numbers x 2 bytes = about 25.2 MB.
   - Intensity: 17.2 billion ÷ 25.2 MB = about 683 flops/byte. That is far above the ridge, so it is compute-bound.
   - Shortcut: for a square matmul of size N, intensity = N ÷ 3.
3. **Three states of a program** (measure BOTH numbers to tell):
   - Memory-bound: GB/s is near the road speed (about 242 to 257 on my T4).
   - Compute-bound: TFLOP/s is near what cuBLAS reaches.
   - Under-used: both are far below their limits (too few threads, overhead, bad settings).
   - "Memory-bound" must be earned by the GB/s number.

## 2. Concepts
- **Matmul:** C = A x B, where A is M x K and B is K x N. Calculations = 2 x M x N x K. Every linear layer in a transformer (Q, K, V, output, feed-forward) is a matmul of tokens against weights. It is most of an LLM's work.
- **Naive matmul is slow:** if every output fetches its own row and column, that is about 1 calculation per 2 bytes (intensity about 0.5), far below the ridge. It is memory-bound and the cores starve.
- **Tiling is the fix:** each program computes a tile (BM x BN) of C. It loops along K, loads a tile of A and a tile of B, multiplies them, and adds to a running total. Each loaded number is reused many times.
- **Tile intensity (fp16) = BM x BN ÷ (BM + BN).** It comes from flops 2·BM·BN·BK over bytes 2·BK·(BM+BN).

| Tile | Intensity |
| --- | --- |
| 16x16 | 8 |
| 32x32 | 16 |
| 64x64 | 32 |
| 128x64 | 42.7 |
| 128x128 | 64 |

- **Bigger tiles mean more reuse and more intensity**, until registers and shared memory (Day 1 ladder) run out.
- **`tl.dot`** uses the tensor cores. The running total `acc` is kept in fp32 so rounding errors do not pile up over thousands of additions. It is converted to fp16 at the end.
- **Prefill vs decode (Day 4):** prefill has a big M, so it is compute-bound. Decode has M = number of users, so intensity is about M, and with 1 user it is memory-bound.

## 3. Results (Kaggle T4)
**Correctness:** all three shapes OK (error about 0.0003), including odd sizes. The masks work.

**Experiment B: M tokens through one 4096x4096 weight matrix (33.6 MB), fp16, cuBLAS**

| M | Time | GB/s | TFLOP/s | State |
| --- | --- | --- | --- | --- |
| 1 | 0.159 ms | 211 | 0.21 | memory-bound |
| 32 | 0.144 ms | 236 | 7.4 | memory-bound (best bandwidth) |
| 128 | 0.157 ms | 227 | 27.4 | memory-bound, at the edge |
| 256 | 0.248 ms | 152 | 34.6 | the knee |
| 512 | 0.599 ms | 70 | 28.7 | compute-bound |
| 4096 | 6.26 ms | 16 | 22.0 | compute-bound |

- M = 1 prediction was 0.139 ms, real 0.159 ms (87% of road speed). Good.
- Time is flat until M of about 128. One user and 128 users cost the same, because they share one read of the weights.
- Throughput vs M = 1: 130x at M = 128, 164x at M = 256 (but each step is 58% slower), then falls (104x at M = 4096).
- Sanity check: M = 4096 is the same problem as 4096^3. It took 6.26 ms against 6.54 ms in Experiment A.
- **Effective ridge:** peak TFLOP/s ÷ road speed. Burst peak 34.6 ÷ 0.242 = about 143. Sustained peak 21 ÷ 0.242 = about 87. The real knee (M of 128 to 256) matches the burst number.
- TFLOP/s drops as kernels run longer (34.6 to 22.0). Likely cause: the T4's 70 W power limit lowering the clock. This is my best explanation and is not proven.

**Experiment A: Triton tile sizes at 4096^3 fp16 (cuBLAS = 21.0 TFLOP/s)**

| Tile | Measured | % of memory ceiling (intensity x 242 GB/s) |
| --- | --- | --- |
| 16x16 | 1.13 TFLOP/s | 58% |
| 32x32 | 2.03 | 52% |
| 64x64 | 1.04 | 13% |
| 64x128 | 0.09 | 1% |
| 128x64 | 0.09 | 1% |
| 128x128 | 0.08 | 0.5% |

- Small tiles follow the memory-bound model. From 64x64 up it collapses, so it is the "under-used" state: something other than bytes or maths is the limit.
- The best tile (2 TFLOP/s) is below even cuBLAS fp32 (3.64), so my kernel is not using the tensor cores well here.
- **I predicted bigger tiles would approach cuBLAS. That was wrong.** Likely causes (unconfirmed): too many registers per thread (spilling), Triton's weaker path on the older Turing (T4) generation, and untuned `num_warps`, `num_stages` and `BLOCK_K`. Day 10 diagnoses this.
- Good target: 60 to 90% of cuBLAS. I got at most about 10%.

**Experiment C: fp32 vs fp16 (cuBLAS 4096^3):** 3.64 vs 22.11 TFLOP/s = **6.1x**. A smaller type means fewer bytes (memory-bound) AND tensor cores (compute-bound). This is the groundwork for quantization.

## 4. The five questions (answers)
1. **What is tiling and why does it raise intensity?** Instead of each output fetching its own row and column, a program loads a small block of A and B once and reuses it for many outputs. The same bytes feed more calculations. fp16 tile intensity = BM x BN ÷ (BM + BN).
2. **Why keep the running total in fp32?** A matmul adds thousands of numbers. fp16 has few digits of precision, so rounding errors would pile up. fp32 keeps them small, and the result is converted to fp16 once at the end.
3. **Why is time flat at small M, and where does it rise?** At small M the job is memory-bound. The cost is reading the weights once, and extra tokens reuse the same read for free. It starts rising at the knee (M of 128 to 256 on my T4), where intensity passes the effective ridge (about 90 to 145) and the cores become the limit.
4. **Why is fp16 matmul so much faster than fp32?** fp16 uses the tensor cores (special matrix machines). fp32 uses the ordinary CUDA cores. I measured 22.1 vs 3.6 TFLOP/s, which is 6.1x.
5. **What does Experiment B say about batch size?** Batch up to about the knee (M of about 128 here). You get over 100x the tokens per second at almost the same step time. Past the knee, throughput barely improves while every user's latency grows. In real serving, KV-cache memory usually limits the batch first.

## 5. Rules to remember
- Check correctness first, then which side of the ridge (intensity vs ridge), then GB/s or TFLOP/s against the right limit.
- The ridge is not one fixed number. It depends on which peak you use (sustained about 87, burst about 143 on my T4).
- Judge a kernel against cuBLAS, not the data-sheet peak (65 TFLOP/s fp16 is not reachable on this T4).
- A first-draft kernel at 10% of cuBLAS is a finding to diagnose, not something to hide.
- Do not over-read differences of about 10% (M = 32 beat M = 1 slightly: noise and kernel choice).

## 6. Links to earlier days
- Day 1: tensor cores, the memory ladder (tiles live in registers and shared memory).
- Day 3: roofline, ridge, decode intensity is about the number of users.
- Day 4: prefill (big M, compute-bound) vs decode (small M, memory-bound).
- Day 5/6: KV cache limits batch size; throughput vs latency; continuous batching.
- Day 7/8: bytes ÷ road speed gives the predicted time (M = 1 prediction worked).

## 7. Mistakes to avoid
- Calling a slow kernel "memory-bound" without checking GB/s (A's big tiles were not).
- Predicting the result before checking what actually limits the kernel (my tile prediction was wrong).
- Using one ridge number for everything.

## 8. Open for Day 10
- Why do tiles 64x64 and larger collapse? Check registers and spills, check for tensor-core instructions in the compiled code, and tune `num_warps`, `num_stages` and `BLOCK_K`.
- Is the T4 clock dropping on long kernels (power limit)?