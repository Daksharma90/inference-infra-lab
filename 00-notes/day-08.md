# Day 8 Notes: Fused softmax in Triton (T4)

## 1. What softmax is
Turns a row of scores into probabilities (positive, sum to 1): exp of each, add up, divide. Example [1, 2, 3] -> [0.09, 0.24, 0.67]. Used at the end of an LLM (next-token probabilities) and inside attention. Runs thousands of times per generated token.
Subtract the row max first: exp(100) overflows fp32 to inf, inf/inf = nan. Measured: without subtracting [nan, nan, nan]; with it (and in my Triton kernel) [0.0900, 0.2447, 0.6652].

## 2. How the kernel works
- One program handles one ROW (grid = number of rows).
- Loads the row once, then in fast on-chip memory: subtract max, exp, sum, divide. Writes the row once.
- Max and sum are "reductions" (combine many numbers into one). Triton's tl.max / tl.sum make the threads cooperate through registers/shared memory.
- mask = cols < n_cols handles rows that are not a power of 2. Maths done in fp32 inside the kernel, result stored in the input dtype.

## 3. Naive vs fused: counting passes over memory
Naive = 5 kernels (max, subtract, exp, sum, divide) = 5 reads + 3 writes = 8 passes. Fused = 1 read + 1 write = 2 passes. Bytes ratio 4x.

## 4. Results (4096 rows, fp32; effective GB/s = useful bytes / time; road speed 242 GB/s)

| Row length | Naive | torch.softmax | Triton fused | Triton vs naive |
| --- | --- | --- | --- | --- |
| 128 | 38.0 | 181.7 | 126.6 | 3.3x |
| 256 | 50.9 | 214.7 | 217.4 | 4.3x |
| 512 | 55.3 | 216.7 | 219.9 | 4.0x |
| 1024 | 57.6 | 211.5 | 227.0 | 3.9x |
| 2048 | 59.2 | 211.0 | 229.4 | 3.9x |
| 4096 | 60.1 | 242.6 | 229.1 | 3.8x |
| 8192 | 61.0 | 237.0 | 229.9 | 3.8x |
| 16384 | 61.3 | 169.5 | 229.2 | 3.7x |

- Naive runs at about 25% of road speed: it is slow because it moves 4x the bytes, not because the maths is slow.
- Triton fused is flat at about 229 GB/s (about 95% of road speed, about 72% of the rated 320).
- torch.softmax: best at 4096 and 8192 (242.6 = 100% of road), weaker at 1024-2048 (Triton 7-9% faster), and dropped at 16384 (169.5; Triton 1.35x faster, likely because PyTorch switches to a multi-pass method for long rows).
- At N=128 PyTorch beat Triton (181.7 vs 126.6): tiny job, fixed costs dominate, and PyTorch is tuned for short rows.
- My prediction that Triton would dip at very long rows was wrong: it held steady up to 16384 columns (64 KB row).

## 5. Predicted vs measured (4096 x 4096 fp32)

| | Moves | Predicted (bytes / 242 GB/s) | Measured |
| --- | --- | --- | --- |
| Fused | 134 MB | 0.555 ms | 0.586 ms (+5.6%) |
| Naive | 537 MB | 2.222 ms | 2.234 ms (+0.5%) |
| torch.softmax | | | 0.553 ms |
Count bytes, divide by road speed, and you know how fast a memory-bound kernel should be.

## 6. fp32 vs fp16

| Row length | fp32 | fp16 | Speedup |
| --- | --- | --- | --- |
| 1024 | 0.147 ms | 0.076 ms | 1.94x |
| 4096 | 0.585 ms | 0.292 ms | 2.01x |
| 8192 | 1.166 ms | 0.579 ms | 2.01x |
Speedup = bytes ratio (2.0): the kernel is purely memory-bound. The small shortfall at 1024 is the fixed launch cost (about 4 us). Time grows in a straight line with row length (time proportional to bytes).

## 7. torch.compile on the naive code

| Row length | compile(naive) | torch.softmax | Naive eager |
| --- | --- | --- | --- |
| 1024 | 0.150 ms | 0.158 ms | 0.582 ms |
| 4096 | 0.556 ms | 0.548 ms | 2.234 ms |
The compiler fused the five kernels into about one and matched the library. Try torch.compile first. Write custom kernels where the compiler cannot (attention, quantized matmuls, custom layouts).

## 8. Questions and answers
**Q1. Why does naive move 4x more bytes?** 5 separate kernels = 5 reads + 3 writes = 8 passes over the matrix. Fused reads once and writes once = 2 passes. 8 / 2 = 4. Measured: 3.7x to 4.3x slower.
**Q2. Why subtract the row max?** exp of a big number overflows (exp(100) = inf in fp32), and inf/inf = nan. Subtracting the max keeps every exp at most 1 and gives the same final answer.
**Q3. What is a reduction and why is it a job for on-chip memory?** Combining many numbers into one (max, sum). Threads each hold part of the row and pass partial results to each other. That traffic stays in registers and shared memory (fast) instead of going out to VRAM. Triton's tl.max and tl.sum do this.
**Q4. Why was fp16 faster, and how does it connect to quantization?** fp16 is 2 bytes per number instead of 4. The job is memory-bound, so time is proportional to bytes: measured 2.01x faster. Decode is also memory-bound and mostly reads weights, so 4-bit weights (a quarter of fp16's bytes) can cut memory traffic by up to 4x (in practice less because of dequantization and KV-cache reads).
**Q5. What limits one-program-per-row softmax on very long rows?** The whole row must fit on-chip (registers and shared memory). Past some length it spills or fewer programs can run at once. Attention rows grow with context length, which is why FlashAttention processes rows in tiles with an online softmax. (In my test, 16384 columns was still fine.)

## 9. Three states of a program (from the Day 8 warm-up)

| State | How you can tell | Example |
| --- | --- | --- |
| Memory-bound | GB/s near road speed (about 80% of rated, about 250) | Vector add, fused softmax |
| Compute-bound | Calculations per second near the chip's peak | Big matrix multiply |
| Neither: under-used | Far below BOTH limits (too few threads, or overhead) | 1 thread per block (9.7 GB/s), decode step (12% of memory speed) |
"Memory-bound" is a diagnosis you earn with the number, not a default for anything slow.

## 10. Warm-up recall (corrected)
- Memory ladder with T4 sizes: registers 65,536 per SM (about 64 per thread at full occupancy) -> shared memory 64 KB per SM (48 KB per block) -> L2 4 MB -> VRAM about 15 GB.
- 1 thread per block is slow: (1) a warp is 32 lanes and only 1 does work (about 1/32 speed); (2) an SM holds only about 16 blocks, so about 16 threads instead of up to 1,024 - too little work in flight to hide memory waiting. The memory bus was almost idle (9.7 of 256 GB/s), so it was NOT memory-bound.
- 3,000,000 / 256 = 11,718.75 -> 11,719 blocks, 64 extra threads, safe with a mask.

## 11. Important points to remember
1. Memory-bound kernel time is about bytes / road speed. Count bytes, predict the time.
2. Fusion removes passes over memory: 8 down to 2 passes is about 4x faster.
3. Memory-bound speed is proportional to bytes per number: fp16 is 2x faster than fp32, so 4-bit weights could be up to about 4x less traffic than fp16.
4. A good Triton kernel reaches about 95% of the road speed and can match or beat PyTorch's built-in kernel, but only sometimes (best at some sizes, worse at others).
5. Try torch.compile before writing custom kernels.
6. Tiny jobs are dominated by fixed launch cost, so don't judge kernels on them.
7. Interview line: "Softmax is memory-bound, so I fuse the max, exp, sum and divide into one pass to read and write each row once, which cut memory traffic 4x and matched the predicted time to within 6%."

## 12. One-line memory trick
Eight trips to the warehouse became two. The cook was never slow, the trips were.