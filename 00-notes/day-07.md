# Day 7 Notes: Triton basics, block size, array size, fusion (T4)

## 1. Numba (Day 2) vs Triton (Day 7)

| Idea | Numba | Triton |
| --- | --- | --- |
| Who does the work | each thread handles 1 element | each program handles BLOCK_SIZE elements |
| Which piece am I? | blockIdx.x * blockDim.x + threadIdx.x | pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) |
| Safety check | if i < n | mask = offsets < n |
| Round up the launch | math.ceil(n / tpb) | triton.cdiv(n, BLOCK_SIZE) |
| Read / write VRAM | x[i] | tl.load / tl.store |
Triton: I think in chunks of data and the compiler handles threads, warps and shared memory.

## 2. Setup and correctness
Tesla T4, torch 2.11, triton 3.6. Road speed (plain copy): 242 GB/s. Rated T4 bandwidth is 320 GB/s, so a very good kernel gets about 80% (about 256 GB/s).
Correctness (n = 1,000,003, not a multiple of the block size): vector add True, fused relu(2x-1) True. Always check correctness first.

## 3. Experiment A: block size (vector add, 33M numbers)

| BLOCK_SIZE | GB/s |
| --- | --- |
| 32 | 107.3 |
| 64 | 210.1 |
| 128 | 257.6 (best) |
| 256 | 253.0 |
| 512 | 243.0 |
| 1024 | 238.4 |
| 2048 to 8192 | about 237 |
| torch.add | 238.8 |

- Tiny programs are slow: over a million programs, too few bytes requested per program to keep the memory bus busy.
- Best was 128 to 256, not the tutorial's 1024. Gain over 1024 was about 8%. Likely reason (not proven): bigger programs use more registers per thread so fewer fit at once.
- Defaults are not guaranteed best on my hardware. Measure (later: triton.autotune).
- At BLOCK_SIZE 1024 Triton equals torch.add. At the best size it was about 8% faster. For simple ops the library is already near the limit.
- Best result 257.6 GB/s = 80.5% of the rated 320 GB/s. It beat my copy reference (106.6%) because add is read-heavy (2 reads + 1 write), which GDDR6 handles a bit better. The copy test is an estimate, not a hard ceiling.

## 4. Experiment B: array size (BLOCK_SIZE 1024)

| Numbers | Time | GB/s |
| --- | --- | --- |
| 2^14 (0.2 MB) | 4.7 us | 42 |
| 2^16 | 7.4 us | 107 |
| 2^18 | 17.1 us | 184 |
| 2^20 (12.6 MB) | 57 us | 221 |
| 2^22 (50 MB) | 216 us | 233 |
| 2^24 | 847 us | 238 |
| 2^26 | 3.36 ms | 240 |
| 2^27 | 6.69 ms | 241 |

- About 4 us fixed cost per kernel: moving 0.2 MB at 240 GB/s should take about 0.8 us, it took 4.7 us.
- GB/s = bytes / time, so tiny jobs look slow whatever the kernel quality. The plateau starts at about 2^22 numbers (50 MB).
- Triton and torch are identical at every size. Nothing gained by rewriting a simple op.
- LLM link: a decode step on a tiny batch is in the small-job zone, so launch costs dominate. Fusion and CUDA graphs fix that.

## 5. Experiment C: fusion, out = relu(2x - 1), 67M numbers

| Version | Time | Bytes moved | Real GB/s |
| --- | --- | --- | --- |
| 3 PyTorch ops (6 passes) | 6.958 ms | 1.61 GB | 231.5 |
| 1 Triton kernel (2 passes) | 2.331 ms | 0.54 GB | 230.3 |
| torch.compile | 2.124 ms | 0.54 GB | about 253 |

- Speedup 2.98x, bytes ratio 3.0x. Time = bytes / road speed. My prediction (0.537 GB / 242 GB/s = 2.22 ms) was within 5%.
- Both ran at the same real speed. The fused kernel won by sending 3x fewer bytes.
- Fusion keeps in-between values in registers (fastest memory) instead of writing them to VRAM and reading them back. It also cuts kernel launches from 3 to 1.
- torch.compile beat my hand-written kernel by about 9%. Mine used BLOCK_SIZE 1024; the compiler likely chose a better one (see Experiment A). Always benchmark against torch.compile.

## 6. Questions and answers

**Q1. What is fusion and why does it help a memory-bound job?**
Doing several operations in one kernel so the in-between values stay in registers instead of travelling to VRAM and back. A memory-bound job's time is about bytes / memory speed, so 3x fewer bytes gives about 3x less time (measured 2.98x). It also removes extra kernel launches.

**Q2. In Experiment A, why does speed stop improving above a block size?**
Once each program requests enough bytes to keep the memory bus busy (about 128 to 256 here), memory bandwidth is the limit. Bigger programs add nothing, and past about 512 they were slightly slower (about 8%).

**Q3. In Experiment B, why are small arrays slow even for a good kernel?**
Each launch has about 4 us of fixed cost (starting the job and ramping up). When the job takes only a few microseconds, that fixed cost dominates, and GB/s = bytes / time looks low. The plateau starts at about 50 MB.

**Q4. In Experiment C, both ran at the road speed, why was one 3x faster?**
Both kept the memory bus equally busy (231 vs 230 GB/s). The fused kernel sent a third of the bytes down it, and time = bytes / speed.

**Q5. What does an optimal memory-bound kernel look like?**
Correct, running near the hardware's achievable memory speed (about 80% of rated, so about 250 GB/s on a T4), and moving the minimum number of bytes (fused).

## 7. Warm-up drills, corrected
- A. 2 x 32 x 4 x 128 x 2 = 65,536 B = 64 KB per token. 8,192 tokens = 536,870,912 B = about 0.54 GB per user (not 5.3 GB).
- B. 2,500,000 / 512 = 4,882.8, round UP to 4,883 blocks. Threads = 2,500,096, so 96 extra (harmless with a mask). Rounding down (4,882) would leave 416 elements never processed: a silent wrong answer.
- C. fp16 = 2 bytes. 2 reads + 1 write = 3 numbers = 6 bytes. 2 calculations / 6 bytes = 0.33. Memory-bound (below 80).
- D. Decode reads all the weights every step but does only about one token's worth of calculating per user (about 1 calculation per byte), far below the T4's ridge of about 80, so memory-bound.

## 8. Arithmetic habits
1. Blocks: always round UP (cdiv). Extra threads are harmless with a mask. Missing threads silently break the result.
2. Intensity: convert everything to BYTES first (fp16 = 2, fp32 = 4). Count reads AND writes.
3. Sanity-check the size of every answer with a rough estimate (64 KB x 8,000 tokens is about 0.5 GB).

## 9. Is this kernel optimal? (checklist)
1. Is it correct? (Always first.)
2. Memory-bound or compute-bound? (Intensity vs about 80.)
3. If memory-bound: is it at about 80% of rated bandwidth (about 250 GB/s on a T4)? If yes, only moving fewer bytes helps.
4. If far below: is the job too small (fixed launch cost) or is the block size poor?
5. Can neighbouring operations be fused?
6. Does it beat torch.compile? If not, find out why.

## 10. One-line memory trick
Once the road is full, the only way to deliver faster is to send fewer boxes. Fusion sends fewer boxes.