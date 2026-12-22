# P1: Triton kernels on a T4

Learning project: write GPU kernels in Triton and judge them against the hardware's limits.
Hardware: free Kaggle T4 (15 GB, 40 SMs). Road speed (measured copy): ___ GB/s.

## How to run
Open a Kaggle notebook with a T4 GPU, save `day07_triton_basics.py` next to it, run `python day07_triton_basics.py`.

## Day 7 results
| Experiment | Finding |
| --- | --- |
| Vector add, block size | Plateau at ___ GB/s (___% of road speed) from BLOCK_SIZE ___ upward |
| Array size | Small arrays are launch-bound; plateau from about 2^__ numbers |
| Fusion (relu(2x-1)) | 3 PyTorch ops: ___ ms. 1 Triton kernel: ___ ms. Speedup ___x (bytes ratio 3x) |

## Key lesson
Memory-bound kernels top out at the memory speed. Past that point, the only way to go faster is to move fewer bytes (fusion).

## Files
- `day07_triton_basics.py`: kernels and benchmarks
- `results/`: CSV of all measurements and a plot

## Day 8 results: fused softmax
| Experiment | Finding |
| --- | --- |
| Fused Triton vs naive (4096 x 4096 fp32) | 0.586 ms vs 2.234 ms = 3.8x faster (bytes ratio 4x) |
| Triton vs torch.softmax | about equal; Triton 1.35x faster at 16384 columns, torch 6% faster at 4096 |
| fp16 vs fp32 | fp16 is 2.01x faster (bytes ratio 2x) |
| Predicted vs measured | fused 0.555 vs 0.586 ms; naive 2.222 vs 2.234 ms |

## Day 9 results: matrix multiplication
| Experiment | Finding |
| --- | --- |
| cuBLAS fp16 4096^3 | 21.0 TFLOP/s |
| Best Triton tile | 32x32x32 (2.03 TFLOP/s = 9.7% of cuBLAS) |
| Tile intensity vs speed | 16x16, 32x32 about 50-60% of memory ceiling; 64x64 and larger collapse (<15%), cause under investigation (Day 10) |
| Batching sweep, M=1 | 0.159 ms (predicted 0.139 ms), 211 GB/s |
| Time flat until M about | 128, then grows (compute-bound); peak throughput gain 164x at M=256 |
| fp16 vs fp32 | tensor cores 6.1x faster (22.1 vs 3.6 TFLOP/s) |

## Day 11: kernel 2 (fused RMSNorm + residual) and profiling
| Item | Finding |
| --- | --- |
| Nsight Compute on Kaggle | Blocked (ERR_NVGPUCTRPERM). Real report pending on a rented sudo machine |
| Fused RMSNorm+residual vs eager, hidden 4096 | 228.8 GB/s (95% of road) vs 41.3 GB/s (17%); 5.5x faster |
| torch.compile, hidden 4096 | 235.7 GB/s (matches the hand-written kernel) |
| Triton matmul SASS on T4 | HMMA = 0, FFMA = 512 (64x64x16) / 2048 (64x128x32), LDL/STL = 1221/1069 on the spill tile |
| Why eager is slower | about 47 bytes/element moved vs 8 for the fused kernel |