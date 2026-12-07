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