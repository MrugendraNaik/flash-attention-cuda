# FlashAttention from Scratch in CUDA C++

A from-scratch implementation of the FlashAttention forward pass (Dao et al., 2022), benchmarked against a naive three-kernel attention and profiled with Nsight Compute on an RTX 4090. The goal is not to beat cuDNN but to show, with hardware counters, what IO-aware tiling changes: the naive version materialises an N×N score matrix in HBM and pays for it in traffic, memory and an extra kernel; the fused version never stores it.

**Headline results (RTX 4090, fp32, B=2, H=8, D=64):** 2.13× faster than the naive pipeline without masking and 3.95× faster with a causal mask at N=8192, with 137× less DRAM traffic (126.7 MB vs 17.4 GB), matching an fp64 reference to within 6×10⁻⁷.

## What's inside

```
src/flash_attn.cu        both implementations, CPU reference, verification, benchmark
build.bat, profile.bat   Windows build and Nsight Compute profiling
Makefile                 Linux: make / make bench / make profile
scripts/profile.sh       Linux profiling script
scripts/ncu_report.py    turns the ncu CSV into a markdown comparison table
results*.csv             benchmark sweeps
profiles/summary_*.md    profiler summaries
```

**Naive baseline.** Three kernels: a shared-memory tiled matmul (16×16 tiles) writes `S = QKᵀ/√d` to global memory, a block-per-row kernel applies the (optionally causal) softmax in place, and a second tiled matmul computes `O = PV`. Each head stores an N×N fp32 matrix, so HBM traffic and memory both grow as O(N²).

**FlashAttention kernel.** One fused kernel. Each 128-thread block owns 16 query rows (4 per warp) and streams K and V through shared memory in tiles of 32 keys. For each tile, lane *j* scores key *j*, the warp finds the tile max and sum with `__shfl_xor_sync`, and the running statistics are rescaled with the online-softmax recurrence (Milakov & Gimelshein, 2018):

```
m_new = max(m, max_j s_j)
l     = l·e^(m − m_new) + Σ_j e^(s_j − m_new)
acc   = acc·e^(m − m_new) + Σ_j e^(s_j − m_new)·V_j
O     = acc / l          (after the last tile)
```

Each lane accumulates two of the 64 output dimensions in registers, so S and P never touch global memory. The design has a few deliberate details. The K tile is padded to 65 columns so 32 lanes reading 32 different rows hit 32 different banks. The 1/√d scale is folded into the Q load. With the causal mask, tiles entirely above the diagonal are skipped. Fully-masked rows are guarded so `exp(−∞ − (−∞))` never produces a NaN.

## Build and run

**Windows** (from the *x64 Native Tools Command Prompt for VS 2022*):

```
build.bat                                   :: defaults to sm_89; set ARCH=sm_86 to change
flash_attn.exe                              :: verify, then sweep N = 512…8192 -> results.csv
flash_attn.exe --causal --csv results_causal.csv
profile.bat                                 :: N=4096; set N=8192 / set CAUSAL=1 to change
```

**Linux:**

```bash
make ARCH=sm_89 && ./flash_attn && ./flash_attn --causal --csv results_causal.csv
make profile
```

Other options: `--n N --b B --h H --iters I --no-naive --no-verify --profile`. The naive path is skipped automatically once its N×N buffer would not fit in GPU memory.

## Testing

| Check | Command | Result |
|---|---|---|
| Correctness vs fp64 CPU reference, N=200 (not a tile multiple), full and causal | built into every run | max abs error ≤ 6.0×10⁻⁷, PASS |
| Flash vs naive at every benchmark size | `max\|diff\|` column of the sweep | ≤ 8.9×10⁻⁷ |
| Out-of-bounds and invalid memory accesses | `compute-sanitizer --tool memcheck flash_attn.exe --n 512 --b 1 --h 2 --iters 1 --csv sanitizer.csv` | 0 errors |
| Shared-memory race hazards | `compute-sanitizer --tool racecheck flash_attn.exe --n 512 --b 1 --h 2 --iters 1 --csv sanitizer.csv` | 0 hazards |

## Results

All measurements on an NVIDIA GeForce RTX 4090 (sm_89, 128 SMs, 24 GB), fp32, B=2, H=8, D=64, averaged over 20 iterations. TFLOPS counts the two matmuls (4·B·H·N²·D FLOPs, halved for causal).

### Benchmark sweep

| N | Naive (ms) | Flash (ms) | Speedup | Flash TFLOPS | | Causal naive (ms) | Causal flash (ms) | Causal speedup |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 512 | 0.191 | 0.142 | 1.35× | 7.58 | | 0.177 | 0.078 | 2.26× |
| 1024 | 0.735 | 0.412 | 1.78× | 10.42 | | 0.706 | 0.249 | 2.83× |
| 2048 | 3.186 | 1.525 | 2.09× | 11.26 | | 2.903 | 0.837 | 3.47× |
| 4096 | 12.136 | 5.685 | 2.13× | 12.09 | | 11.625 | 3.061 | 3.80× |
| 8192 | 48.518 | 22.758 | 2.13× | 12.08 | | 46.497 | 11.777 | 3.95× |

### Nsight Compute, N=8192 (non-causal)

| Kernel | Time (µs) | DRAM BW (% peak) | DRAM traffic (MB) | L2 traffic (MB) | SM throughput (%) | Occupancy achieved / theoretical (%) | Limiter | Regs | Smem bank conflicts |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `flash_attn_fwd` | 24,033 | 0.5 | 126.7 | 33,934 | 91.3 | 24.7 / 25.0 | registers | 167 | 0 |
| `naive_scores` | 20,808 | 21.2 | 4,338.8 | 24,866 | 97.9 | 96.9 / 100 | registers | 39 | 0 |
| `naive_softmax` | 9,952 | 91.8 | 8,644.1 | 20,645 | 12.5 | 96.2 / 100 | registers | 38 | 31,096 |
| `naive_pv` | 20,533 | 21.6 | 4,371.1 | 34,344 | 96.7 | 99.1 / 100 | registers | 37 | 0 |
| **Naive total** | **51,294** | | **17,354.1** | | | | | | |

Nsight Compute locks GPU clocks to base frequency by default, so profiled times run a few percent above the benchmark timings. The N=4096 profile shows the same pattern: 50.6 MB vs 4,293.7 MB of DRAM traffic (85× less).

### Analysis

**DRAM traffic falls by two orders of magnitude, exactly as the arithmetic predicts.** One fp32 pass over S at N=8192 is 16 × 8192² × 4 B = 4.29 GB. The scores kernel writes it once, softmax reads and rewrites it, and the PV kernel reads it again, giving the measured 17.35 GB. Flash reads Q, K and V once (100.7 MB) and writes O (33.6 MB); the measured 126.7 MB is slightly below that sum because part of O is still resident in the 4090's 72 MB L2 cache when the kernel ends. The K/V tiles are re-read by each of the N/16 query blocks, but those re-reads are served from L2: the measured 33.9 GB of L2 traffic matches 512 blocks × 4.19 MB of K and V × 16 heads.

**Only the softmax kernel is memory-bound.** It runs at 92% of peak DRAM bandwidth (905 GB/s), and its dominant stall is waiting on global-memory loads. The two naive matmuls sit at about 21% DRAM utilisation but 97% L1/shared-memory throughput: with 16×16 tiles every FMA needs two shared-memory loads, and their dominant stall is "MIO throttle", waiting for the shared-memory instruction queue (56% of stall cycles in `naive_scores`, 47% in `naive_pv`). They are limited on-chip rather than by HBM. Nsight Compute also flags a 1.5-way bank conflict on the shared-memory *stores* in `naive_scores`: the +1 padding on its K tile makes the column reads conflict-free but makes two of the 32 store addresses share a bank. The non-causal speedup therefore comes from two sources, removing the softmax pass entirely (about 19% of naive time) and replacing two separate matmuls with one fused loop that is faster than either pair.

**The causal speedup grows with N because the naive pipeline cannot exploit the mask.** Naive still computes the full N×N score matrix and multiplies the zeroed half by V, so its time barely changes (48.5 → 46.5 ms at N=8192). Flash skips every tile above the diagonal and nearly halves its time (22.8 → 11.8 ms), so the speedup approaches 4× at long sequences. The non-causal speedup plateaus at about 2.1× because both implementations do O(N²) work. At N=512 it is lower because the grid has only 512 blocks against 384 resident slots (128 SMs × 3 blocks), so the second partial wave leaves most SMs idle.

**Flash is bound by the load/store pipe, not by memory or arithmetic.** DRAM utilisation is 0.5% and the L2 hit rate is 99.7%, so off-chip memory is no longer a factor. The 91% "SM throughput" is the L1/shared-memory path: Nsight Compute reports the LSU (load/store) pipe at 91.3% utilisation by executed instructions, while the most-utilised arithmetic pipe (integer ALU) is at 24.1%. The kernel executes 12.74 billion warp instructions to perform 4.29 billion warp-level FMAs (274.9 GFLOP at N=8192), so only about one instruction in three is an FMA; the rest are mainly the shared-memory loads and warp shuffles that feed them. That is why it reaches about 12 TFLOPS, 14% of the 4090's fp32 peak by Nsight Compute's roofline. There is no warp divergence (100% branch efficiency) and no register spilling.

**Low occupancy is real but not the bottleneck.** nvcc allocates 167 registers per thread for the flash kernel (168 × 128 = 21,504 per block), which fits 3 blocks per SM: 12 of 48 warps, or 25% theoretical occupancy. Registers are not the only limit: with the 64 KB shared-memory carveout the driver chose, 20.6 KB of static shared memory plus 1 KB of driver reserve per block also caps the SM at exactly 3 blocks, so cutting registers alone would not raise occupancy. Nsight Compute estimates that removing the occupancy limit would gain only about 8.7%, because the extra warps would queue on the same saturated LSU pipe; the larger lever is fewer instructions per FMA.

**The bank-conflict padding works.** The flash kernel records zero shared-memory bank conflicts. The conflicts in the softmax kernel come from its 8-entry reduction buffer and are negligible.

## Next steps (ordered by what the profile says)

1. **Vectorised shared-memory loads.** Read K and V as `float4` to cut load instructions 4×, replacing the +1 padding with a swizzled layout so the reads stay aligned and conflict-free. This targets the measured LSU bottleneck directly.
2. **Register tiling and a larger query tile.** Have each thread compute a small block of scores (for example 4 queries × 4 keys) to reuse loaded values; a larger BR also cuts the 34 GB of L2 re-read traffic proportionally.
3. **FP16/BF16 Tensor Cores** via `wmma` or `mma.sync`, as in FlashAttention-2. This is the largest available jump.
4. **Asynchronous copies.** Double-buffer K/V with `cp.async`.
5. **Backward pass**, saving the per-row logsumexp `m + log l` from the forward pass.

## References

- T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022.
- T. Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* ICLR 2024.
- M. Milakov, N. Gimelshein. *Online normalizer calculation for softmax.* arXiv:1805.02867, 2018.
- NVIDIA. *Nsight Compute Kernel Profiling Guide.*
