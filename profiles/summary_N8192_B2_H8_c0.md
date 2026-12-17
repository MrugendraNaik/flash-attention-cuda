| Kernel | Time (µs) | DRAM BW (% peak) | HBM traffic (MB) | L2 traffic (MB) | SM throughput (%) | Occupancy achieved / theoretical (%) | Occupancy limiter | Regs | Smem (KB) | Smem bank conflicts |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `flash_attn_fwd` | 24032.8 | 0.5 | 126.7 | 33933.7 | 91.3 | 24.7 / 25.0 | registers | 167 | 20.1 | 0 |
| `naive_scores` | 20808.0 | 21.2 | 4338.8 | 24865.9 | 97.9 | 96.9 / 100.0 | registers | 39 | 2.1 | 0 |
| `naive_softmax` | 9952.4 | 91.8 | 8644.1 | 20644.5 | 12.5 | 96.2 / 100.0 | registers | 38 | 0.0 | 31096 |
| `naive_pv` | 20533.3 | 21.6 | 4371.1 | 34343.6 | 96.7 | 99.1 / 100.0 | registers | 37 | 2.0 | 0 |

**Naive total:** 51293.7 µs, 17354.1 MB of HBM traffic  
**Flash:** 24032.8 µs, 126.7 MB of HBM traffic  
**Speedup:** 2.13x, **HBM traffic reduced:** 137.0x
