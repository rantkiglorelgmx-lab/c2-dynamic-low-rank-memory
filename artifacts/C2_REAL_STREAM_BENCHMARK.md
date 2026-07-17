# C2* Real-Stream Benchmark

Generated from the pinned ANN-Benchmarks files by `benchmarks/run_real_streams.py`.
All ratios include the components named in the storage ledger; `total_ratio` includes HNSW.

| Dataset | N × d | r | ε | Exceptions | Payload ratio | Total ratio | Raw→factor R@k | Raw→ANN R@k | C2* target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| GloVe 25 angular | 200,000 × 25 | 5 | 0.91224 | 5.09% | 14.59% | 131.83% | 2.90% | 2.90% | FAIL |
| Last.fm 64 angular | 200,000 × 65 | 13 | 0.08305 | 6.30% | 15.69% | 76.56% | 90.50% | 89.30% | FAIL |

The target requires the certified row bound, at least 80% total storage reduction, and at most 1% mean Recall@k loss.
A failed target is a measured boundary of the C2* assumptions, not a theorem failure.
