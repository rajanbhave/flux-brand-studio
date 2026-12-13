# Latency & Concurrency Benchmark Report

| Provider | Scenario | Concurrency | Samples (OK/Total) | Error Rate | p50 (ms) | p95 (ms) | p99 (ms) | Client Wall (ms) | Queue (ms) | Inference (ms) | Poll (ms) | Throughput (img/min) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `self_hosted` | cold_start | 1 | 1/1 | 0.00% | 28733.4 | 28733.4 | N/A (n<20) | 30632.98 | 0.05 | 16121.01 | 0.0 | 1.96 |
| `self_hosted` | warm_seq | 1 | 10/10 | 0.00% | 15911.5 | 16381.56 | N/A (n<20) | 17906.22 | 0.05 | 15680.59 | 0.0 | 3.35 |
| `self_hosted` | concurrent | 1 | 8/8 | 0.00% | 15938.75 | 16094.87 | N/A (n<20) | 17840.87 | 0.05 | 15645.84 | 0.0 | 3.36 |
| `self_hosted` | concurrent | 2 | 8/8 | 0.00% | 30861.52 | 32158.83 | N/A (n<20) | 31163.81 | 12918.03 | 16038.55 | 0.0 | 3.61 |
| `self_hosted` | concurrent | 4 | 8/8 | 0.00% | 63378.71 | 64563.64 | N/A (n<20) | 53897.33 | 35761.37 | 15934.45 | 0.0 | 3.63 |
