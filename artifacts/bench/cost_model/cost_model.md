# Capacity-Aware GPU FinOps Cost Model

- **Pricing Effective Date:** 2026-12-12
- **Throughput Assumption:** 16.529s / image (0.0605 img/s)
- **Hosted Baselines:** BFL Pro `$0.040`/img | BFL Dev `$0.025`/img
- *Note: Serving compute is modeled independently from one-time LoRA training and Bedrock judge evaluation costs.*

## g6e.xlarge (On-Demand)

- **Hourly Rate:** `$1.861/hr` | **Storage (EBS gp3):** `$12.00/mo` | **Monthly Fixed:** `$1,370.53/mo` | **Availability:** `99.5%`

| Utilization | Monthly Capacity | Effective $/Image | Break-Even vs BFL Pro | Break-Even vs BFL Dev |
|---:|---:|---:|---:|---:|
| 10% | 15,819 | $0.0866 | 34,264 (infeasible) | 54,822 (infeasible) |
| 25% | 39,549 | $0.0347 | 34,264 (feasible) | 54,822 (infeasible) |
| 50% | 79,099 | $0.0173 | 34,264 (feasible) | 54,822 (feasible) |
| 75% | 118,649 | $0.0116 | 34,264 (feasible) | 54,822 (feasible) |
| 80% | 126,559 | $0.0108 | 34,264 (feasible) | 54,822 (feasible) |
| 100% | 158,199 | $0.0087 | 34,264 (feasible) | 54,822 (feasible) |

## g6e.xlarge (Spot (Interruptible Scenario))

- **Hourly Rate:** `$0.650/hr` | **Storage (EBS gp3):** `$12.00/mo` | **Monthly Fixed:** `$486.50/mo` | **Availability:** `95.0%`

| Utilization | Monthly Capacity | Effective $/Image | Break-Even vs BFL Pro | Break-Even vs BFL Dev |
|---:|---:|---:|---:|---:|
| 10% | 15,104 | $0.0322 | 12,163 (feasible) | 19,461 (infeasible) |
| 25% | 37,761 | $0.0129 | 12,163 (feasible) | 19,461 (feasible) |
| 50% | 75,522 | $0.0064 | 12,163 (feasible) | 19,461 (feasible) |
| 75% | 113,283 | $0.0043 | 12,163 (feasible) | 19,461 (feasible) |
| 80% | 120,835 | $0.0040 | 12,163 (feasible) | 19,461 (feasible) |
| 100% | 151,044 | $0.0032 | 12,163 (feasible) | 19,461 (feasible) |
