# Evaluation Report (Exploratory Study)

- **Run ID:** `eval_b962b13b`
- **Held-out Prompts:** 20 (4 categories; exploratory sample size)
- **Judge Cost:** $1.6798 (errors: 0)

## Per-Candidate Mean Scores

| Candidate | Prompt Adherence (1-5) | Style Consistency (1-5) | Visual Quality (1-5) | CLIPScore | DINOv2 (Exploratory) |
|---|---:|---:|---:|---:|---:|
| `self_hosted_base_prompted` | 3.55 | 2.9 | 3.7 | 0.781 | 0.0756 |
| `self_hosted_lora` | 3.5 | 1.2 | 3.2 | 0.865 | 0.0257 |

## Balanced Blind Pairwise A/B (`self_hosted_lora` vs `self_hosted_base_prompted`)

- **LoRA Wins:** 1 / 20 (5.0%)
- **Base Wins:** 19 | **Ties:** 0
- **Reversed-Order Repeat Consistency:** 100.0% (6 repeated prompts)

## VLM vs. Objective Embedding Correlations

- **Prompt Adherence vs CLIPScore (n=40):** Pearson r=0.1407, Spearman rho=0.076
- **Style Consistency vs DINOv2 (n=40):** Pearson r=0.5079, Spearman rho=0.5936

Visual Comparison Grid: `eval_grid.png`
