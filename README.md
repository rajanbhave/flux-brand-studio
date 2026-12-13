# flux-brand-studio

Dual-backend **FLUX** image generation gateway (hosted **Black Forest Labs API** + optional **Azure AI Foundry** + self-hosted **`diffusers` FLUX.1-dev**), **CC0 brand-style LoRA training**, **AWS Bedrock VLM + CLIP/DINOv2 evaluation harness**, and **capacity-aware GPU FinOps benchmarking**.

> **Verification Status (Phase 1 + Phase 2):**
> - **Verified on CPU (Phase 1):** Unified FastAPI gateway, safe BFL/Azure clients (mocked HTTP), `FluxGPUWorker` scheduling & security allowlist (stub backend), CC0 dataset validator, `--dry-run` training config & flow-matching math helpers, Bedrock VLM rubric/balanced pairwise judge (mocked Bedrock), offline FinOps capacity/break-even model, and AWS shell syntax/mocked checks (`31` tests + `ruff`).
> - **Verified Live on AWS GPU + Bedrock (Phase 2):** Real CUDA `FLUX.1-dev` inference & LoRA training on AWS `g6e.2xlarge` (NVIDIA L40S, 44 GiB VRAM, `us-east-1`), CC0 dataset ingestion (24 prints), Bedrock VLM judging (`us.anthropic.claude-sonnet-4-6`), local `CLIPScore`/`DINOv2` correlations, cold/warm/concurrent (`c=1,2,4`) serving benchmarks, and capacity-aware FinOps cost curves in [artifacts/](artifacts).
> - **Optional / Pending API Keys:** Live hosted BFL API (`BFL_API_KEY`) and Azure AI Foundry (`AZURE_BFL_*`) latency/eval runs (covered by mocked unit tests; local `artifacts/eval/cache/` retains generated PNGs so hosted baselines can be added later without relaunching a GPU).

---

## Architecture

```
                        +---------------------------------------+
                        |   Clients / CLI / Eval / Bench (SSM)  |
                        +-------------------+-------------------+
                                            | (localhost:8000 / SSM tunnel)
                                            v
                        +---------------------------------------+
                        |     Unified FastAPI Gateway           |
                        |  POST /v1/generate  |  GET /health    |
                        |  GET /v1/providers  |  POST /adapters |
                        +---+---------------+---------------+---+
                            |               |               |
            provider="bfl"  |  "azure_bfl"  |  "self_hosted"|
                            v               v               v
             +------------------+  +--------------+  +--------------------------+
             |   BFLProvider    |  | AzureBFLProv |  |   FluxGPUWorker (L40S)   |
             | POST /v1/{model} |  | (Optional)   |  | Serialized Executor      |
             | HTTPS Poll Guard |  | Cap Matrix   |  | Contiguous Micro-Batch   |
             | Iso DL + PNG     |  | Sync b64/url |  | LORA_DIR Allowlist       |
             +------------------+  +--------------+  +--------------------------+
                                                                  ^
   +---------------------------+    +-----------------------------+-------------+
   |   CC0 Dataset & Trainer   |    |      Dual-Signal Eval & FinOps Suite      |
   | 24 CC0 Open Access Prints |    | 1) Bedrock Claude Rubric + Balanced A/B   |
   | -> Manifest + SHA-256     |    | 2) Canonical CLIPScore + DINOv2 + Corr    |
   | -> Diffusers FLUX LoRA    |    | 3) Cold / Warm / Concurrency 1,2,4 Bench  |
   |    (packed velocity loss) |    | 4) Capacity-Aware FinOps Cost + Charts    |
   +---------------------------+    +-------------------------------------------+
```

See [SPEC-001](specs/001-flux-brand-studio-mvp.md) for the full EARS-format engineering specification.

---

## Key Design Decisions

1. **Unified Serving & Safe Provider Contracts:**
   - **Direct BFL (`bfl`):** Sends model-specific payloads (omitting `steps`/`guidance` on `flux-pro-1.1`), validates cluster-specific HTTPS `polling_url` against an allowlist, aborts ambiguous `POST` errors (`429`/`5xx`/timeout) without retrying to avoid duplicate billing, downloads `result.sample` via an isolated unauthenticated HTTP client, and normalizes images to PNG under one overall monotonic deadline.
   - **Azure AI Foundry (`azure_bfl`, optional):** Supports `bfl_provider` and `openai_images` routes (`FLUX.2-pro` / `FLUX-1.1-pro`), enforces a provider capability matrix (rejecting unsupported params with HTTP `422`), and decodes `b64_json` or `url` responses.
   - **Self-Hosted Worker (`self_hosted`):** Serializes GPU execution on a dedicated single-thread executor with explicit state transitions (`STARTING / READY / DRAINING / FAILED / STOPPED`), bounded queue + contiguous FIFO micro-batching (`max_batch_size` 1-4), SHA-256 adapter versioning, and `LORA_DIR`-confined discovery/loading. On CPU machines, `auto` mode disables local GPU serving instead of proxying recursively to `127.0.0.1:8000`.
2. **Licensing-Clean Brand Style Dataset ("KOVA Press"):**
   - `configs/dataset_cc0_sources.yaml` curates **24 CC0-1.0 public-domain Japanese woodblock prints** from the Cleveland Museum of Art Open Access API (21 `train`, 3 frozen `reference`) with SHA-256 provenance manifests, avoiding provider ToS issues around hosted synthetic distillation.
   - Self-hosted `FLUX.1-dev` usage is strictly scoped to non-commercial evaluation; trained `.safetensors` weights are gitignored.
3. **Dual-Signal Evaluation Harness:**
   - **20 disjoint held-out prompts** (`configs/prompts_eval.yaml`) across 4 categories, with preflight Bedrock availability verification (`us.anthropic.claude-sonnet-4-6`), atomic per-item caching keyed by server adapter SHA-256 + model ID, 50/50 balanced blind pairwise A/B with reversed-order consistency checks, canonical `CLIPScore`, and exploratory `DINOv2` correlations.
4. **Capacity-Aware FinOps Unit Economics:**
   - Models `g6e.xlarge` (4 vCPU, 32 GiB host RAM, 44 GiB L40S GPU) and `g6e.2xlarge` (64 GiB host RAM fallback) with `Decimal` precision across utilization tiers (`10%` to `100%`), explicitly flagging break-even volumes as `infeasible` whenever `first_cheaper_volume` exceeds modeled monthly capacity.

---

## Quickstart (Local CPU & Offline FinOps)

Requires `uv` and Python 3.12:

```bash
git clone https://github.com/rajanbhave/flux-brand-studio.git
cd flux-brand-studio
cp .env.example .env

# Laptop / CPU install (add --extra eval-vision if running CLIPScore/DINOv2 locally)
uv sync --python 3.12 --extra dev

# Run full unit & integration test suite + linter
uv run pytest -v
uv run ruff check src tests

# Run offline FinOps utilization & capacity break-even model
uv run flux-studio cost-model --sec-per-image 8.4 --out-dir artifacts/cost_model
```

---

## Phase 2 Measured Results (AWS L40S + Bedrock + Vision Embeddings)

### 1. CC0 Brand Dataset ("KOVA Press")
- **24 `CC0-1.0` Japanese woodblock prints** from Cleveland Museum of Art Open Access (`21` train, `3` frozen reference, trigger `"kovapress style"`).

![KOVA Press CC0 Dataset Contact Sheet](artifacts/dataset_contact_sheet.png)

### 2. LoRA Training (`FLUX.1-dev` on NVIDIA L40S)
- `350` steps, `lr=4e-4`, FP32 LoRA master weights + `bfloat16` autocast (`751.84 s`, `25,393.04 MB` peak GPU VRAM, `11,623.83 MB` host RAM, estimated GPU cost `$0.3887`).
- 10-step moving-average flow-matching MSE loss improved from `0.3764` to `0.3373` ([`training_summary.json`](artifacts/training/training_summary.json)).

![LoRA Training Loss Curve](artifacts/training/loss_curve.png)

### 3. Dual-Signal Evaluation (`eval_b962b13b`, 20 held-out prompts)
- Bedrock judge (`us.anthropic.claude-sonnet-4-6`): `$1.6798` total cost, `0` errors across 40 rubric + 26 pairwise invocations (`100.0%` reversed-order repeat consistency on `6/6` repeated prompts). See [`eval_report.md`](artifacts/eval/eval_report.md).

| Candidate | Prompt Adherence (1-5) | Style Consistency (1-5) | Visual Quality (1-5) | CLIPScore | DINOv2 (Exploratory) |
|---|---:|---:|---:|---:|---:|
| `self_hosted_base_prompted` | 3.55 | 2.9 | 3.7 | 0.781 | 0.0756 |
| `self_hosted_lora` | 3.5 | 1.2 | 3.2 | 0.865 | 0.0257 |

- **Balanced Blind Pairwise A/B:** `self_hosted_base_prompted` won `19/20`, `self_hosted_lora` won `1/20` (`5.0%`), ties `0`.
- **Correlations (`n=40`):** Style vs. DINOv2 `Pearson r=0.5079, Spearman rho=0.5936`; Adherence vs. CLIPScore `Pearson r=0.1407, Spearman rho=0.076`.

![Evaluation Comparison Grid](artifacts/eval/eval_grid.png)

**Engineering Findings Caught by the Harness:**
- **Mixed-precision `bf16` LoRA underflow:** Initial training with `bf16` LoRA weights stalled at flat loss (`0.3617 -> 0.3654` over 500 steps). Casting trainable adapter weights to FP32 with `torch.amp.autocast("cuda", dtype=torch.bfloat16)` restored downward loss progression.
- **Bedrock judge truncation:** Initial `maxTokens=512` truncated `15/20` base-prompted rubric responses; raising `maxTokens` to `1024` eliminated all truncation errors (`0` errors).
- **Prompted baseline vs. lightly trained LoRA + CLIPScore blind spot:** Even with FP32 master weights, a 350-step rank-16 LoRA triggered only by `"kovapress style, {prompt}"` over 21 heterogeneous archival museum scans lost `19/20` to explicit style prompting (`self_hosted_base_prompted`) and fell back toward photorealism with occasional literal `"kova"` text leakage. `CLIPScore` rewarded the literal photorealistic outputs (`0.865` vs `0.781`), whereas `DINOv2` aligned with the VLM style scores (`rho=0.5936`), showing why brand-style evals require both a style-aware signal and a strong prompted baseline.

### 4. L40S Serving Latency & Concurrency (`35/35` succeeded, `0.00%` error rate)

| Scenario | N | p50 (ms) | p95 (ms) | Client Wall Mean (ms) | Throughput (img/min) |
|---|---:|---:|---:|---:|---:|
| `cold_start` (`c=1`) | 1 | 28733.4 | 28733.4 | 30632.98 | 1.96 |
| `warm_seq` (`c=1`) | 10 | 15911.5 | 16381.56 | 17906.22 | 3.35 |
| `concurrent` (`c=1`) | 8 | 15938.75 | 16094.87 | 17840.87 | 3.36 |
| `concurrent` (`c=2`) | 8 | 30861.52 | 32158.83 | 31135.42 | 3.61 |
| `concurrent` (`c=4`) | 8 | 63378.71 | 64563.64 | 54136.68 | 3.63 |

![Latency Comparison](artifacts/bench/latency_comparison.png)

### 5. Capacity-Aware FinOps Unit Economics (`16.529 s/image`, `g6e.xlarge`, pricing `2026-12-12`)
- **On-Demand (`$1.861/hr + $12/mo EBS = $1,370.53/mo` fixed, `99.5%` avail):** `10%` util (`15,819` imgs/mo cap) costs `$0.0866/img` (infeasible vs BFL Pro `34,264` & Dev `54,822` break-even); `25%` util (`39,549` cap) drops to `$0.0347/img` (Pro feasible, Dev infeasible); `50%` util (`79,099` cap) hits `$0.0173/img` (both feasible).
- **Spot (`$0.650/hr + $12/mo EBS = $486.50/mo` fixed, `95.0%` avail):** `10%` util (`15,104` cap) costs `$0.0322/img` (Pro `12,163` break-even feasible, Dev `19,461` infeasible); `25%` util (`37,761` cap) reaches `$0.0129/img` (both feasible). See [`cost_model.md`](artifacts/bench/cost_model/cost_model.md).

![Monthly Image Cost vs Volume](artifacts/bench/cost_model/plot_cost_vs_volume.png)

---

## Phase 2 Runbook (Live AWS `g6e.xlarge` + Hosted API + Bedrock Eval)

Prerequisites: gated access accepted for `black-forest-labs/FLUX.1-dev` (`HF_TOKEN`), optional `BFL_API_KEY` (or Azure Foundry deployment), AWS G/VT EC2 quota, and an IAM instance profile with `AmazonSSMManagedInstanceCore` attached for SSM Session Manager access.

```bash
# 1. Prepare CC0 dataset & validate locally
uv run flux-studio dataset cc0 --sources configs/dataset_cc0_sources.yaml --out data/kova_press
uv run flux-studio dataset validate --dataset-dir data/kova_press

# 2. Launch AWS g6e.xlarge (or g6e.2xlarge if 32 GiB host RAM bottlenecks)
AWS_PROFILE=your-profile bash infra/aws/launch_g6e.sh --iam-instance-profile flux-brand-studio-ssm --az us-east-1a

# 3. On GPU instance via SSM: bootstrap, clear DLAMI LD_LIBRARY_PATH, train & serve
bash infra/aws/setup_gpu_box.sh
export LD_LIBRARY_PATH=""
uv run flux-studio train --dataset-dir data/kova_press --output-dir models/loras/kova_press --smoke-test --lr 4e-4
uv run flux-studio train --dataset-dir data/kova_press --output-dir models/loras/kova_press --steps 350 --lr 4e-4
uv run flux-studio serve --host 127.0.0.1 --port 8000 --provider-mode local

# 4. From laptop over SSM port-forward (localhost:8000): run Bench (capturing cold start) & Eval
uv run flux-studio bench --out-dir artifacts/bench --lora-id kova_press
uv run flux-studio eval --prompts configs/prompts_eval.yaml --refs-dir data/kova_press/refs --out-dir artifacts/eval --with-vision-metrics

# 5. Terminate the specific run ID & verify zero orphaned EBS volumes
AWS_PROFILE=your-profile bash infra/aws/teardown_g6e.sh --region us-east-1 --run-id <RUN_ID> --yes
```

---

## License

Code is licensed under **Apache-2.0**. Dataset curation metadata references CC0-1.0 public-domain works from the Cleveland Museum of Art Open Access API. Self-hosted `FLUX.1-dev` usage is subject to Black Forest Labs' non-commercial `FLUX.1-dev` license.
