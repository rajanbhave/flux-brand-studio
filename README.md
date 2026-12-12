# flux-brand-studio

Dual-backend **FLUX** image generation gateway (hosted **Black Forest Labs API** + optional **Azure AI Foundry** + self-hosted **`diffusers` FLUX.1-dev**), **CC0 brand-style LoRA training**, **AWS Bedrock VLM + CLIP/DINOv2 evaluation harness**, and **capacity-aware GPU FinOps benchmarking**.

> **Verification Status (Phase 1 vs. Phase 2):**
> - **Verified on CPU (Phase 1):** Unified FastAPI gateway, safe BFL/Azure clients (mocked HTTP), `FluxGPUWorker` scheduling & security allowlist (stub backend), CC0 dataset validator, `--dry-run` training config & flow-matching math helpers, Bedrock VLM rubric/balanced pairwise judge (mocked Bedrock), offline FinOps capacity/break-even model, and AWS shell syntax/mocked checks.
> - **Source-only / Pending Live Execution (Phase 2):** Real CUDA `FLUX.1-dev` inference & LoRA training on AWS `g6e.xlarge`, live BFL/Azure API latency & image outputs, live Bedrock VLM judging, Docker build, and populated `artifacts/`.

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
   - `configs/dataset_cc0_sources.yaml` curates **24 CC0-1.0 public-domain woodblock prints** from the Art Institute of Chicago Open Access API (21 `train`, 3 frozen `reference`) with SHA-256 provenance manifests, avoiding provider ToS issues around hosted synthetic distillation.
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

## Phase 2 Runbook (Live AWS `g6e.xlarge` + Hosted API + Bedrock Eval)

Prerequisites: gated access accepted for `black-forest-labs/FLUX.1-dev` (`HF_TOKEN`), `BFL_API_KEY` (or Azure Foundry deployment), AWS G/VT EC2 quota, and an IAM instance profile with `AmazonSSMManagedInstanceCore` attached for SSM Session Manager access.

```bash
# 1. Prepare CC0 dataset & validate locally
uv run flux-studio dataset cc0 --sources configs/dataset_cc0_sources.yaml --out data/kova_press
uv run flux-studio dataset validate --dataset-dir data/kova_press

# 2. Launch AWS g6e.xlarge (use --instance-type g6e.2xlarge if 32 GiB host RAM bottlenecks)
AWS_PROFILE=your-profile bash infra/aws/launch_g6e.sh

# 3. Transfer repo + data/kova_press to the GPU instance (via git clone + scp/s3), then bootstrap:
bash infra/aws/setup_gpu_box.sh
uv run flux-studio train --dataset-dir data/kova_press --output-dir models/loras/kova_press --smoke-test
uv run flux-studio train --dataset-dir data/kova_press --output-dir models/loras/kova_press --steps 800
uv run flux-studio serve --host 127.0.0.1 --port 8000 --provider-mode local

# 4. From laptop over SSM port-forward (localhost:8000): run Bench (first, capturing cold start) & Eval
uv run flux-studio bench --out-dir artifacts/bench --lora-id kova_press
uv run flux-studio eval --prompts configs/prompts_eval.yaml --refs-dir data/kova_press/refs --out-dir artifacts/eval --with-vision-metrics

# 5. Terminate the specific run ID & verify zero orphaned EBS volumes
AWS_PROFILE=your-profile bash infra/aws/teardown_g6e.sh --region us-east-1 --run-id <RUN_ID> --yes
```

---

## License

Code is licensed under **Apache-2.0**. Dataset curation metadata references CC0-1.0 public-domain works from the Art Institute of Chicago Open Access API. Self-hosted `FLUX.1-dev` usage is subject to Black Forest Labs' non-commercial `FLUX.1-dev` license.
