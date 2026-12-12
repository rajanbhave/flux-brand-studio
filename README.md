# flux-brand-studio

Dual-backend **FLUX** image generation gateway (hosted **Black Forest Labs API** + optional **Azure AI Foundry** + self-hosted **`diffusers` FLUX.1-dev**), **CC0 brand-style LoRA training**, **AWS Bedrock VLM + CLIP/DINOv2 evaluation harness**, and **capacity-aware GPU FinOps benchmarking**.

> **Project Status (Phase 1 Complete, Phase 2 Live Runs Pending):**
> All core service code, safe BFL/Azure clients, micro-batching GPU worker, flow-matching FLUX LoRA trainer, Bedrock VLM + vision embedding eval harness, offline FinOps cost model, AWS EC2 scripts, and CPU unit tests are implemented and verified. Live GPU LoRA training, live API latency measurements, and live Bedrock evaluation artifacts (`artifacts/`) are pending Phase 2 execution on AWS `g6e.xlarge` and hosted APIs.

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
             | POST /v1/{model} |  | (Optional)   |  | State Machine + Queue    |
             | Allowlist Poll   |  | Cap Matrix   |  | Contiguous Micro-Batch   |
             | Norm -> PNG      |  | Sync b64/url |  | LORA_DIR Allowlist       |
             +------------------+  +--------------+  +--------------------------+
                                                                  ^
   +---------------------------+    +-----------------------------+-------------+
   |   CC0 Dataset & Trainer   |    |      Dual-Signal Eval & FinOps Suite      |
   | 24 CC0 Open Access Prints |    | 1) Bedrock Claude Rubric + Balanced A/B   |
   | -> Manifest + SHA-256     |    | 2) Canonical CLIPScore + DINOv2 + Corr    |
   | -> Diffusers FLUX LoRA    |    | 3) Cold / Warm / Concurrency 1,2,4 Bench  |
   |    (packed latents + RF)  |    | 4) Capacity-Aware FinOps Cost + Charts    |
   +---------------------------+    +-------------------------------------------+
```

See [SPEC-001](specs/001-flux-brand-studio-mvp.md) for the full EARS-format engineering specification.

---

## Key Design Decisions

1. **Unified Serving & Safe Provider Contracts:**
   - **Direct BFL (`bfl`):** Submits `POST /v1/{model}` (`output_format: "png"`), validates the cluster-specific `polling_url` against an allowlist, polls safely without blindly retrying ambiguous `POST` failures (preventing double billing), omits `x-key` when downloading signed `result.sample` URLs, and normalizes images to PNG.
   - **Azure AI Foundry (`azure_bfl`, optional):** Supports both `bfl_provider` and `openai_images` routes (`FLUX.2-pro` / `FLUX-1.1-pro`), enforces a provider parameter capability matrix (rejecting unsupported options with HTTP `422` pre-request), and decodes `b64_json` or `url` payloads.
   - **Self-Hosted Worker (`self_hosted`):** Protects a single `bf16` `FluxPipeline` (`FLUX.1-dev`) with an explicit state machine (`STARTING / READY / DRAINING / FAILED / STOPPED`), bounded `asyncio.Queue`, contiguous FIFO micro-batching (default `max_batch_size=1`, configurable up to `4` with overflow slot), per-item deterministic seeds, and `LORA_DIR`-confined adapter loading (`../` traversal blocked).
2. **Licensing-Clean Brand Style Dataset ("KOVA Press"):**
   - Instead of distilling hosted FLUX API outputs into another model (restricted by BFL/Microsoft terms), `configs/dataset_cc0_sources.yaml` curates **24 CC0-1.0 public-domain woodblock prints** from the Art Institute of Chicago Open Access API (21 train, 3 frozen reference prints) with SHA-256 provenance manifests, plus `flux-studio dataset import` for bring-your-own licensed art.
   - Self-hosted `FLUX.1-dev` inference and LoRA training are scoped strictly to non-commercial evaluation under Black Forest Labs' `FLUX.1-dev` license; trained `.safetensors` weights are gitignored.
3. **Dual-Signal Evaluation Harness:**
   - **20 disjoint held-out prompts** (`configs/prompts_eval.yaml`) across `in_domain`, `out_of_domain`, `compositional`, and `fine_detail`.
   - **AWS Bedrock VLM Judge (`BedrockVLMJudge`):** Scores single images (1-5 adherence, style consistency, visual quality) with 3 brand reference images in-context, and runs **50/50 balanced blind pairwise A/B** plus a reversed-order repeat subset to measure judge position-flip rate.
   - **Objective Embeddings:** Canonical `CLIPScore = 2.5 * max(cos, 0)` + exploratory `DINOv2` style proximity, reporting both Pearson `r` and Spearman `rho`.
4. **Capacity-Aware FinOps Unit Economics:**
   - Models `g6e.xlarge` (4 vCPU, 32 GiB host RAM, 44 GiB L40S GPU) and `g6e.2xlarge` (64 GiB host RAM fallback) across utilization tiers (`10%` to `100%`) for On-Demand (`availability=0.995`) and Spot (`availability=0.95`).
   - Explicitly flags break-even volumes as **`infeasible`** whenever `first_cheaper_volume = floor(monthly_fixed / api_price) + 1` exceeds `monthly_capacity` at that utilization tier.

---

## Quickstart (Local CPU & Offline FinOps)

Requires `uv` and Python 3.12:

```bash
git clone https://github.com/rajanbhave/flux-brand-studio.git
cd flux-brand-studio
cp .env.example .env

# Install lightweight CPU environment + test suite
uv sync --python 3.12 --extra dev

# Run full unit & integration test suite + linter
uv run pytest -v
uv run ruff check src tests

# Run offline FinOps utilization & capacity break-even model
uv run flux-studio cost-model --sec-per-image 8.4 --out-dir artifacts/cost_model
```

---

## Unified API Contract

Start the gateway locally (or behind an AWS SSM tunnel):

```bash
uv run flux-studio serve --host 127.0.0.1 --port 8000
```

Example request:

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/generate \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "self_hosted",
    "prompt": "kovapress style, an espresso machine on a studio counter",
    "width": 1024,
    "height": 1024,
    "steps": 28,
    "guidance": 3.5,
    "seed": 42,
    "lora_id": "kova_press",
    "lora_scale": 0.9
  }'
```

### Canonical HTTP Error Mapping

| Error Condition | HTTP Status | Error Code |
|---|---:|---|
| Schema invalid or unsupported provider parameter | `422` | `unsupported_parameter` |
| Adapter path traversal / invalid `.safetensors` filename | `400` | `adapter_security_error` |
| Provider not configured or adapter not registered | `404` | `provider_not_configured` / `adapter_not_found` |
| Upstream API failure or ambiguous POST timeout | `502` | `upstream_provider_error` / `ambiguous_submission` |
| GPU worker not `READY` or bounded queue saturated | `503` | `worker_unavailable` / `queue_full` |
| Upstream polling or remote server timeout | `504` | `upstream_timeout` |

---

## Phase 2 Runbook (Live AWS `g6e.xlarge` + Hosted API + Bedrock Eval)

Live GPU and API benchmarks are intentionally **not fabricated** in Phase 1. Run Phase 2 with real credentials:

```bash
# 1. Prepare CC0 dataset & validate locally
uv run flux-studio dataset cc0 --sources configs/dataset_cc0_sources.yaml --out data/kova_press
uv run flux-studio dataset validate --dataset-dir data/kova_press

# 2. Launch AWS g6e.xlarge (On-Demand default, or pass --spot)
AWS_PROFILE=your-profile bash infra/aws/launch_g6e.sh

# 3. On the GPU instance: bootstrap, 1-step smoke test, train LoRA, and start FastAPI
bash infra/aws/setup_gpu_box.sh
uv run flux-studio train --dataset-dir data/kova_press --output-dir models/loras/kova_press --smoke-test
uv run flux-studio train --dataset-dir data/kova_press --output-dir models/loras/kova_press --steps 800
uv run flux-studio serve --host 127.0.0.1 --port 8000 --provider-mode local

# 4. From laptop over SSM port-forward (localhost:8000): run Eval + Latency/Cost Bench
uv run flux-studio eval --prompts configs/prompts_eval.yaml --refs-dir data/kova_press/refs --out-dir artifacts/eval --with-vision-metrics
uv run flux-studio bench --out-dir artifacts/bench --lora-id kova_press

# 5. Terminate GPU instance & verify zero orphaned EBS volumes
AWS_PROFILE=your-profile bash infra/aws/teardown_g6e.sh --yes
```

---

## License

Code is licensed under **Apache-2.0**. Dataset curation metadata references CC0-1.0 public-domain works from the Art Institute of Chicago Open Access API. Self-hosted `FLUX.1-dev` usage is subject to Black Forest Labs' non-commercial `FLUX.1-dev` license.
