# Specification: flux-brand-studio MVP

- **Document ID:** `SPEC-001`
- **Title:** `flux-brand-studio` MVP (Dual-Backend FLUX Serving, CC0 Brand LoRA Training, VLM Eval Harness, and Capacity-Aware GPU FinOps)
- **Status:** Approved (v1.1 - Post Adversarial Review)
- **Owner:** Rajan Bhave (`rajan@doit.com`)
- **Target Repository:** `https://github.com/rajanbhave/flux-brand-studio` (Public)
- **Local Workspace:** `/Users/rajanbhave/Documents/code_ws/flux-brand-studio`
- **Date:** 2026-12-12
- **Delivery Phases:**
  - **Phase 1:** Full MVP codebase, CPU-executable unit/integration test suite (mocked providers, GPU worker, and Bedrock), offline FinOps capacity and break-even model, and AWS EC2 launch/setup/teardown scripts, pushed to GitHub.
  - **Phase 2:** Live execution against direct BFL API (and optional Azure AI Foundry verification), AWS `g6e.xlarge` (`FLUX.1-dev` bf16 + LoRA training), and AWS Bedrock (Claude Sonnet VLM judge), committing real `artifacts/` charts, image grids, and benchmark tables to `README.md`.

---

## 1. Overview & Objectives

`flux-brand-studio` is a production-structured proof-of-concept and public engineering portfolio repository that evaluates three core decisions for enterprise Generative AI image workloads:

1. **Serving Architecture (Hosted vs. Self-Hosted):** Wrap direct Black Forest Labs (`bfl`), optional Azure AI Foundry (`azure_bfl`), and self-hosted `diffusers` `FLUX.1-dev` inference behind one unified FastAPI gateway with request-level telemetry and manifest-controlled LoRA adapters.
2. **Brand Customization (CC0 LoRA Adaptation):** Train a lightweight FLUX LoRA adapter on a visually distinct public-domain printmaking brand identity (**KOVA Press**, 3-color Risograph / woodblock print aesthetic) sourced from curated CC0-1.0 museum artworks (zero hosted-model synthetic training distillation, avoiding provider ToS conflicts), and test style transfer on disjoint held-out prompts.
3. **Rigorous Evaluation & Capacity-Aware FinOps:** Combine a Bedrock VLM rubric + strictly balanced blind pairwise A/B + canonical CLIPScore / exploratory DINOv2 correlations with utilization-adjusted and capacity-constrained GPU break-even economics.

**Licensing & Scope Boundary:**
- `FLUX.1-dev` carries a non-commercial license; self-hosted serving and LoRA experiments in this repository are strictly scoped to non-commercial evaluation and research. Trained `.safetensors` weights are excluded from git commits by `.gitignore`.
- Direct `bfl` (`https://api.bfl.ai`) is the primary hosted baseline. `azure_bfl` is included as an optional provider (supporting `FLUX.2-pro` or `FLUX-1.1-pro` deployments) with live deployment verification required due to Microsoft Foundry's scheduled January 2027 model retirements.

---

## 2. Glossary

| Term | Definition |
|---|---|
| **BFL API (`bfl`)** | First-party Black Forest Labs REST API (`https://api.bfl.ai`) using async task submission (`POST /v1/{model}`), cluster-specific `polling_url` polling, and prepaid credits (`1 credit = $0.01 USD`). |
| **Azure AI Foundry BFL (`azure_bfl`)** | Optional Microsoft Azure-hosted BFL deployment supporting either the BFL provider route (`/providers/blackforestlabs/v1/{model}?api-version=preview`) or the OpenAI-compatible Images route (`/openai/v1/images/generations?api-version=preview`), returning synchronous `b64_json` or `url` payloads. |
| **`FluxPipeline`** | Hugging Face `diffusers` orchestrator bundling 4 neural network components in `bf16` (~33.7 GB weights, ~36-38 GB VRAM with activations): **CLIP-L** (~0.25 GB), **T5-XXL** (~9.5 GB), **12B DiT Transformer** (~23.8 GB), and **VAE** (~0.17 GB). |
| **AWS `g6e.xlarge` / `g6e.2xlarge`** | EC2 GPU instance specs (NVIDIA L40S with 44 GiB GPU memory): `g6e.xlarge` provides 4 vCPUs and 32 GiB host RAM; `g6e.2xlarge` provides 8 vCPUs and 64 GiB host RAM as fallback if host RAM bottlenecks model loading or pre-encoding. |
| **Micro-Batch Window** | A configurable wait (`75 ms` default) after pulling a lead request when `max_batch_size > 1` (defaults to `1` for conservative single-GPU memory, configurable up to `4`) to coalesce contiguous compatible requests sharing `(lora_id, lora_scale, width, height, steps, guidance)`. |
| **LoRA Adapter** | Low-Rank Adaptation weights (`pytorch_lora_weights.safetensors`, rank `r=16`) attached to frozen FLUX DiT attention layers (`to_k`, `to_q`, `to_v`, `to_out.0`), stored under a server-controlled `LORA_DIR` manifest. |
| **Trigger Phrase (`kovapress style`)** | A multi-word synthetic trigger phrase prepended to every training caption and inspected against both CLIP-L and T5-XXL tokenizers. |
| **Brand Visual Invariants** | Visual criteria for **KOVA Press**: 3-ink print aesthetic (deep indigo/cobalt `#1B3B8B`, warm vermilion `#E63E26`, textured warm cream cotton paper `#F5EFE0`, with dark plum appearing only as natural overprint where cobalt and vermilion inks overlap), bold flat ink blocks, dark keyline contours, clean negative space, zero photorealism, and zero glossy 3D gradients. |
| **Balanced Blind Pairwise A/B** | Head-to-head comparison presenting Candidate A and Candidate B as `Image 1` and `Image 2` with an exact 50/50 split of forward vs. reversed order across prompts, plus a reversed-order repeat subset to measure judge position-flip consistency. |
| **CLIPScore** | Canonical `2.5 * max(cosine(image, text), 0)` metric via `open_clip` (`ViT-B-32`, `laion2b_s34b_b79k`). |
| **DINOv2 Similarity** | Exploratory mean cosine similarity between candidate image embedding and the 3 frozen brand reference embeddings via `facebook/dinov2-base`, calibrated against negative-control non-brand images. |
| **Utilization-Adjusted Cost & Feasibility** | Effective cost per image across utilization tiers (`10%`, `25%`, `50%`, `75%`, `80%`, `100%`) accounting for instance availability and checking whether `first_cheaper_volume <= monthly_capacity`. |

---

## 3. System Architecture & Repository Layout

### 3.1 Architecture Diagram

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
   | 24 CC0 Met Open Access    |    | 1) Bedrock Claude Rubric + Balanced A/B   |
   | -> Manifest + SHA-256     |    | 2) Canonical CLIPScore + DINOv2 + Corr    |
   | -> Diffusers FLUX LoRA    |    | 3) Cold / Warm / Concurrency 1,2,4 Bench  |
   |    (packed latents + RF)  |    | 4) Capacity-Aware FinOps Cost + Charts    |
   +---------------------------+    +-------------------------------------------+
```

---

## 4. Functional Requirements (EARS Format)

Requirements follow the Easy Approach to Requirements Syntax (EARS): `[Ubiquitous]`, `[Event-Driven]`, `[State-Driven]`, `[Unwanted Behavior]`, and `[Optional]`.

### 4.1 Unified Generation API (`REQ-API`)

- **`REQ-API-001` [Ubiquitous]:**
  The system shall expose a FastAPI application via `create_app(settings, providers)` bound to `127.0.0.1` by default, providing `POST /v1/generate`, `GET /health`, `GET /v1/providers`, and `POST /v1/adapters/load`.
  - *Acceptance Criteria:* `TestClient(create_app(...))` initializes cleanly on CPU without CUDA and serves all four routes.

- **`REQ-API-002` [Event-Driven]:**
  WHEN a client submits `POST /v1/generate` with a valid `GenerateRequest`, the system shall validate provider capabilities before dispatch, execute generation on the selected provider (`bfl`, `azure_bfl`, or `self_hosted`), and return `GenerateResponse` with `request_id`, `provider`, `model`, `requested_seed`, `effective_seed`, `width`, `height`, `estimated_cost_usd`, and `TelemetryBreakdown`.
  - *Acceptance Criteria:* Response validates against `GenerateResponse`; `telemetry.total_ms > 0`; `image_base64` is included iff `return_base64=true`; HTTP request schema contains no `save_path` field (local file saving is handled client-side by the CLI).

- **`REQ-API-003` [Unwanted Behavior]:**
  IF a `POST /v1/generate` payload contains an unknown `provider`, empty `prompt`, `lora_scale` outside `[0.0, 2.0]`, or non-multiple-of-32 dimensions, THEN the system shall reject the request with HTTP `422 Unprocessable Entity` prior to dispatching any billable or GPU call.
  - *Acceptance Criteria:* Zero provider invocations occur for schema-invalid payloads.

- **`REQ-API-004` [Event-Driven]:**
  WHEN a client calls `POST /v1/adapters/load` with `lora_id` and a relative `filename` within `LORA_DIR`, the system shall validate that the resolved path stays inside `LORA_DIR` and ends in `.safetensors`, register the adapter in the server-controlled manifest, and expose it via `GET /v1/providers`.
  - *Acceptance Criteria:* Path traversal (`../`), absolute paths, symlink escapes, or non-`.safetensors` extensions are rejected with HTTP `400`; missing files return HTTP `404`.

- **`REQ-API-005` [Ubiquitous]:**
  The gateway shall map every `StudioError` subclass through one canonical HTTP error mapping table:
  - `UnsupportedParameterError` / Pydantic validation -> `422`
  - `AdapterSecurityError` -> `400`
  - `ProviderNotConfiguredError` / `AdapterNotFoundError` -> `404`
  - `UpstreamProviderError` / `AmbiguousSubmissionError` -> `502`
  - `WorkerUnavailableError` / `QueueFullError` -> `503`
  - `UpstreamTimeoutError` -> `504`
  - *Acceptance Criteria:* All error responses return JSON `{"detail": ..., "error_code": ...}` matching this exact table.

### 4.2 Hosted Providers & Capability Matrix (`REQ-PROV`)

- **`REQ-PROV-001` [Unwanted Behavior]:**
  IF a requested generation parameter (such as `lora_id` on hosted providers, out-of-range dimensions like `<256` or `>1440` on BFL Pro, or explicit `seed` on Azure `openai_images` mode) is unsupported by the selected provider and model, THEN the gateway shall return HTTP `422` identifying that parameter before submitting a billable request.
  - *Acceptance Criteria:* Capability matrix rejects unsupported parameters with HTTP `422` and zero upstream HTTP calls.

- **`REQ-PROV-002` [Event-Driven]:**
  WHEN `BFLProvider.generate` is invoked, the system shall `POST` to `{base_url}/v1/{model}` with `x-key: <BFL_API_KEY>` and `"output_format": "png"`, validate that the returned `polling_url` host matches the configured BFL domain allowlist (`*.bfl.ai`, `*.bfl.ml`), and poll that exact `polling_url` via `GET` until status reaches `Ready` or the single overall deadline expires.
  - *Acceptance Criteria:* Regional `polling_url` hosts are followed verbatim; polling URLs outside the allowlist fail safely without leaking `x-key`.

- **`REQ-PROV-003` [Unwanted Behavior]:**
  IF `BFLProvider` receives HTTP `429` or `5xx` during the `POST` submission or experiences a read timeout after `POST`, THEN the system shall NOT blindly re-submit a duplicate `POST` (raising `AmbiguousSubmissionError` instead to avoid double billing); IF `BFLProvider` receives HTTP `429` or `5xx` during safe `GET` polling or image download, THEN it shall retry with bounded exponential backoff within the overall deadline.
  - *Acceptance Criteria:* `respx` tests verify zero duplicate `POST` submissions on timeout/5xx, `GET` retry recovery on `429`, immediate abort on `Content Moderated`/`Error`, and `UpstreamTimeoutError` (504) on deadline expiration.

- **`REQ-PROV-004` [Event-Driven]:**
  WHEN `BFLProvider` downloads `result.sample`, the system shall omit `x-key` from the download request, decode the payload with Pillow, normalize JPEG or other image bytes to valid PNG matching `(width, height)`, and compute `estimated_cost_usd` from `cost * credit_usd` when `cost` is present or `configs/pricing.yaml` otherwise.
  - *Acceptance Criteria:* Download request headers contain no `x-key`; JPEG sample payloads are normalized cleanly into valid PNG bytes.

- **`REQ-PROV-005` [Optional]:**
  WHERE `azure_bfl` is configured, `AzureBFLProvider` shall support both `bfl_provider` (`/providers/blackforestlabs/v1/{model_path}?api-version=...`) and `openai_images` (`/openai/v1/images/generations?api-version=...`) routes with configurable `bearer` or `api_key` auth, pass the deployment name in the request body, decode `data[0].b64_json` or download `data[0].url` (without auth headers), normalize to PNG, and enforce the same non-duplicating retry policy.
  - *Acceptance Criteria:* Unit tests verify both routes, both auth headers, `b64_json` and `url` responses, and `429` retry handling.

### 4.3 Self-Hosted FLUX GPU Worker (`REQ-GPU`)

- **`REQ-GPU-001` [Ubiquitous]:**
  The system shall manage the self-hosted `FluxPipeline` (`FLUX.1-dev`, `bf16` on L40S) via a single `FluxGPUWorker` with explicit lifecycle states (`STARTING`, `READY`, `DRAINING`, `FAILED`, `STOPPED`) draining a bounded `asyncio.Queue(maxsize=max_queue_size)`.
  - *Acceptance Criteria:* Concurrent callers never execute overlapping `PipelineBackend.generate_batch` calls; requests arriving in `DRAINING`, `FAILED`, or `STOPPED` fail with `WorkerUnavailableError` (503).

- **`REQ-GPU-002` [Unwanted Behavior]:**
  IF the total pending request count (`queue.qsize() + (1 if overflow_item else 0)`) equals `max_queue_size` when a new request arrives, THEN the worker shall reject the request immediately with `QueueFullError` (HTTP `503`).
  - *Acceptance Criteria:* Queue saturation test accounting for an active overflow item returns HTTP `503` promptly.

- **`REQ-GPU-003` [State-Driven]:**
  WHILE the worker is `READY`, WHEN it dequeues a lead request, the worker shall collect contiguous compatible requests sharing `(lora_id, lora_scale, width, height, steps, guidance)` until the batch contains `max_batch_size` total requests (default `1`, configurable up to `4`), the `micro_batch_window_ms` deadline expires, or the next item is incompatible (storing that incompatible item in `_overflow_item` to lead the next batch).
  - *Acceptance Criteria:* Tests verify `AAAAA` (with `max_batch_size=4` -> batches `[4, 1]`), `ABA` (batches `[1, 1, 1]` preserving strict FIFO order), and `ABBA` (batches `[1, 2, 1]`).

- **`REQ-GPU-004` [Event-Driven]:**
  WHEN a batch transitions `(lora_id, lora_scale)` from the previously active adapter, the worker shall validate that `lora_id` exists in the `LORA_DIR` manifest (rejecting unknown adapters before enqueueing), activate or disable the adapter on `PipelineBackend`, and record `adapter_switch_ms`.
  - *Acceptance Criteria:* Backend spy test verifies exact adapter activation calls on transitions and zero re-activation calls on repeated matching batches; adapter activation failure restores prior adapter state and fails the batch cleanly.

- **`REQ-GPU-005` [Unwanted Behavior]:**
  IF `PipelineBackend.generate_batch` raises an exception (e.g., CUDA OOM) OR a client cancels before execution, THEN the worker shall skip pre-cancelled items before GPU invocation, complete every outstanding future in a failed batch with a typed `WorkerUnavailableError`, and transition to `FAILED` until backend readiness is re-established.
  - *Acceptance Criteria:* Batch error propagation test confirms every awaiting caller receives a typed failure and subsequent requests are rejected in `FAILED` state.

- **`REQ-GPU-006` [Ubiquitous]:**
  The worker shall run `generate_batch` inside `asyncio.to_thread` with independent per-item deterministic `seed` generators, record `cold_start=True` only on the first inference, and emit `queue_ms`, `adapter_switch_ms`, `inference_ms`, `encode_ms`, `total_ms`, and `batch_size`.
  - *Acceptance Criteria:* `/health` remains responsive during simulated long inference; per-item seeds remain distinct inside batched passes.

- **`REQ-GPU-007` [Optional]:**
  WHERE `SELF_HOSTED_URL` targets a remote GPU server (via localhost AWS SSM port-forward tunnel), `RemoteSelfHostedProvider` shall forward `generate`, `health`, and `list_adapters` over async `httpx` while preserving remote telemetry and cost fields.
  - *Acceptance Criteria:* CLI evaluation and benchmark runners work identically against local or tunneled remote FastAPI servers.

### 4.4 CC0 Brand Dataset & FLUX LoRA Training (`REQ-LORA`)

- **`REQ-LORA-001` [Ubiquitous]:**
  The system shall define **KOVA Press** in `configs/brand_style.yaml` (`trigger_phrase: "kovapress style"`, 3-ink palette `#1B3B8B`, `#E63E26`, `#F5EFE0` with natural plum overprint, visual invariants, full prompt suffix for prompted baselines, and judge rubric criteria) and source 24 CC0-1.0 printmaking/woodblock artworks in `configs/dataset_cc0_sources.yaml` (21 `train`, 3 `reference`).
  - *Acceptance Criteria:* All training inputs carry explicit `CC0-1.0` or user-declared license metadata in `manifest.json`; zero hosted FLUX API outputs are used as LoRA training data.

- **`REQ-LORA-002` [Event-Driven]:**
  WHEN `flux-studio dataset cc0` or `flux-studio dataset import` runs, the system shall prepare `1024x1024` PNGs, paired `<id>.txt` captions containing `kovapress style`, SHA-256 provenance `manifest.json` (`train` and `reference` splits), and `contact_sheet.png`.
  - *Acceptance Criteria:* `flux-studio dataset validate` verifies SHA-256 checksums, image dimensions (`>=512px`), trigger phrase presence, reference split count (`>=3`), and zero subject overlap with `configs/prompts_eval.yaml`.

- **`REQ-LORA-003` [Event-Driven]:**
  WHEN `flux-studio train --dry-run` is invoked, the system shall run `validate_dataset`, inspect tokenizer behavior on `kovapress style`, and emit `dry_run_config.json` without importing CUDA.
  - *Acceptance Criteria:* `--dry-run` runs in CPU unit tests and rejects corrupted checksums or overlapping eval subjects.

- **`REQ-LORA-004` [Event-Driven]:**
  WHEN `flux-studio train` executes on CUDA (pinned `diffusers>=0.32.2,<0.36` + `peft`), the system shall:
  1. Pre-encode dataset image latents with VAE normalization `(latents - shift_factor) * scaling_factor` and pre-encode CLIP pooled embeddings, T5 sequence embeddings, and `txt_ids`, then unload VAE and text encoders to free GPU/host memory.
  2. Attach `peft.LoraConfig(r=16, lora_alpha=16, target_modules=["to_k", "to_q", "to_v", "to_out.0"])` to `FLUX.1-dev` (`bf16`) with gradient checkpointing enabled.
  3. Sample flow-matching timesteps/sigmas with resolution-dependent shifting, interpolate `x_t = (1 - sigma) * x_0 + sigma * noise`, pack 2x2 latents (`[B,16,128,128] -> [B,4096,64]`) with `img_ids`, pass `timesteps / 1000` and a batch-sized `guidance` tensor when `config.guidance_embeds` is true, and compute FP32 MSE velocity loss against packed `noise - latents`.
  4. Save Diffusers-compatible `pytorch_lora_weights.safetensors`, `loss_history.jsonl`, and `training_summary.json` (duration, peak GPU allocated/reserved memory, host RAM, final loss, estimated GPU cost).
  - *Acceptance Criteria:* `--smoke-test` executes 1 real forward/backward step on GPU verifying finite gradients, frozen base weights, modified LoRA weights, and reload parity.

### 4.5 Dual-Signal Evaluation Harness (`REQ-EVAL`)

- **`REQ-EVAL-001` [Ubiquitous]:**
  The system shall evaluate 20 disjoint held-out prompts from `configs/prompts_eval.yaml` across 4 categories (`in_domain`, `out_of_domain`, `compositional`, `fine_detail`, 5 each) comparing 3 fair primary candidates (`self_hosted_base_prompted`, `self_hosted_lora`, `hosted_pro_prompted`, plus optional `self_hosted_trigger_ablation`), with pre-registered success criteria.
  - *Acceptance Criteria:* Disjoint split test confirms zero subject overlap with training captions; exact prompts, seeds, model revisions, and adapter SHA-256 hashes are persisted per record.

- **`REQ-EVAL-002` [Event-Driven]:**
  WHEN a cached evaluation result has a different model revision, adapter hash, prompt, seed, or generation configuration, the harness shall invalidate that cached result and regenerate/rescore it.
  - *Acceptance Criteria:* Unit test mutating adapter hash invalidates prior cached outputs cleanly.

- **`REQ-EVAL-003` [Event-Driven]:**
  WHEN calling AWS Bedrock `converse()` in `BedrockVLMJudge`, the system shall resize/compress each image to `<= 3.75 MB` and `<= 8000 px`, label image blocks (`Reference 1..3`, `Candidate` or `Image 1`, `Image 2`), enforce JSON schema validation with up to 2 retries on malformed output, track token usage and estimated Bedrock cost, and keep judge failures separate from numeric 1-5 ratings.
  - *Acceptance Criteria:* Oversized images are normalized under 3.75 MB; failed judge calls return explicit error records rather than coercing to `1`.

- **`REQ-EVAL-004` [Event-Driven]:**
  WHEN running pairwise A/B evaluation, the harness shall use an exact 50/50 balanced presentation schedule across prompts plus a deterministic reversed-order repeat subset to measure judge flip disagreement, and validate and remap all three winner fields (`adherence_winner`, `style_winner`, `overall_winner`) back to true candidate labels or `tie`.
  - *Acceptance Criteria:* Unit tests verify exact 50/50 presentation balance and lossless remapping of all 3 winner fields.

- **`REQ-EVAL-005` [Optional]:**
  WHERE vision embedding metrics are enabled, `ClipDinoScorer` shall compute canonical `CLIPScore = 2.5 * max(cosine, 0)` (`ViT-B-32`, `laion2b_s34b_b79k`) and exploratory `DINOv2` similarity (`facebook/dinov2-base`, calibrated with negative controls), and the harness shall report both Pearson and Spearman correlations (`null` when variance is zero or `n < 3`), `eval_results.json`, `eval_report.md`, and `eval_grid.png`.
  - *Acceptance Criteria:* Report explicitly frames `n=20` as an exploratory experiment and outputs `null` rather than `NaN` for undefined correlations.

### 4.6 Latency Benchmarking & Capacity-Aware FinOps Cost Model (`REQ-BENCH`)

- **`REQ-BENCH-001` [Event-Driven]:**
  WHEN `flux-studio bench` executes, the system shall measure cold start, warm sequential (`n_warm=10` default), and concurrent bursts (`concurrency=[1, 2, 4]`), reporting sample counts, `p50`, `p95`, `mean`, throughput (`images/min`), and error rate, while suppressing `p99` (`null`) whenever `sample_count < 20`.
  - *Acceptance Criteria:* Unit tests verify `p99_ms is None` for `n=10` and numeric for `n >= 20`.

- **`REQ-BENCH-002` [Event-Driven]:**
  WHEN computing FinOps unit economics, the system shall apply:
  - `monthly_fixed = hourly_gpu * monthly_hours + ebs_gb * ebs_gb_month`
  - `monthly_capacity = measured_images_per_sec * 3600 * monthly_hours * utilization * availability`
  - `first_cheaper_volume = floor(monthly_fixed / api_price) + 1`
  across utilization tiers `[10%, 25%, 50%, 75%, 80%, 100%]` for On-Demand (`availability=0.995`) and Spot (`availability=0.95`, dated spot scenario), keeping serving, training, and evaluation costs separate.
  - *Acceptance Criteria:* Exact calculations match hand-verified unit test assertions within `1e-6`.

- **`REQ-BENCH-003` [Unwanted Behavior]:**
  IF a scenario's `first_cheaper_volume` exceeds its modeled `monthly_capacity` at a given utilization tier, THEN the cost report shall mark that break-even scenario as `infeasible` at that utilization tier rather than claiming savings.
  - *Acceptance Criteria:* At `8.4s/img` and `10%` On-Demand `g6e.xlarge` utilization, `first_cheaper_volume` vs BFL Pro (`34,264`) exceeds capacity and is flagged `infeasible`.

- **`REQ-BENCH-004` [Event-Driven]:**
  WHEN `flux-studio cost-model` or `flux-studio bench` finishes, the system shall emit JSON, Markdown tables (including `pricing_as_of` date), and headless `matplotlib` (`Agg`) PNG charts (`plot_cost_vs_volume.png` and `latency_comparison.png`).
  - *Acceptance Criteria:* `flux-studio cost-model` succeeds offline without GPU or API keys.

### 4.7 CLI, Packaging & AWS EC2 Automation (`REQ-OPS`)

- **`REQ-OPS-001` [Ubiquitous]:**
  The system shall provide a unified `flux-studio` Typer CLI (`serve`, `generate`, `dataset`, `train`, `eval`, `bench`, `cost-model`) under Python `3.12` + `uv`, with heavy ML packages (`torch`, `diffusers`, `peft`, `bitsandbytes`, `open_clip`, `transformers`) strictly lazy-imported.
  - *Acceptance Criteria:* `uv sync --python 3.12 --extra dev` installs and runs `pytest` and `ruff` cleanly on macOS CPU.

- **`REQ-OPS-002` [Event-Driven]:**
  WHEN `infra/aws/launch_g6e.sh` runs, the script shall require explicit `--profile` or `AWS_PROFILE` env var (zero hardcoded personal profiles), check G/VT vCPU quota (`service-quotas`), support On-Demand (default) or `--spot`, resolve the Ubuntu Deep Learning Nvidia AMI via SSM, tag resources with a unique `RunId`, save state to `.aws-run-<run_id>.json`, and print the SSM Session Manager port-forward command (`localhost:8000`) and teardown command.
  - *Acceptance Criteria:* Every `.sh` script passes individual `bash -n` syntax checks and mocked AWS CLI tests.

- **`REQ-OPS-003` [Event-Driven]:**
  WHEN `infra/aws/teardown_g6e.sh` runs, the script shall terminate the recorded `RunId` instance (or `Project=flux-brand-studio` tagged instances), wait for termination, and verify EBS volume deletion.
  - *Acceptance Criteria:* Zero orphaned EC2 instances or EBS volumes remain after Phase 2 teardown.

---

## 5. Non-Functional Requirements (EARS Format)

- **`REQ-NFR-001` [Ubiquitous]:** Deterministic seeds and balanced schedules shall be recorded in every generation, evaluation, and benchmark artifact.
- **`REQ-NFR-002` [Unwanted Behavior]:** IF `.env` or `.aws-run-*.json` files exist locally, THEN `.gitignore` shall exclude them and zero personal account IDs, SSO profile names, API keys, or tenant URLs shall appear in tracked repository files.
- **`REQ-NFR-003` [Ubiquitous]:** FastAPI shall emit structured JSON request logs (`request_id`, `provider`, `lora_id`, `status_code`, `total_ms`).
- **`REQ-NFR-004` [Ubiquitous]:** `README.md` shall explicitly distinguish Phase 1 CPU-verified components from unverified Phase 2 live GPU/API results and contain zero fabricated benchmark numbers.
- **`REQ-NFR-005` [Ubiquitous]:** All files in the repository shall contain zero em-dashes (`U+2014`) and zero AI-attribution footers.

---

## 6. Out of Scope (v1 MVP)

- Browser UI playground (Gradio/React).
- Kubernetes, Helm, or Terraform/CDK IaC.
- Multi-GPU parallelism or TensorRT/FP8 custom engines.
- Persistent SQL database or multi-tenant auth/billing gateway.
- Amazon SageMaker JumpStart wrappers.
