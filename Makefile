.PHONY: install install-gpu test lint serve dataset-cc0 train-dry eval bench cost-model launch-gpu teardown-gpu check-scripts

install:
	uv sync --python 3.12 --extra dev

install-gpu:
	uv sync --python 3.12 --extra dev --extra gpu --extra train --extra eval-vision

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

serve:
	uv run flux-studio serve --host 127.0.0.1 --port 8000

dataset-cc0:
	uv run flux-studio dataset cc0 --sources configs/dataset_cc0_sources.yaml --out data/kova_press

train-dry:
	uv run flux-studio train --dataset-dir data/kova_press --output-dir models/loras/kova_press --dry-run

eval:
	uv run flux-studio eval --prompts configs/prompts_eval.yaml --refs-dir data/kova_press/refs --out-dir artifacts/eval

bench:
	uv run flux-studio bench --out-dir artifacts/bench

cost-model:
	uv run flux-studio cost-model --sec-per-image 8.4 --out-dir artifacts/cost_model

launch-gpu:
	bash infra/aws/launch_g6e.sh

teardown-gpu:
	bash infra/aws/teardown_g6e.sh

check-scripts:
	@for f in infra/aws/*.sh; do bash -n "$$f" || exit 1; done
	@echo "All shell scripts passed syntax check."
