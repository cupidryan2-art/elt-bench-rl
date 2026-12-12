SANDBOX_IMAGE ?= elt-rl-sandbox:0.1
UV ?= uv

.PHONY: setup lint format test integration tinker-test sandbox-image ground-truth clean-sandboxes

setup:
	$(UV) sync

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

test:
	$(UV) run pytest -q

integration: sandbox-image
	$(UV) run pytest -q -m integration

# Live Tinker checks (free tier); needs TINKER_API_KEY in .env, skipped without it.
tinker-test:
	$(UV) run pytest -q -m tinker

sandbox-image:
	docker build -q -t $(SANDBOX_IMAGE) elt_rl/sandbox

ground-truth: sandbox-image
	$(UV) run python scripts/build_ground_truth.py

# Remove sandbox containers left behind by a crashed run.
clean-sandboxes:
	-docker ps -aq --filter label=elt-rl.sandbox=1 | xargs docker rm -f
