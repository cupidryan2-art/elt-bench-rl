SANDBOX_IMAGE ?= elt-rl-sandbox:0.1
UV ?= uv

.PHONY: setup lint format test integration tinker-test rl-offline rl-offline-example rl-step sandbox-image ground-truth clean-sandboxes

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

# One RL step of the real cookbook loop + env + Docker sandboxes + grader against a
# fake Tinker service (scripted policies). No key, no network. Output: runs/offline_rl_test/
rl-offline: sandbox-image
	env -u TINKER_API_KEY $(UV) run pytest -q -m offline_rl

# Refresh the committed example run (docs/examples/offline_rl_step/) from rl-offline's output.
rl-offline-example: rl-offline
	$(UV) run python scripts/export_offline_example.py runs/offline_rl_test docs/examples/offline_rl_step

# Criterion (3), live: preflight -> R1 -> R2 (one optim step) on the free Inkling 2 Mini
# tier. Needs TINKER_API_KEY in .env and a positive prepaid Tinker balance. Output: runs/step-*/
rl-step: sandbox-image
	$(UV) run python -m elt_rl.train step

sandbox-image:
	docker build -q -t $(SANDBOX_IMAGE) elt_rl/sandbox

ground-truth: sandbox-image
	$(UV) run python scripts/build_ground_truth.py

# Remove sandbox containers left behind by a crashed run.
clean-sandboxes:
	-docker ps -aq --filter label=elt-rl.sandbox=1 | xargs docker rm -f
