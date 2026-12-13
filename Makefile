SANDBOX_IMAGE ?= elt-rl-sandbox:0.1
OFFICIAL_IMAGE ?= elt-rl-sandbox-official:0.1
OFFICIAL_TASK ?= trains
UV ?= uv

.PHONY: setup lint format test integration tinker-test rl-offline rl-offline-example rl-step sandbox-image sandbox-image-official ground-truth clean-sandboxes official-setup official-down airbyte-test snowflake-test snowflake-keygen snowflake-egress official-rollout official-agent-rollout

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

# Credentialed-mode sandbox: + Terraform, airbytehq/airbyte 0.6.5 (offline), dbt-snowflake.
sandbox-image-official: sandbox-image
	docker build -q -t $(OFFICIAL_IMAGE) elt_rl/sandbox/official

# Phase 4: one official task (default trains) against the local Airbyte (abctl, 1.5.1):
# download only its data + ground truth, start only its sources (+ a local Postgres
# test destination), publish its custom connector. Needs Airbyte running.
official-setup: sandbox-image-official
	docker build -q -t elt-rl-api:0.1 elt_rl/official/api
	$(UV) run python -m elt_rl.official fetch $(OFFICIAL_TASK)
	$(UV) run python -m elt_rl.official up $(OFFICIAL_TASK) --with-postgres-destination
	$(UV) run python -m elt_rl.official airbyte-setup $(OFFICIAL_TASK)

official-down:
	$(UV) run python -m elt_rl.official down --with-postgres-destination

# Official task through the real Airbyte into the local Postgres (gold Terraform + dbt).
airbyte-test: sandbox-image-official
	$(UV) run pytest -q -m airbyte

# RSA key pair (secrets/), setup/snowflake_setup.sql, config/snowflake.yaml. Prints no secret.
snowflake-keygen:
	$(UV) run python -m elt_rl.official snowflake-keygen

# Live Snowflake checks (part B); skipped without config/snowflake.yaml + secrets/.
snowflake-test: sandbox-image-official
	$(UV) run pytest -q -m snowflake

# Find the extra egress hosts (CRL distribution points, result stage) a credentialed
# sandbox needs for your account and store them in config/snowflake.yaml.
snowflake-egress: sandbox-image-official
	$(UV) run python -m elt_rl.official snowflake-egress --write

# Criterion (2) end to end with YOUR Snowflake account (README, "Reproducing
# criterion (2)"): sources + connector, egress discovery, the scripted gold rollout
# through the full env (live + replay grading) with ELT-Bench's own evaluator on the
# final state, then cleanup. If TINKER_API_KEY is in .env, also one model rollout
# (R1, sampling only) on the same task. Output: runs/phase4b/, runs/official-r1-*/
official-rollout: official-setup snowflake-egress
	$(UV) run python scripts/official_rollout.py --task $(OFFICIAL_TASK) --policy gold --official-eval
	@if $(UV) run python -c "import sys; from elt_rl.tinker_setup import load_api_key; sys.exit(0 if load_api_key() else 1)"; then \
		$(MAKE) official-agent-rollout; \
	else echo "TINKER_API_KEY not in .env: model rollout skipped (gold rollout done)"; fi

# One model rollout (R1: sampling only, no training) on the official task. Needs
# TINKER_API_KEY in .env and a positive prepaid balance (free-tier model, $0).
official-agent-rollout: sandbox-image-official
	$(UV) run python -m elt_rl.train r1 --tasks official:$(OFFICIAL_TASK) --group-size 1 \
		--max-turns 30 --command-timeout 600 --run-name official-r1-$(OFFICIAL_TASK)

ground-truth: sandbox-image
	$(UV) run python scripts/build_ground_truth.py

# Remove sandbox containers left behind by a crashed run.
clean-sandboxes:
	-docker ps -aq --filter label=elt-rl.sandbox=1 | xargs docker rm -f
	-docker network ls -q --filter label=elt-rl.network=1 | xargs docker network rm
