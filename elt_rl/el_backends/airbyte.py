"""Airbyte EL backend (Phase 4 stub)."""

from __future__ import annotations

from typing import Any

from elt_rl.destinations.base import Namespace
from elt_rl.el_backends.base import ExtractLoadBackend, SyncReport
from elt_rl.tasks.loader import TaskBundle

_MSG = "AirbyteBackend is a Phase 4 stub (official ELT-Bench path)"


class AirbyteBackend(ExtractLoadBackend):
    """Airbyte (abctl, local) backend for official ELT-Bench tasks.

    Phase 4 must implement:

    * ``config_path = "elt/main.tf"``: the agent writes Terraform for the
      ``airbytehq/airbyte`` provider 0.6.5 (sources, destination, connections),
      exactly like the official harness.
    * ``sync``: run ``terraform init/apply`` for the agent (or let the agent run
      it through bash with network egress limited to the Airbyte API), then
      trigger and poll the connection jobs (``check_job_status.py`` semantics, but
      with a timeout), and report per-stream record counts.
    * Point the destination at the rollout's namespace (one raw schema per
      rollout) so parallel rollouts never share tables.
    * Teardown: delete the rollout's connections / sources / destinations through
      the Airbyte API at cleanup, even after errors.
    * Version: ELT-Bench expects Airbyte 1.5.1; the local install is 2.6.0
      (docs/phase0_recon.md D2). Decide before Phase 4.
    """

    name = "airbyte"
    config_path = "elt/main.tf"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(_MSG)

    def sync(self, task: TaskBundle, namespace: Namespace, config_text: str) -> SyncReport:
        raise NotImplementedError(_MSG)
