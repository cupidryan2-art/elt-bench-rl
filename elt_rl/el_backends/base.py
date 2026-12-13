"""Extract-load backend interface.

An EL backend moves source tables into the rollout's raw schema. The agent
configures it declaratively (a file in its workdir) and triggers it through the
``run_sync`` tool; the backend itself always runs outside the sandbox.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from elt_rl.destinations.base import DestinationAdapter, Fingerprint, Namespace
from elt_rl.el_cache import ELResultCache
from elt_rl.tasks.loader import TaskBundle


class ELConfigError(ValueError):
    """The agent's EL config is invalid; the message is shown to the agent."""


@dataclass
class StreamResult:
    source: str
    destination_table: str
    sync_mode: str
    rows_loaded: int
    rows_in_table: int


@dataclass
class SyncReport:
    streams: list[StreamResult] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"{s.source} -> {s.destination_table} ({s.sync_mode}): loaded {s.rows_loaded} rows, "
            f"table now has {s.rows_in_table} rows"
            for s in self.streams
        ]
        return "sync finished\n" + "\n".join(lines)


class ExtractLoadBackend(ABC):
    name: str = "abstract"
    # Where the agent must write its EL config, relative to the sandbox workdir.
    config_path: str = "elt/el_config.yaml"
    # The file ``run_sync`` reads and passes to :meth:`sync` (Airbyte: the Terraform
    # state the agent's ``terraform apply`` wrote). Default: the EL config itself.
    sync_input_path: str | None = None

    @property
    def sync_input(self) -> str:
        return self.sync_input_path or self.config_path

    # Replay (Phase 4B). A shell command run in the replay sandbox (cwd /workspace)
    # that turns the submitted EL configuration into the sync input (Airbyte:
    # ``terraform init`` + ``apply``, which creates the replay's own Airbyte
    # resources); None: the submitted config is the sync input itself.
    replay_apply_command: str | None = None
    # Replays need the task's agent-visible files (config.yaml rendered for the
    # replay namespace), e.g. Terraform that reads config.yaml.
    replay_needs_task_files: bool = False

    def is_config_artifact(self, name: str) -> bool:
        """Whether a file under the workdir is part of the submitted EL configuration
        (kept for the replay together with the dbt project)."""
        return name == self.config_path

    def has_el_config(self, artifacts: dict[str, bytes]) -> bool:
        return any(self.is_config_artifact(n) for n in artifacts)

    def replay_files(
        self, artifacts: dict[str, bytes], old: Namespace, new: Namespace
    ) -> dict[str, bytes]:
        """The submitted artifacts as the replay sandbox gets them (default: as is)."""
        return dict(artifacts)

    def cleanup_namespace(self, namespace: Namespace, tfstate_text: str | None = None) -> int:
        """Remove EL-side resources of a rollout (e.g. Airbyte connections). Idempotent;
        returns how many were removed. Local loader: nothing to do."""
        return 0

    def __init__(self, adapter: DestinationAdapter):
        self.adapter = adapter

    @abstractmethod
    def sync(self, task: TaskBundle, namespace: Namespace, config_text: str) -> SyncReport:
        """Validate ``config_text`` and load the configured streams into the raw schema.

        Raises ELConfigError for agent mistakes (shown to the agent as tool output).
        """

    def replay_sync(
        self,
        task: TaskBundle,
        namespace: Namespace,
        config_text: str,
        cache: ELResultCache | None = None,
    ) -> bool:
        """The grader's sync into a replay's fresh namespace. Returns True when the
        raw zone came from ``cache`` instead of a load. Default: no cache, because
        a backend must be able to key on everything its load depends on."""
        self.sync(task, namespace, config_text)
        return False

    def expected_fingerprints(self, task: TaskBundle) -> dict[str, Fingerprint] | None:
        """Expected raw-table fingerprints after one correct sync, keyed by source
        table; None if this backend cannot compute them (the grader then checks row
        counts only)."""
        return None
