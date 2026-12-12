"""Extract-load backend interface.

An EL backend moves source tables into the rollout's raw schema. The agent
configures it declaratively (a file in its workdir) and triggers it through the
``run_sync`` tool; the backend itself always runs outside the sandbox.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from elt_rl.destinations.base import DestinationAdapter, Fingerprint, Namespace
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

    def __init__(self, adapter: DestinationAdapter):
        self.adapter = adapter

    @abstractmethod
    def sync(self, task: TaskBundle, namespace: Namespace, config_text: str) -> SyncReport:
        """Validate ``config_text`` and load the configured streams into the raw schema.

        Raises ELConfigError for agent mistakes (shown to the agent as tool output).
        """

    def expected_fingerprints(self, task: TaskBundle) -> dict[str, Fingerprint] | None:
        """Expected raw-table fingerprints after one correct sync, keyed by source
        table; None if this backend cannot compute them (the grader then checks row
        counts only)."""
        return None
