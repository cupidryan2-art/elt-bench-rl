"""Live Tinker checks (``make tinker-test``): free tier only, skipped without a key.

These call the service, so they are excluded from ``make test`` / ``make
integration`` (``-m 'not integration and not tinker'``).
"""

from __future__ import annotations

import pytest

from elt_rl import tinker_setup
from elt_rl.train import DEFAULT_MODEL, main

pytestmark = pytest.mark.tinker


def test_preflight_free_model_is_served():
    tinker_setup.install_billing_stop()
    r = tinker_setup.preflight(DEFAULT_MODEL, "tml_v0")
    assert r.model_served and r.renderer == r.recommended_renderer == "tml_v0"


def test_r0_connectivity(tmp_path, monkeypatch):
    import elt_rl.train as train_mod

    monkeypatch.setattr(train_mod, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(train_mod, "REPO_ROOT", tmp_path)
    assert main(["r0", "--run-name", "r0-test"]) == 0
    assert (tmp_path / "r0-test" / "report.json").is_file()
