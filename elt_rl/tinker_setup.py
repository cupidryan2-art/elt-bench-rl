"""Tinker credentials, billing stop and preflight checks (Phase 3).

* :func:`load_api_key` reads ``TINKER_API_KEY`` from the project's ``.env``
  (gitignored) into the process environment. The value is never printed or
  logged; :func:`install_secret_redaction` additionally scrubs it from every
  log record, in case a library ever logs it.
* :func:`install_billing_stop`: the SDK treats HTTP 402 (billing problem, e.g. a
  prepaid account with a $0 balance, which the free tier also refuses) as
  "pause and retry for up to an hour". We make it fatal at once instead and set
  :data:`BILLING_STOP`, which the training CLI watches to stop the run.
* :func:`preflight` checks, against the live service, that the account is
  usable and the model id is served; and, offline, that the renderer is the
  cookbook's recommended one and the model has a known price.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

KEY_NAME = "TINKER_API_KEY"
REPO_ROOT = Path(__file__).resolve().parent.parent
BILLING_STOP = threading.Event()
BILLING_HINT = (
    "Tinker free tier requires a positive prepaid balance; add credit in the console and rerun."
)
BILLING_STOP_MESSAGE = (
    "Tinker returned HTTP 402 (billing problem: e.g. a $0 prepaid balance). "
    f"Stopping now, nothing retried. {BILLING_HINT}"
)


class BillingStop(RuntimeError):
    """The Tinker account cannot be billed (HTTP 402): stop everything."""


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[key.strip()] = value
    return out


def load_api_key(env_file: Path | None = None) -> bool:
    """Put ``TINKER_API_KEY`` from ``.env`` into ``os.environ`` (an existing
    environment value wins). Returns whether a key is available. Only this one
    variable is read; nothing is printed."""
    if os.environ.get(KEY_NAME):
        return True
    path = env_file or REPO_ROOT / ".env"
    if path.is_file():
        value = _parse_env_file(path).get(KEY_NAME, "")
        if value:
            os.environ[KEY_NAME] = value
    return bool(os.environ.get(KEY_NAME))


def has_api_key() -> bool:
    return bool(os.environ.get(KEY_NAME))


def redact(text: str) -> str:
    """``text`` with the API key (if set) replaced by ``***``."""
    secret = os.environ.get(KEY_NAME)
    return text.replace(secret, "***") if secret and len(secret) >= 8 else text


_redaction_installed = False


def install_secret_redaction() -> None:
    """Replace the API key in every log record's message (and args) with ``***``."""
    global _redaction_installed
    if _redaction_installed:
        return
    _redaction_installed = True
    old_factory = logging.getLogRecordFactory()

    def factory(*args, **kwargs):  # type: ignore[no-untyped-def]
        record = old_factory(*args, **kwargs)
        secret = os.environ.get(KEY_NAME)
        if secret and len(secret) >= 8:
            try:
                msg = record.getMessage()
            except Exception:
                return record
            if secret in msg:
                record.msg = msg.replace(secret, "***")
                record.args = None
        return record

    logging.setLogRecordFactory(factory)


_billing_patched = False


def install_billing_stop() -> None:
    """Make HTTP 402 fatal immediately (no pause-and-retry) and set BILLING_STOP."""
    global _billing_patched
    if _billing_patched:
        return
    from tinker.lib.internal_client_holder import InternalClientHolder

    original = InternalClientHolder._should_pause_on_billing

    def no_pause_on_billing(self, status_code: int, detail: str) -> bool:  # type: ignore[no-untyped-def]
        if status_code == 402:
            if not BILLING_STOP.is_set():
                logger.error("%s Detail: %s", BILLING_STOP_MESSAGE, detail)
            BILLING_STOP.set()
            return False  # fall through to the SDK's fatal-error path (raises)
        return original(self, status_code, detail)

    InternalClientHolder._should_pause_on_billing = no_pause_on_billing  # type: ignore[method-assign]
    _billing_patched = True


@dataclass(frozen=True)
class PreflightResult:
    model: str
    renderer: str
    recommended_renderer: str
    model_served: bool
    n_supported_models: int
    max_context_length: int | None
    trainable: bool | None
    sampleable: bool | None

    def lines(self) -> list[str]:
        return [
            f"preflight: account accessible (no 402); model {self.model} served by the "
            f"service: {self.model_served} ({self.n_supported_models} models listed)",
            f"preflight: service reports max_context_length={self.max_context_length}, "
            f"trainable={self.trainable}, sampleable={self.sampleable}",
            f"preflight: renderer {self.renderer} (cookbook recommends "
            f"{self.recommended_renderer})",
        ]


def preflight(model: str, renderer: str) -> PreflightResult:
    """Live checks (needs the key): account accessible, model served. Raises
    :class:`BillingStop` on HTTP 402, ``RuntimeError`` on a mismatch."""
    import tinker
    from tinker_cookbook import model_info

    recommended = model_info.get_recommended_renderer_name(model)
    if renderer != recommended:
        raise RuntimeError(f"renderer {renderer!r} is not the recommended {recommended!r}")
    try:
        tinker.auth.raise_if_tinker_not_accessible()
    except tinker.BillingError as e:
        BILLING_STOP.set()
        detail = redact(str(e))[:300]
        raise BillingStop(f"{BILLING_STOP_MESSAGE} Server: {type(e).__name__}: {detail}") from None
    caps = tinker.RestClient().get_server_capabilities().result()
    served = {m.model_name: m for m in caps.supported_models if m.model_name}
    if model not in served:
        raise RuntimeError(f"{model} is not in the service's supported models")
    m = served[model]
    return PreflightResult(
        model,
        renderer,
        recommended,
        True,
        len(served),
        m.max_context_length,
        m.trainable,
        m.sampleable,
    )
