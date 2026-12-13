"""Key pair, setup SQL and config file for the Snowflake service user (Phase 4A7).

``python -m elt_rl.official snowflake-keygen``:

* writes an unencrypted RSA-2048 PKCS#8 private key to
  ``secrets/snowflake_rsa_key.p8`` (mode 600) and its public key to
  ``secrets/snowflake_rsa_key.pub``; an existing key is kept unless ``--force``;
* renders ``setup/snowflake_setup.sql`` from ``setup/snowflake_setup.sql.tmpl``
  with the public key (a public key is not a secret, but the rendered file is
  gitignored so the repo stays key-agnostic);
* copies ``config/snowflake.example.yaml`` to ``config/snowflake.yaml`` if missing.

Nothing secret is printed: the output is paths and the public key fingerprint
(``SHA256:...``, what ``DESC USER`` shows as RSA_PUBLIC_KEY_FP).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

REPO_ROOT = Path(__file__).resolve().parents[2]
SECRETS = REPO_ROOT / "secrets"
PRIVATE_KEY = SECRETS / "snowflake_rsa_key.p8"
PUBLIC_KEY = SECRETS / "snowflake_rsa_key.pub"
SQL_TEMPLATE = REPO_ROOT / "setup" / "snowflake_setup.sql.tmpl"
SQL_OUT = REPO_ROOT / "setup" / "snowflake_setup.sql"
CONFIG_EXAMPLE = REPO_ROOT / "config" / "snowflake.example.yaml"
CONFIG = REPO_ROOT / "config" / "snowflake.yaml"
DEFAULT_CREDIT_QUOTA = 5


def _write_private(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.chmod(path, 0o600)


def ensure_key(force: bool = False) -> bytes:
    """Create the key pair if needed; return the public key PEM."""
    if PRIVATE_KEY.exists() and not force:
        key = serialization.load_pem_private_key(PRIVATE_KEY.read_bytes(), password=None)
    else:
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        _write_private(
            PRIVATE_KEY,
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ),
        )
    pub = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    PUBLIC_KEY.write_bytes(pub)
    os.chmod(PUBLIC_KEY, 0o644)
    return pub


def public_key_body(pub_pem: bytes) -> str:
    """The base64 body without PEM header/footer, as RSA_PUBLIC_KEY wants it."""
    lines = pub_pem.decode().strip().splitlines()
    return "".join(ln for ln in lines if not ln.startswith("-----"))


def public_key_fingerprint(pub_pem: bytes) -> str:
    der = base64.b64decode(public_key_body(pub_pem))
    return "SHA256:" + base64.b64encode(hashlib.sha256(der).digest()).decode()


def render_sql(pub_pem: bytes, credit_quota: int) -> str:
    text = SQL_TEMPLATE.read_text()
    values = {
        "RSA_PUBLIC_KEY": public_key_body(pub_pem),
        "RSA_PUBLIC_KEY_FP": public_key_fingerprint(pub_pem),
        "CREDIT_QUOTA": str(int(credit_quota)),
    }
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", v)
    if "{{" in text:
        raise ValueError("unfilled placeholder in setup SQL template")
    return text


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m elt_rl.official snowflake-keygen")
    p.add_argument("--force", action="store_true", help="replace an existing key pair")
    p.add_argument("--credit-quota", type=int, default=DEFAULT_CREDIT_QUOTA)
    args = p.parse_args(argv)
    existed = PRIVATE_KEY.exists()
    pub = ensure_key(force=args.force)
    SQL_OUT.write_text(render_sql(pub, args.credit_quota))
    config_created = False
    if not CONFIG.exists():
        shutil.copyfile(CONFIG_EXAMPLE, CONFIG)
        config_created = True
    print(
        json.dumps(
            {
                "private_key": str(PRIVATE_KEY.relative_to(REPO_ROOT)),
                "private_key_reused": existed and not args.force,
                "public_key_fingerprint": public_key_fingerprint(pub),
                "setup_sql": str(SQL_OUT.relative_to(REPO_ROOT)),
                "config": str(CONFIG.relative_to(REPO_ROOT)),
                "config_created": config_created,
            },
            indent=2,
        )
    )
    return 0
