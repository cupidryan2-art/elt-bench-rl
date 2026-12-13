"""CLI: credential-free end-to-end check of `trains` through Airbyte + local Postgres.

See elt_rl/official/validate.py. Needs the local Airbyte (abctl), the fetched data
and the source services (`make official-setup`).
"""

from elt_rl.official.validate import cli

if __name__ == "__main__":
    cli()
