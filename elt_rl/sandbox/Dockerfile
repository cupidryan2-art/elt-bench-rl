# Sandbox image for ELT rollouts: python + dbt-duckdb + duckdb CLI.
# Runs with --network none, a read-only root filesystem and a tmpfs /workspace
# (see elt_rl/sandbox/local_docker.py). Build: `make sandbox-image`.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DBT_SEND_ANONYMOUS_USAGE_STATS=false \
    DO_NOT_TRACK=1 \
    HOME=/workspace

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && duckdb --version && dbt --version

RUN mkdir -p /workspace /warehouse && chmod 0777 /workspace /warehouse
WORKDIR /workspace
CMD ["sleep", "infinity"]
