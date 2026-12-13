# Credentialed-mode sandbox image (Phase 4): the local image plus what the official
# ELT-Bench harness gives the agent: Terraform with the airbytehq/airbyte provider
# 0.6.5 (E:setup/main.tf), dbt-snowflake, dbt-postgres (local validation), requests
# (check_job_status.py). The sandbox has no route to the Terraform registry, so the
# provider is baked in: a filesystem mirror plus a pre-filled plugin cache, so that
# `terraform init` in /workspace/elt only creates symlinks (the tmpfs stays small).
# Build: `make sandbox-image-official`.
FROM elt-rl-sandbox:0.1

ARG TF_VERSION=1.17.3
ARG TF_SHA256=f776c79bfd8ab9c2ddef36a2a2c27b8b44f9cd0ab56f7e6ce1e39e5884a985db
ENV TF_CLI_CONFIG_FILE=/etc/terraformrc \
    CHECKPOINT_DISABLE=1 \
    TF_IN_AUTOMATION=1

COPY requirements.txt /tmp/requirements-official.txt
RUN pip install --no-cache-dir -r /tmp/requirements-official.txt \
    && rm /tmp/requirements-official.txt \
    && dbt --version

RUN python - <<'PY'
import hashlib, io, os, urllib.request, zipfile
v, sha = os.environ["TF_VERSION"], os.environ["TF_SHA256"]
url = f"https://releases.hashicorp.com/terraform/{v}/terraform_{v}_linux_arm64.zip"
data = urllib.request.urlopen(url, timeout=300).read()
assert hashlib.sha256(data).hexdigest() == sha, "terraform checksum mismatch"
zipfile.ZipFile(io.BytesIO(data)).extract("terraform", "/usr/local/bin")
os.chmod("/usr/local/bin/terraform", 0o755)
PY

COPY terraformrc /etc/terraformrc
COPY versions.tf /opt/terraform/bootstrap/versions.tf
RUN mkdir -p /opt/terraform/mirror /opt/terraform/plugin-cache \
    && cd /opt/terraform/bootstrap \
    && TF_CLI_CONFIG_FILE=/dev/null terraform providers mirror -platform=linux_arm64 /opt/terraform/mirror \
    && terraform init -backend=false -input=false \
    && rm -rf .terraform .terraform.lock.hcl \
    && chmod -R a+rX /opt/terraform \
    && terraform version
WORKDIR /workspace
CMD ["sleep", "infinity"]
