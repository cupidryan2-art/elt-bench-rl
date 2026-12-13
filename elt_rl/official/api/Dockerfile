# Image for the official ELT-Bench REST API source (E:elt-docker/docker-compose.yml
# `python-rest-api`): same base image, dependencies pinned and installed at build time
# instead of `pip install` on every start. app.py and the task's data are mounted
# read-only at run time (see elt_rl/official/services.py).
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt
WORKDIR /app
EXPOSE 5005
CMD ["python", "app.py"]
