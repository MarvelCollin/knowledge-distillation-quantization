FROM nvidia/cuda:12.6.3-base-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_PROGRESS_BAR=off

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-venv python3-dev build-essential && \
    rm -rf /var/lib/apt/lists/* && \
    python3 -m venv /opt/venv

ENV PATH=/opt/venv/bin:$PATH

RUN --mount=type=bind,source=wheels/eval,target=/wheels \
    pip install --no-index --find-links /wheels -r /wheels/requirements.txt && \
    pip freeze > /opt/eval-freeze.txt

RUN --mount=type=bind,source=wheels/quant,target=/wheels \
    python3 -m venv /opt/qvenv && \
    /opt/qvenv/bin/pip install --no-index --find-links /wheels -r /wheels/requirements.txt && \
    /opt/qvenv/bin/pip freeze > /opt/quant-freeze.txt

WORKDIR /workspace
ENTRYPOINT []
