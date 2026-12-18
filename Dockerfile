FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libhdf5-dev git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1 \
    && pip install -r requirements-docker.txt

COPY setup.py README.md ./
COPY arcefn/ ./arcefn/
COPY scripts/ ./scripts/
COPY experiments/robustness_s16_m05/checkpoint_cpu.pt ./experiments/robustness_s16_m05/checkpoint_cpu.pt
RUN pip install --no-deps -e .

CMD ["python", "scripts/docker_smoke.py"]
