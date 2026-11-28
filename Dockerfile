# Multi-target Trackflow container (CPU, NVIDIA CUDA, NVIDIA TensorRT FP16) with bundled Rust core.
# Build:
#   docker build --target cpu -t trackflow:cpu .
#   docker build --target cuda -t trackflow:cuda .
#   docker build --target tensorrt -t trackflow:tensorrt .
# Run (NVIDIA GPU, persisting Hugging Face weights and TensorRT engine caches):
#   docker run --rm --gpus all \
#     -v "$PWD:/work" \
#     -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
#     -v "$HOME/.cache/trackflow:/root/.cache/trackflow" \
#     trackflow:tensorrt run /work/street.mp4

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY --from=rust:1-slim /usr/local/cargo /usr/local/cargo
COPY --from=rust:1-slim /usr/local/rustup /usr/local/rustup
ENV PATH="/usr/local/cargo/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY pyproject.toml Cargo.toml Cargo.lock README.md LICENSE ./
COPY src ./src
COPY rust ./rust
COPY scripts/build_variants.py ./scripts/build_variants.py

RUN python scripts/build_variants.py --variants cpu,cuda,tensorrt --out-dir /wheels

FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
      libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

FROM base AS cpu
COPY --from=builder /wheels/trackflow_python-*.whl /tmp/wheels/
RUN uv pip install --no-cache /tmp/wheels/trackflow_python-*.whl && rm -rf /tmp/wheels
WORKDIR /work
ENTRYPOINT ["trackflow"]

FROM base AS cuda
COPY --from=builder /wheels/trackflow_python_cuda-*.whl /tmp/wheels/
RUN uv pip install --no-cache /tmp/wheels/trackflow_python_cuda-*.whl && rm -rf /tmp/wheels
WORKDIR /work
ENTRYPOINT ["trackflow"]

FROM base AS tensorrt
COPY --from=builder /wheels/trackflow_python_tensorrt-*.whl /tmp/wheels/
RUN uv pip install --no-cache /tmp/wheels/trackflow_python_tensorrt-*.whl && rm -rf /tmp/wheels
ENV TRACKFLOW_DEFAULT_DEVICE=tensorrt
WORKDIR /work
ENTRYPOINT ["trackflow"]
