# syntax=docker/dockerfile:1
#
# Basalt for NVIDIA Jetson AGX Thor (compute capability 11.0, sm_110, JetPack 7 / L4T R39, CUDA 13 driver).
# Upstream's Dockerfile with three differences: the CUDA 13.0 toolchain (Thor's L4T R39 driver is CUDA 13.2),
# CMAKE_CUDA_ARCHITECTURES=110, and only the Qwen4-35B-A3B model by default. See THOR.md.
#
# Build on the Thor itself (aarch64) from the repository root:
#   docker build -f Dockerfile.thor -t basalt-thor:0.12.0 .
# Run:      see THOR.md#deploy (deploy/thor/docker-compose.yml).
#
# The image layout, user and mounts are upstream's: /data holds basalt_config.json (written by uid 1000), /models the
# .basalt packs read-only. The served port is server.port in the config.

ARG CUDA_TAG=13.0.2

# ------------------------------------------------------------------ build stage
FROM nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS builder

# Models built into the image: a semicolon list of architecture ids (cmake/models.cmake). qwen4exp = Qwen4-35B-A3B.
ARG BASALT_MODELS=qwen4exp
# Jetson AGX Thor. The block-scaled FP4/FP8 tensor-core MMA of sm_120/121 does not exist on sm_110a; the Thor patches
# replace it (see THOR.md#what-changed).
ARG BASALT_CUDA_ARCH=110

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates cmake git ninja-build python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt
COPY . /opt/basalt/

RUN chmod -R a+rX,go-w serve tools data docs pyproject.toml uv.lock LICENSE THIRD_PARTY_LICENSES \
    && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="${BASALT_MODELS}" \
             -DCMAKE_CUDA_ARCHITECTURES="${BASALT_CUDA_ARCH}" \
    && UV_PYTHON=/usr/bin/python3 UV_PYTHON_PREFERENCE=only-system UV_PYTHON_DOWNLOADS=never \
       cmake --build build -j"$(nproc)" \
    && (cuobjdump --list-elf bin/basalt | grep -oE 'sm_[0-9]+a?' | sort | uniq -c > /opt/basalt/ELF_ARCHS.txt || true) \
    && rm -rf docs/img docs/community docs/assets

# ----------------------------------------------------------------- final stage
FROM nvidia/cuda:${CUDA_TAG}-runtime-ubuntu24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates libavcodec60 libavformat60 libavutil58 libswscale7 python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt

COPY --from=builder /opt/basalt/.venv            /opt/basalt/.venv
COPY --from=builder /opt/basalt/bin              /opt/basalt/bin
COPY --from=builder /opt/basalt/serve            /opt/basalt/serve
COPY --from=builder /opt/basalt/tools            /opt/basalt/tools
COPY --from=builder /opt/basalt/data             /opt/basalt/data
COPY --from=builder /opt/basalt/docs             /opt/basalt/docs
COPY --from=builder /opt/basalt/pyproject.toml \
                  /opt/basalt/uv.lock \
                  /opt/basalt/ELF_ARCHS.txt \
                  /opt/basalt/
COPY --from=builder /opt/basalt/LICENSE \
                  /opt/basalt/THIRD_PARTY_LICENSES \
                  /opt/basalt/THOR.md \
                  /opt/basalt/

RUN python3 -m compileall -q -j 0 --invalidation-mode unchecked-hash \
        /opt/basalt/serve /opt/basalt/tools /opt/basalt/.venv/lib

RUN if getent passwd ubuntu >/dev/null; then userdel ubuntu && rm -rf /home/ubuntu; fi \
    && if getent group ubuntu >/dev/null; then groupdel ubuntu; fi \
    && groupadd --gid 1000 basalt \
    && useradd --uid 1000 --gid basalt --home-dir /data --no-create-home --shell /usr/sbin/nologin basalt \
    && mkdir -p /data /models \
    && chown basalt:basalt /data

ENV HOME=/data \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/basalt/bin:$PATH

USER 1000:1000

RUN .venv/bin/python -c "import serve.doctor"

EXPOSE 8080

ENTRYPOINT ["basalt", "serve", "--config", "/data/basalt_config.json", "--host", "0.0.0.0"]
