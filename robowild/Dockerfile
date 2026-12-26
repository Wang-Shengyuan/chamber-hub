# syntax=docker/dockerfile:1
# Build with --build-context assets=/path/to/resolved/robowild_assets
FROM ghcr.io/astral-sh/uv:0.11.21 AS uv
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
COPY --from=uv /uv /usr/local/bin/uv
ENV DEBIAN_FRONTEND=noninteractive NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility \
    VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:${PATH} \
    ISAACLAB_PATH=/opt/IsaacLab ASSETS_DIR=/opt/robowild_assets
WORKDIR /opt
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-dev build-essential cmake git ca-certificates \
    libvulkan1 libgl1 libegl1 libglib2.0-0 libx11-6 libxext6 libxrender1 \
    libxrandr2 libxi6 libxkbcommon0 libsm6 libxt6 libgomp1 libglfw3
RUN git init robowild && git -C robowild fetch --depth 1 https://github.com/xlang-ai/RoboWild.git 369116eb3d5c2434f3b7bd83507a69b80be58fd7 \
    && git -C robowild checkout FETCH_HEAD \
    && git init IsaacLab && git -C IsaacLab fetch --depth 1 https://github.com/isaac-sim/IsaacLab.git 354168560f6fd25a3983126fab05f632d858c5d1 \
    && git -C IsaacLab checkout FETCH_HEAD \
    && git -C IsaacLab apply /opt/robowild/patches/isaaclab-6.0.1.patch
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python /usr/bin/python3.12 --seed /opt/venv \
    && uv pip install 'isaacsim[all,extscache]==6.0.1.0' --extra-index-url https://pypi.nvidia.com \
        --index-strategy unsafe-best-match --prerelease=allow \
    && uv pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 torchaudio==2.11.0+cu128 \
        --index-url https://download.pytorch.org/whl/cu128 \
    && uv pip install 'setuptools<82' wheel toml \
    && cd IsaacLab/source && uv pip install --extra-index-url https://pypi.nvidia.com \
        --index-strategy unsafe-best-match -e isaaclab -e isaaclab_assets -e isaaclab_contrib \
        -e isaaclab_experimental -e isaaclab_ov -e isaaclab_ovphysx -e isaaclab_ppisp \
        -e isaaclab_rl -e isaaclab_tasks -e isaaclab_tasks_experimental -e 'isaaclab_newton[all]' \
        -e 'isaaclab_physx[newton]' -e 'isaaclab_visualizers[kit]' -e /opt/robowild \
    && uv pip check
COPY --from=assets / /opt/robowild_assets/
RUN test -s /opt/robowild_assets/scenes/scene01/scene_split.yaml
ENV OMNI_KIT_ACCEPT_EULA=YES ISAACSIM_ACCEPT_EULA=Y
WORKDIR /opt/robowild
