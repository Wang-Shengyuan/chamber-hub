# syntax=docker/dockerfile:1
# Supply just the unpacked official asset directory as the "assets" build context.
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl build-essential libgl1 libglib2.0-0 libvulkan1 libx11-6 libxt6 \
    libxrandr2 libxi6 libxkbcommon0 libxinerama1 libxcursor1 libsm6 libasound2
ARG REV=9c16f6705de67b7158529cf4c1173cfdc70cc189
ENV RUABENCH_ROOT=/opt/RUABench RUABENCH_USD_ASSETS=/opt/assets \
    OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y NVIDIA_DRIVER_CAPABILITIES=all
WORKDIR /opt/RUABench
RUN git init && git remote add origin https://github.com/RLinf/RUABench.git && \
    git fetch --depth 1 origin "$REV" && git checkout --detach FETCH_HEAD && \
    bash scripts/install.sh isaac
# vlm-tools needs cuRobo for move_eef. Opt out only for joint control.
ARG WITH_PLANNER=1
RUN if [ "$WITH_PLANNER" = 1 ]; then bash scripts/install.sh planner && \
    .venv-planner/bin/python -c 'import curobo'; fi
ENV PATH=/opt/RUABench/.venv-isaac/bin:${PATH}
COPY --from=assets / /opt/assets/
RUN test -s /opt/assets/ASSET_VERSION.json && python -m ruabench list
