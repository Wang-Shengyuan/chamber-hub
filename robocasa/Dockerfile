FROM python:3.12.13-slim-bookworm
ENV MUJOCO_GL=egl NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    PYTHONDONTWRITEBYTECODE=1 ROBOCASA_ASSET_ROOT=/opt/assets
RUN apt-get update && apt-get install -y --no-install-recommends \
    git libegl1 libgl1 libglib2.0-0 libglfw3 libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/robocasa
# v1.0's download script points at retired Lightwheel archives. Use the
# official Box downloader from upstream without changing any simulator code.
RUN git init && git remote add origin https://github.com/robocasa/robocasa.git && \
    git fetch --depth=1 origin 8f3c96ec8d1bfcd8126cad2bca887da98d30e997 && git checkout --detach FETCH_HEAD && \
    git fetch --depth=1 origin 8471065f52d088a0070d310c0d6ed599d099089e && \
    git checkout FETCH_HEAD -- robocasa/scripts/download_kitchen_assets.py robocasa/models/assets/box_links/box_links_assets.json && \
    mv robocasa/models/assets "$ROBOCASA_ASSET_ROOT" && ln -s "$ROBOCASA_ASSET_ROOT" robocasa/models/assets
# The PyPI robosuite 1.5.2 release predates load_model_on_init.
RUN git init /opt/robosuite && cd /opt/robosuite && \
    git fetch --depth=1 https://github.com/ARISE-Initiative/robosuite.git 5ce6643f3092639d08f7b0f90ed1c6a84f50552c && \
    git checkout --detach FETCH_HEAD
ENV PYTHONPATH=/opt/robosuite:/opt/robocasa
RUN pip install --no-cache-dir numpy==2.2.5 numba==0.61.2 scipy==1.15.3 mujoco==3.3.1 \
    pygame pillow opencv-python-headless pyyaml tqdm termcolor imageio h5py lxml hidapi \
    gymnasium pynput qpsolvers quadprog cloudpickle
RUN printf 'y\n' | python -m robocasa.scripts.download_kitchen_assets && \
    for d in textures generative_textures fixtures objects/objaverse objects/lightwheel objects/aigen_objs; do \
    test -n "$(find "$ROBOCASA_ASSET_ROOT/$d" -type f ! -name README.md -print -quit)" || exit 1; done
