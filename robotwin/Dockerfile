# syntax=docker/dockerfile:1
# Supply the tested RoboTwin 2.0 MPlib checkout as a named BuildKit context.
FROM python:3.10.16-slim-bookworm
ENV ROBOTWIN_ROOT=/opt/RoboTwin PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libgl1 libegl1 libglvnd0 libglib2.0-0 libgomp1 libvulkan1 \
    libxrender1 libsm6 libxext6 libx11-6 libglfw3 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121 && \
    pip install --no-cache-dir numpy==1.26.4 scipy==1.10.1 cython==3.0.11 && \
    pip install --no-cache-dir numpy==1.26.4 scipy==1.10.1 sapien==3.0.0b1 \
    mplib==0.2.1 toppra==0.6.10 open3d==0.18.0 gymnasium==0.29.1 \
    opencv-python==4.10.0.84 transforms3d==0.4.2 trimesh==4.4.3 \
    PyYAML==6.0.3 imageio==2.34.2 h5py==3.16.0 pillow==11.3.0
COPY --from=robotwin_src envs /opt/RoboTwin/envs
COPY --from=robotwin_src task_config /opt/RoboTwin/task_config
COPY --from=robotwin_src assets /opt/RoboTwin/assets
WORKDIR /opt/RoboTwin
RUN python -c "from envs.lift_pot import lift_pot; from envs.robot.robot import Robot; assert Robot.set_planner.__name__ == '_pilot_set_planner', 'Supply the MPlib checkout described in README.md'"
