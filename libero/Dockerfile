FROM python:3.12.3-slim-bookworm
ENV MUJOCO_GL=egl NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/LIBERO
RUN apt-get update && apt-get install -y --no-install-recommends \
    git libegl1 libgl1 libglib2.0-0 libglfw3 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN git init /opt/LIBERO && cd /opt/LIBERO && \
    git fetch --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git \
    8f1084e3132a39270c3a13ebe37270a43ece2a01 && git checkout --detach FETCH_HEAD
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir numpy==1.26.4 mujoco==3.2.6 robosuite==1.4.0 \
    gym==0.25.2 bddl==1.0.1 termcolor==3.4.0 future==1.0.0 easydict==1.15 matplotlib==3.10.3 \
    opencv-python==4.11.0.86 cloudpickle==3.1.1 PyYAML==6.0.2 && \
    echo /opt/LIBERO > "$(python -c 'import site; print(site.getsitepackages()[0])')/libero.pth"
# These imports exercise dependencies missing from the upstream package metadata.
RUN pip check && python -c 'import robosuite, bddl.parsing'
