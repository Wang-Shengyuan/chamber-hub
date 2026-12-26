FROM python:3.12.3-slim-bookworm
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    git libegl1 libgl1 libglib2.0-0 libgomp1 libvulkan1 libx11-6 libxext6 libxrender1 \
    libsm6 libglfw3 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 && \
    pip install --no-cache-dir numpy==2.2.6 gymnasium==1.1.1 sapien==3.0.3 \
    mani_skill==3.0.1 svgpathtools==1.7.1 opencv-python-headless==4.11.0.86 && pip check
