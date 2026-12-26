# syntax=docker/dockerfile:1
# Build the upstream simulator image at 2424484 first (see README).
# Chamber mounts the dataset and its worker code at runtime.
ARG ROBODOJO_IMAGE=robodojo:2424484
FROM ${ROBODOJO_IMAGE}
ENV ROBODOJO_ROOT=/workspace/RoboDojo \
    OMNI_KIT_ACCEPT_EULA=YES \
    PATH=/root/miniconda3/envs/RoboDojo/bin:${PATH}
WORKDIR /workspace/RoboDojo
# Use the resolved Assets directory as a named context, excluding demo data.
COPY --from=assets /Background/ Assets/Background/
COPY --from=assets /Eval_Layout/ Assets/Eval_Layout/
COPY --from=assets /Material/ Assets/Material/
COPY --from=assets /Object/ Assets/Object/
COPY --from=assets /Robots/ Assets/Robots/
COPY --from=assets /Room/ Assets/Room/
COPY --from=assets /Sensor/ Assets/Sensor/
COPY --from=assets /Traj/ Assets/Traj/
RUN test -s Assets/Robots/x5/ARX.usd && test -d Assets/Eval_Layout/RoboDojo/arx_x5/0
