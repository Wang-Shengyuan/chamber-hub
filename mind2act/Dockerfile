# syntax=docker/dockerfile:1
FROM nvcr.io/nvidia/isaac-sim:5.1.0
WORKDIR /opt/mind2act
COPY --from=upstream / /opt/mind2act/
RUN test "$(cat SOURCE_COMMIT)" = ce6c471c55ccf180ebed2e6499d0cafff334b6ef && \
    /isaac-sim/python.sh -m pip install --no-cache-dir '.[isaac]' pillow
ENV MIND2ACT_ASSETS=/opt/mini-assets
COPY --from=assets / /opt/mini-assets/
RUN test -s /opt/mini-assets/SCENES.json && test -d /opt/mini-assets/sdk
ENTRYPOINT ["/isaac-sim/python.sh"]
