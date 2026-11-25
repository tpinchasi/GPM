# A diffusers text-to-image model behind GPM's predict contract: a container build (D180).
# For NVIDIA cards: CUDA 12.6 runs on drivers 560 and later. Weights are baked in with
# Dockerfile.weights (FROM this image), or a public hub repository is named in --model.
#
# It stays root: on RunPod the pool installs an SSH server with apt-get (D183).
FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime@sha256:1262abc856a428933c0477b4be87079173a0b087b7691c47fcb396b7b5775c56
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY server.py /app/server.py
ENV PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 MODEL=/weights
EXPOSE 8080
ENTRYPOINT ["python", "/app/server.py"]
CMD ["--port", "8080"]
