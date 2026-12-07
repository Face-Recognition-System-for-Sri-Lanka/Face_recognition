FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
# CPU image. For CUDA use an nvidia/cuda base and replace onnxruntime with onnxruntime-gpu.
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
# Pre-download model weights into the image
ENV FR_MODEL_ROOT=/srv/models
RUN python -c "from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l', root='/srv/models', providers=['CPUExecutionProvider'])"
EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
