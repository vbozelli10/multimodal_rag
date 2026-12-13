FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    MMRAG_HOME=/app

WORKDIR /app

# CPU-only PyTorch keeps the image ~1 GB smaller than the default CUDA wheels.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2 \
 && pip install -r requirements.txt

# Bake the CLIP weights into the image so runs don't depend on the Hugging Face Hub.
ARG CLIP_MODEL=ViT-B-32
ARG CLIP_PRETRAINED=laion2b_s34b_b79k
ENV CLIP_MODEL=${CLIP_MODEL} CLIP_PRETRAINED=${CLIP_PRETRAINED}
RUN python -c "import open_clip; open_clip.create_model_and_transforms('${CLIP_MODEL}', pretrained='${CLIP_PRETRAINED}')"

COPY mmrag ./mmrag

# data/ (images + index) and results/ (contact sheets) are mounted as volumes.
VOLUME ["/app/data", "/app/results"]
ENTRYPOINT ["python", "-m", "mmrag"]
CMD ["repl"]
