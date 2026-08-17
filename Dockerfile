# syntax=docker/dockerfile:1.7
ARG BUILD_PLATFORM=linux/amd64
FROM --platform=${BUILD_PLATFORM} pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ARG UV_VERSION=0.11.19
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    EMBEDDING_GEOMETRY_IMAGE=local/embedding-geometry:dev

WORKDIR /workspace
RUN pip install --no-cache-dir "uv==${UV_VERSION}"
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --prune torch --prune torchvision --no-hashes -o requirements.txt \
    && uv pip install --system -r requirements.txt
COPY training ./training
COPY evaluation ./evaluation
COPY schemas ./schemas
CMD ["python", "-m", "training.train", "--config", "training/config/simclr_cifar10.yaml"]
