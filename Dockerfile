FROM python:3.13-slim

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    TOKENIZERS_PARALLELISM=false

# PyTorch for the CPU only, from PyTorch's own index: the default Linux build also
# installs the NVIDIA libraries, several gigabytes that a CPU run does not use.
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install .

# Tells the scripts they run in this image, so their messages give the Docker commands.
ENV SENTIMENT_IN_DOCKER=1

# The default is training; docker-compose.yml also runs the demo from this image.
CMD ["python", "scripts/train.py"]
