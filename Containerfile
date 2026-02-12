# Use the same base image version as the clams-python python library version
FROM ghcr.io/clamsproject/clams-python-ffmpeg-torch2:1.3.3

################################################################################
# DO NOT EDIT THIS SECTION
ARG CLAMS_APP_VERSION
ENV CLAMS_APP_VERSION ${CLAMS_APP_VERSION}
################################################################################

################################################################################
# Cache directories consistent across all CLAMS apps
ENV XDG_CACHE_HOME='/cache'
ENV HF_HOME="/cache/huggingface"
ENV TORCH_HOME="/cache/torch"

RUN mkdir /cache ; rm -rf /root/.cache ; ln -s /cache /root/.cache
################################################################################

################################################################################
# main app installation
# Install build tools needed for triton (C compiler) and git
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --upgrade pip

COPY ./ /app
WORKDIR /app
RUN pip3 install --no-cache-dir -e ".[inference]" \
    && pip3 install --no-cache-dir -r requirements.txt

# Pre-download default LoRA model during build
RUN python3 -c "from tools.download.models import download_model; download_model('asr-10k')"

# default command to run the CLAMS app in a production server
CMD ["python3", "app.py"]
################################################################################
