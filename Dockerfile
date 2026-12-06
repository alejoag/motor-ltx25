# ==============================================================================
# Director Studio — Worker Serverless para RunPod (ComfyUI + LTX-2.5 Oficial)
# Soporta: IC-LoRA Union Control (Blender), Multi-Referencia (@etiquetas),
# Audio sincronizado, Upscaler Latente 1080p y salida 4K.
# ==============================================================================
FROM runpod/worker-comfyui:5.10.0-base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV COMFYUI_PATH=/comfyui

# Herramientas de sistema y FFmpeg para muxing H.264 MP4
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Actualizar ComfyUI core para asegurar soporte nativo completo de LTX-2.5 + Gemma-4
WORKDIR /comfyui
RUN git fetch --all && git pull --ff-only || true
RUN pip install --no-cache-dir -r requirements.txt || true

# Instalar nodos personalizados oficiales requeridos por el pipeline LTX-2.5
WORKDIR /comfyui/custom_nodes

RUN git clone --depth 1 https://github.com/Lightricks/ComfyUI-LTXVideo.git && \
    if [ -f ComfyUI-LTXVideo/requirements.txt ]; then pip install --no-cache-dir -r ComfyUI-LTXVideo/requirements.txt; fi

RUN git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git && \
    if [ -f ComfyUI-VideoHelperSuite/requirements.txt ]; then pip install --no-cache-dir -r ComfyUI-VideoHelperSuite/requirements.txt; fi

RUN git clone --depth 1 https://github.com/Fannovel16/comfyui_controlnet_aux.git && \
    if [ -f comfyui_controlnet_aux/requirements.txt ]; then pip install --no-cache-dir -r comfyui_controlnet_aux/requirements.txt; fi

# Dependencias del handler Serverless
COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt

# Directorios estándar de modelos LTX-2.5
WORKDIR /comfyui
RUN mkdir -p \
    models/diffusion_models \
    models/text_encoders \
    models/vae \
    models/loras \
    models/latent_upscale_models \
    input \
    output

COPY workflow_ltx25.json /comfyui/workflow_ltx25.json
COPY download_models.sh /download_models.sh
COPY handler.py /handler.py

RUN chmod +x /download_models.sh

CMD ["python", "-u", "/handler.py"]
