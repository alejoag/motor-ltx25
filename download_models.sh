#!/usr/bin/env bash
set -euo pipefail

# Si hay un Network Volume montado en /runpod-volume, guardamos los modelos allí
# para que se descarguen UNA SOLA VEZ y las siguientes tomas arranquen en segundos.
if [ -d "/runpod-volume" ]; then
  MODEL_ROOT="/runpod-volume/ltx25_models"
  mkdir -p \
    "$MODEL_ROOT/diffusion_models" \
    "$MODEL_ROOT/text_encoders" \
    "$MODEL_ROOT/vae" \
    "$MODEL_ROOT/loras" \
    "$MODEL_ROOT/latent_upscale_models"

  ln -sfn "$MODEL_ROOT/diffusion_models" /comfyui/models/diffusion_models
  ln -sfn "$MODEL_ROOT/text_encoders" /comfyui/models/text_encoders
  ln -sfn "$MODEL_ROOT/vae" /comfyui/models/vae
  ln -sfn "$MODEL_ROOT/loras" /comfyui/models/loras
  ln -sfn "$MODEL_ROOT/latent_upscale_models" /comfyui/models/latent_upscale_models
else
  MODEL_ROOT="/comfyui/models"
fi

HF_AUTH_HEADER=()
if [ -n "${HF_TOKEN:-}" ]; then
  HF_AUTH_HEADER=(-H "Authorization: Bearer ${HF_TOKEN}")
else
  echo "[Director Studio] ADVERTENCIA: HF_TOKEN no configurado. Lightricks/LTX-2.5 requiere un token gratuito de HuggingFace."
fi

download_if_missing() {
  local target_path="$1"
  local url="$2"
  if [ ! -s "$target_path" ]; then
    echo "[Director Studio] Descargando $(basename "$target_path")..."
    curl -L --fail --retry 3 "${HF_AUTH_HEADER[@]}" -o "${target_path}.part" "$url"
    mv "${target_path}.part" "$target_path"
  else
    echo "[Director Studio] Modelo en caché listo: $(basename "$target_path")"
  fi
}

# Pesos oficiales LTX-2.5 (int8-convrot optimizado para 48GB+ VRAM como L40S/A40/A100)
download_if_missing \
  "$MODEL_ROOT/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors" \
  "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"

download_if_missing \
  "$MODEL_ROOT/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors" \
  "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"

download_if_missing \
  "$MODEL_ROOT/vae/ltx-2.5-video-vae-bf16.safetensors" \
  "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-video-vae-bf16.safetensors"

download_if_missing \
  "$MODEL_ROOT/vae/ltx-2.5-audio-vae-bf16.safetensors" \
  "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-audio-vae-bf16.safetensors"

download_if_missing \
  "$MODEL_ROOT/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors" \
  "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"

# IC-LoRA Union Control oficial para seguir el blocking de Blender (público en HuggingFace)
download_if_missing \
  "$MODEL_ROOT/loras/ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors" \
  "https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control/resolve/main/ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"

echo "[Director Studio] Todos los modelos LTX-2.5 están listos."
