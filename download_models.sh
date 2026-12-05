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

# Repositorio configurable por variables de entorno (permite actualizar pesos sin reconstruir imagen)
LTX_REPO="${LTX25_HF_REPO:-Lightricks/LTX-Video}"

download_if_missing \
  "$MODEL_ROOT/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors" \
  "https://huggingface.co/${LTX_REPO}/resolve/main/ltx-2.5-22b-distilled-transformer-bf16.safetensors" || true

download_if_missing \
  "$MODEL_ROOT/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" \
  "https://huggingface.co/${LTX_REPO}/resolve/main/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" || true

download_if_missing \
  "$MODEL_ROOT/vae/ltx-2.5-video-vae-bf16.safetensors" \
  "https://huggingface.co/${LTX_REPO}/resolve/main/ltx-2.5-video-vae-bf16.safetensors" || true

download_if_missing \
  "$MODEL_ROOT/vae/ltx-2.5-audio-vae-bf16.safetensors" \
  "https://huggingface.co/${LTX_REPO}/resolve/main/ltx-2.5-audio-vae-bf16.safetensors" || true

download_if_missing \
  "$MODEL_ROOT/loras/ltx-2.5-ic-lora-depth-pose-control-bf16.safetensors" \
  "https://huggingface.co/${LTX_REPO}/resolve/main/ltx-2.5-ic-lora-depth-pose-control-bf16.safetensors" || true

download_if_missing \
  "$MODEL_ROOT/loras/ltx-2.5-dfr-detail-refiner-bf16.safetensors" \
  "https://huggingface.co/${LTX_REPO}/resolve/main/ltx-2.5-dfr-detail-refiner-bf16.safetensors" || true

download_if_missing \
  "$MODEL_ROOT/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16.safetensors" \
  "https://huggingface.co/${LTX_REPO}/resolve/main/ltx-2.5-latent-spatial-upscaler-x2-bf16.safetensors" || true

echo "[Director Studio] Verificación de modelos LTX-2.5 completada."
