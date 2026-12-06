import base64
import json
import math
import os
import subprocess
import time
import uuid
from pathlib import Path

import requests
import runpod
import websocket

COMFY_HOST = "127.0.0.1:8188"
COMFY_INPUT_DIR = Path("/comfyui/input")
COMFY_OUTPUT_DIR = Path("/comfyui/output")
COMFY_MODELS_DIR = Path("/comfyui/models")

# 512 KB binarios (~683 KB en base64) por fragmento: muy por debajo del tope de 1 MB por chunk
# del endpoint /stream/ de RunPod, permitiendo transferir videos de 50 MB, 200 MB o 1 GB sin límite total.
STREAM_CHUNK_BYTES = 512 * 1024

comfy_process = None

REQUIRED_MODELS = [
    (
        "diffusion_models",
        "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5",
    ),
    (
        "text_encoders",
        "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5",
    ),
    (
        "vae",
        "ltx-2.5-video-vae-conv-bf16.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-video-vae-conv-bf16.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5",
    ),
    (
        "vae",
        "ltx-2.5-audio-vae-bf16.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-audio-vae-bf16.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5",
    ),
    (
        "latent_upscale_models",
        "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5",
    ),
    (
        "loras",
        "ltx-2.3-22b-ic-lora-ingredients-0.9.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients/resolve/main/ltx-2.3-22b-ic-lora-ingredients-0.9.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients",
    ),
    (
        "loras",
        "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control/resolve/main/ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control",
    ),
]


def setup_model_directories() -> Path:
    """Si existe /runpod-volume, enlaza las carpetas de modelos allí para conservar la caché."""
    volume_dir = Path("/runpod-volume")
    if volume_dir.exists() and volume_dir.is_dir():
        model_root = volume_dir / "ltx25_models"
        for sub in ["diffusion_models", "text_encoders", "vae", "loras", "latent_upscale_models"]:
            target = model_root / sub
            target.mkdir(parents=True, exist_ok=True)
            link_path = COMFY_MODELS_DIR / sub
            if link_path.is_symlink():
                link_path.unlink()
            elif link_path.exists():
                if not any(link_path.iterdir()):
                    link_path.rmdir()
                    link_path.symlink_to(target)
                else:
                    return COMFY_MODELS_DIR
            else:
                link_path.symlink_to(target)
        return model_root

    for sub in ["diffusion_models", "text_encoders", "vae", "loras", "latent_upscale_models"]:
        (COMFY_MODELS_DIR / sub).mkdir(parents=True, exist_ok=True)
    return COMFY_MODELS_DIR


def iter_ensure_models_downloaded():
    """Generador que descarga los pesos oficiales de LTX-2.5 + Ingredients IC-LoRA reportando avance."""
    model_root = setup_model_directories()
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}

    total = len(REQUIRED_MODELS)
    newly_downloaded = False

    for idx, (subfolder, filename, url, repo_page) in enumerate(REQUIRED_MODELS, start=1):
        dest_dir = model_root / subfolder
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / filename
        comfy_file = COMFY_MODELS_DIR / subfolder / filename

        if dest_file.exists() and dest_file.stat().st_size > 1_000_000:
            if not comfy_file.exists():
                try:
                    comfy_file.symlink_to(dest_file)
                except Exception:
                    pass
            continue

        yield {
            "type": "progress",
            "percent": min(19, 6 + idx * 2),
            "stage": f"Descargando modelos LTX-2.5 + Ingredients ({idx}/{total})...",
        }

        print(f"[Director Studio] Descargando {filename} ({idx}/{total})...", flush=True)
        part_file = dest_dir / f"{filename}.part"

        with requests.get(url, headers=headers, stream=True, timeout=120, allow_redirects=True) as resp:
            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"Falta aceptar el permiso gratuito en HuggingFace para '{filename}' (HTTP {resp.status_code}). "
                    f"Entra a {repo_page} con tu cuenta de HuggingFace, haz clic en 'Agree and access repository' "
                    "y vuelve a lanzar la toma."
                )
            resp.raise_for_status()

            with open(part_file, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)

        part_file.replace(dest_file)
        newly_downloaded = True
        if not comfy_file.exists():
            try:
                comfy_file.symlink_to(dest_file)
            except Exception:
                pass
        print(f"[Director Studio] Listo: {filename}", flush=True)

    # Si ComfyUI ya estaba abierto y descargamos un LoRA nuevo, refrescar lista de modelos
    if newly_downloaded:
        try:
            requests.get(f"http://{COMFY_HOST}/object_info", timeout=5)
        except Exception:
            pass


def start_comfyui_if_needed():
    global comfy_process
    try:
        r = requests.get(f"http://{COMFY_HOST}/system_stats", timeout=2)
        if r.status_code == 200:
            return
    except Exception:
        pass

    COMFY_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    COMFY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comfy_process = subprocess.Popen(
        [
            "python",
            "/comfyui/main.py",
            "--disable-auto-launch",
            "--disable-metadata",
            "--lowvram",
            "--cache-none",
            "--listen",
            "127.0.0.1",
            "--port",
            "8188",
        ]
    )

    for _ in range(180):
        try:
            r = requests.get(f"http://{COMFY_HOST}/system_stats", timeout=2)
            if r.status_code == 200:
                return
        except Exception:
            time.sleep(1)

    raise RuntimeError("ComfyUI no logró iniciar dentro del tiempo límite en el worker.")


def save_incoming_media(job_input: dict):
    """Guarda video blocking (.mp4), hoja de referencias (@etiquetas) y audios en /comfyui/input."""
    media_items = job_input.get("media") or job_input.get("images") or []
    for item in media_items:
        name = os.path.basename(item.get("name") or "")
        raw_data = item.get("data") or item.get("image") or ""
        if not name or not raw_data:
            continue

        if "," in raw_data and raw_data.startswith("data:"):
            raw_data = raw_data.split(",", 1)[1]

        dest = COMFY_INPUT_DIR / name
        dest.write_bytes(base64.b64decode(raw_data))


def stage_message_for_node(node_id: str) -> str:
    nid = str(node_id or "")
    if nid in {"10", "11", "14", "15"}:
        return "Analizando blocking 3D de Blender..."
    if nid in {"16", "17", "18", "19"}:
        return "Inyectando referencias visuales (@etiquetas)..."
    if nid in {"59", "71", "73"}:
        return "Empaquetando máster MP4 sin compresión..."
    if nid in {"72"}:
        return "Escalando máster 4K..."
    return "Generando video con LTX-2.5..."


def handler(job: dict):
    """
    Handler generador por streaming: envía actualizaciones en vivo y transfiere el archivo MP4
    en fragmentos de 512 KB por /stream/{job_id}, eliminando por completo el tope de 20 MB de RunPod.
    """
    try:
        for dl_msg in iter_ensure_models_downloaded():
            yield dl_msg
        start_comfyui_if_needed()
    except Exception as exc:
        yield {"type": "error", "error": str(exc)}
        return

    job_input = job.get("input") or {}
    workflow = job_input.get("workflow")
    studio_meta = job_input.get("studio_meta") or {}

    if not workflow:
        yield {"type": "error", "error": "No se recibió un grafo workflow válido en la petición."}
        return

    save_incoming_media(job_input)

    client_id = str(uuid.uuid4())
    ws = websocket.WebSocket()
    ws.connect(f"ws://{COMFY_HOST}/ws?clientId={client_id}")

    queue_resp = requests.post(
        f"http://{COMFY_HOST}/prompt",
        json={"prompt": workflow, "client_id": client_id},
        timeout=30,
    )
    if queue_resp.status_code != 200:
        ws.close()
        yield {"type": "error", "error": f"ComfyUI rechazó el grafo: {queue_resp.text}"}
        return

    prompt_id = queue_resp.json().get("prompt_id")
    total_nodes = max(1, len(workflow))
    executed_nodes = 0
    execution_error_msg = None

    try:
        while True:
            try:
                raw_msg = ws.recv()
            except websocket.WebSocketConnectionClosedException:
                execution_error_msg = (
                    "ComfyUI cerró la conexión inesperadamente (pico de memoria en la GPU). "
                    "Asegúrate de usar una GPU de 48 GB o 80 GB."
                )
                break

            if isinstance(raw_msg, bytes):
                continue
            msg = json.loads(raw_msg)
            msg_type = msg.get("type")
            data = msg.get("data") or {}

            if msg_type == "execution_error" and data.get("prompt_id") == prompt_id:
                node_type = data.get("node_type", "desconocido")
                node_id = data.get("node_id", "?")
                exc_msg = data.get("exception_message", "Error interno en ComfyUI")
                execution_error_msg = f"Error en nodo #{node_id} ({node_type}): {exc_msg}"
                break

            if msg_type == "executing":
                current_node = data.get("node")
                if current_node is None and data.get("prompt_id") == prompt_id:
                    break
                if current_node is not None:
                    executed_nodes += 1
                    base_pct = min(90, int(20 + (executed_nodes / total_nodes) * 68))
                    yield {
                        "type": "progress",
                        "percent": base_pct,
                        "stage": stage_message_for_node(current_node),
                    }
            elif msg_type == "progress":
                step_val = data.get("value", 0)
                step_max = max(1, data.get("max", 1))
                node_id = data.get("node", "")
                fine_pct = min(92, int(35 + (step_val / step_max) * 55))
                yield {
                    "type": "progress",
                    "percent": fine_pct,
                    "stage": stage_message_for_node(node_id),
                }
    finally:
        ws.close()

    if execution_error_msg:
        yield {"type": "error", "error": execution_error_msg}
        return

    hist_resp = requests.get(f"http://{COMFY_HOST}/history/{prompt_id}", timeout=30)
    history = hist_resp.json().get(prompt_id, {})

    status_info = history.get("status") or {}
    if status_info.get("status_str") == "error":
        msgs = status_info.get("messages") or []
        yield {"type": "error", "error": f"ComfyUI devolvió un error: {json.dumps(msgs)[-800:]}"}
        return

    outputs = history.get("outputs", {})

    mp4_file_path = None
    for _node_id, node_out in outputs.items():
        candidates = (node_out.get("gifs") or []) + (node_out.get("videos") or []) + (node_out.get("images") or [])
        # Priorizar el archivo con audio mezclado (-audio.mp4) si VHS_VideoCombine generó ambos
        mp4_candidates = []
        for item in candidates:
            fullpath = item.get("fullpath")
            if fullpath and fullpath.endswith(".mp4") and Path(fullpath).exists():
                mp4_candidates.append(Path(fullpath))
                continue
            fname = item.get("filename", "")
            subfolder = item.get("subfolder", "")
            if fname.endswith(".mp4"):
                candidate_path = COMFY_OUTPUT_DIR / subfolder / fname
                if candidate_path.exists():
                    mp4_candidates.append(candidate_path)
        if mp4_candidates:
            audio_preferred = [p for p in mp4_candidates if "-audio" in p.name]
            mp4_file_path = audio_preferred[0] if audio_preferred else mp4_candidates[-1]
            break

    if not mp4_file_path:
        mp4s = sorted(COMFY_OUTPUT_DIR.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        if mp4s:
            mp4_file_path = mp4s[0]

    if not mp4_file_path or not mp4_file_path.exists():
        yield {
            "type": "error",
            "error": f"ComfyUI finalizó pero no se encontró el archivo MP4. Salidas: {json.dumps(outputs)[:500]}",
        }
        return

    # Transferir el MP4 íntegro en fragmentos de 512 KB sin límite de tamaño total ni pérdida de calidad
    raw_bytes = mp4_file_path.read_bytes()
    total_size = len(raw_bytes)
    total_chunks = max(1, math.ceil(total_size / STREAM_CHUNK_BYTES))

    for chunk_idx in range(total_chunks):
        start = chunk_idx * STREAM_CHUNK_BYTES
        end = min(total_size, start + STREAM_CHUNK_BYTES)
        b64_part = base64.b64encode(raw_bytes[start:end]).decode("utf-8")

        yield {
            "type": "video_chunk",
            "index": chunk_idx,
            "total": total_chunks,
            "filename": mp4_file_path.name,
            "seed": studio_meta.get("seed"),
            "resolution": studio_meta.get("resolution"),
            "data": b64_part,
        }

    yield {
        "type": "done",
        "filename": mp4_file_path.name,
        "seed": studio_meta.get("seed"),
        "resolution": studio_meta.get("resolution"),
        "bytes": total_size,
        "total_chunks": total_chunks,
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
