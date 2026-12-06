import base64
import json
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

comfy_process = None

REQUIRED_MODELS = [
    (
        "diffusion_models",
        "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
    ),
    (
        "text_encoders",
        "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
    ),
    (
        "vae",
        "ltx-2.5-video-vae-conv-bf16.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    ),
    (
        "vae",
        "ltx-2.5-audio-vae-bf16.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-audio-vae-bf16.safetensors",
    ),
    (
        "latent_upscale_models",
        "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    ),
    (
        "loras",
        "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
        "https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control/resolve/main/ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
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
                # Mover contenido si existiera y reemplazar por enlace simbólico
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


def ensure_models_downloaded(job: dict | None = None):
    """Descarga en Python puro los pesos oficiales de LTX-2.5 (sin depender de scripts .sh)."""
    model_root = setup_model_directories()
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}

    total = len(REQUIRED_MODELS)
    for idx, (subfolder, filename, url) in enumerate(REQUIRED_MODELS, start=1):
        dest_dir = model_root / subfolder
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / filename

        # También asegurar visibilidad en /comfyui/models/<subfolder>/<filename>
        comfy_file = COMFY_MODELS_DIR / subfolder / filename
        if dest_file.exists() and dest_file.stat().st_size > 1_000_000:
            if not comfy_file.exists():
                try:
                    comfy_file.symlink_to(dest_file)
                except Exception:
                    pass
            continue

        if job is not None:
            runpod.serverless.progress_update(
                job,
                {
                    "percent": min(19, 8 + idx * 2),
                    "stage": f"Descargando motor LTX-2.5 ({idx}/{total})...",
                },
            )

        print(f"[Director Studio] Descargando {filename} ({idx}/{total})...", flush=True)
        part_file = dest_dir / f"{filename}.part"

        with requests.get(url, headers=headers, stream=True, timeout=120, allow_redirects=True) as resp:
            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"HuggingFace rechazó la descarga de {filename} (HTTP {resp.status_code}). "
                    "Verifica que la variable HF_TOKEN esté guardada en RunPod y que hayas hecho clic "
                    "en 'Agree and access repository' en https://huggingface.co/Lightricks/LTX-2.5."
                )
            resp.raise_for_status()

            with open(part_file, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)

        part_file.replace(dest_file)
        if not comfy_file.exists():
            try:
                comfy_file.symlink_to(dest_file)
            except Exception:
                pass
        print(f"[Director Studio] Listo: {filename}", flush=True)


def ensure_comfyui_running(job: dict | None = None):
    """Descarga modelos faltantes e inicia ComfyUI en segundo plano una única vez."""
    global comfy_process

    ensure_models_downloaded(job)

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
    """Guarda el video blocking (.mp4), referencias (@etiquetas) y audios (.wav/.mp3) en /comfyui/input."""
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
        return "Analizando blocking de Blender..."
    if nid in {"59", "71", "73"}:
        return "Finalizando archivo..."
    if nid in {"72"}:
        return "Escalando máster 4K..."
    return "Generando video con LTX-2.5..."


def upload_to_s3_if_configured(file_path: Path) -> str | None:
    bucket_name = os.environ.get("BUCKET_NAME")
    endpoint_url = os.environ.get("BUCKET_ENDPOINT_URL")
    access_key = os.environ.get("BUCKET_ACCESS_KEY_ID")
    secret_key = os.environ.get("BUCKET_SECRET_ACCESS_KEY")

    if not (bucket_name and access_key and secret_key):
        return None

    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )
    key = f"director_studio/{int(time.time())}_{file_path.name}"
    s3.upload_file(str(file_path), bucket_name, key, ExtraArgs={"ContentType": "video/mp4"})
    presigned = s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket_name, "Key": key},
        ExpiresIn=86400,
    )
    return presigned


def handler(job: dict):
    try:
        ensure_comfyui_running(job)
    except Exception as exc:
        return {"error": str(exc)}

    job_input = job.get("input") or {}
    workflow = job_input.get("workflow")
    studio_meta = job_input.get("studio_meta") or {}

    if not workflow:
        return {"error": "No se recibió un grafo workflow válido en la petición."}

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
        return {"error": f"ComfyUI rechazó el grafo: {queue_resp.text}"}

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
                    "ComfyUI cerró la conexión inesperadamente (posible pico de memoria RAM/VRAM en la GPU). "
                    "Intenta con una duración más corta (2s o 4s) o menos referencias."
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
                print(f"[Director Studio] {execution_error_msg}", flush=True)
                break

            if msg_type == "executing":
                current_node = data.get("node")
                if current_node is None and data.get("prompt_id") == prompt_id:
                    break
                if current_node is not None:
                    executed_nodes += 1
                    base_pct = min(92, int(20 + (executed_nodes / total_nodes) * 70))
                    runpod.serverless.progress_update(
                        job,
                        {
                            "percent": base_pct,
                            "stage": stage_message_for_node(current_node),
                        },
                    )
            elif msg_type == "progress":
                step_val = data.get("value", 0)
                step_max = max(1, data.get("max", 1))
                node_id = data.get("node", "")
                fine_pct = min(95, int(35 + (step_val / step_max) * 55))
                runpod.serverless.progress_update(
                    job,
                    {
                        "percent": fine_pct,
                        "stage": stage_message_for_node(node_id),
                    },
                )
    finally:
        ws.close()

    if execution_error_msg:
        return {"error": execution_error_msg}

    # Recuperar archivo MP4 generado desde el historial de ComfyUI
    hist_resp = requests.get(f"http://{COMFY_HOST}/history/{prompt_id}", timeout=30)
    history = hist_resp.json().get(prompt_id, {})

    # Verificar si ComfyUI registró un error en el historial
    status_info = history.get("status") or {}
    if status_info.get("status_str") == "error":
        msgs = status_info.get("messages") or []
        return {"error": f"ComfyUI devolvió un error al procesar la toma: {json.dumps(msgs)[-800:]}"}

    outputs = history.get("outputs", {})

    mp4_file_path = None
    for _node_id, node_out in outputs.items():
        candidates = (node_out.get("gifs") or []) + (node_out.get("videos") or []) + (node_out.get("images") or [])
        for item in candidates:
            fullpath = item.get("fullpath")
            if fullpath and fullpath.endswith(".mp4") and Path(fullpath).exists():
                mp4_file_path = Path(fullpath)
                break
            fname = item.get("filename", "")
            subfolder = item.get("subfolder", "")
            if fname.endswith(".mp4"):
                candidate_path = COMFY_OUTPUT_DIR / subfolder / fname
                if candidate_path.exists():
                    mp4_file_path = candidate_path
                    break
        if mp4_file_path:
            break

    if not mp4_file_path:
        mp4s = sorted(COMFY_OUTPUT_DIR.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        if mp4s:
            mp4_file_path = mp4s[0]

    if not mp4_file_path or not mp4_file_path.exists():
        return {
            "error": (
                "ComfyUI finalizó pero no se encontró el archivo MP4 resultante. "
                f"Resumen de salidas: {json.dumps(outputs)[:600]}"
            )
        }

    s3_url = upload_to_s3_if_configured(mp4_file_path)
    if s3_url:
        return {
            "seed": studio_meta.get("seed"),
            "resolution": studio_meta.get("resolution"),
            "video": {
                "filename": mp4_file_path.name,
                "type": "s3_url",
                "url": s3_url,
            },
        }

    encoded_mp4 = base64.b64encode(mp4_file_path.read_bytes()).decode("utf-8")
    return {
        "seed": studio_meta.get("seed"),
        "resolution": studio_meta.get("resolution"),
        "video": {
            "filename": mp4_file_path.name,
            "type": "base64",
            "data": encoded_mp4,
        },
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
