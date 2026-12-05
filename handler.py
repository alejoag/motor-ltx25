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

comfy_process = None


def ensure_comfyui_running():
    """Inicia ComfyUI en segundo plano una única vez cuando despierta el worker."""
    global comfy_process
    try:
        r = requests.get(f"http://{COMFY_HOST}/system_stats", timeout=2)
        if r.status_code == 200:
            return
    except Exception:
        pass

    if os.path.exists("/download_models.sh"):
        subprocess.run(["/download_models.sh"], check=False)

    COMFY_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    COMFY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comfy_process = subprocess.Popen(
        [
            "python",
            "/comfyui/main.py",
            "--disable-auto-launch",
            "--disable-metadata",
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
    if nid in {"10", "11", "12", "13", "14", "15"}:
        return "Analizando blocking de Blender..."
    if nid in {"53", "67", "74"}:
        return "Finalizando archivo..."
    if nid in {"70", "71", "72", "73"}:
        return "Re-detallando máster 4K con LTX-2.5..."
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
    ensure_comfyui_running()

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

    try:
        while True:
            raw_msg = ws.recv()
            if isinstance(raw_msg, bytes):
                continue
            msg = json.loads(raw_msg)
            msg_type = msg.get("type")
            data = msg.get("data") or {}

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

    # Recuperar archivo MP4 generado desde el historial de ComfyUI
    hist_resp = requests.get(f"http://{COMFY_HOST}/history/{prompt_id}", timeout=30)
    history = hist_resp.json().get(prompt_id, {})
    outputs = history.get("outputs", {})

    mp4_file_path = None
    for _node_id, node_out in outputs.items():
        candidates = (node_out.get("gifs") or []) + (node_out.get("videos") or []) + (node_out.get("images") or [])
        for item in candidates:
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
        # Búsqueda de respaldo por el MP4 más reciente en /comfyui/output
        mp4s = sorted(COMFY_OUTPUT_DIR.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        if mp4s:
            mp4_file_path = mp4s[0]

    if not mp4_file_path or not mp4_file_path.exists():
        return {"error": "ComfyUI finalizó pero no se encontró el archivo MP4 resultante."}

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

