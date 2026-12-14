import asyncio
import json
import os
import time
import logging
from urllib.parse import urlparse
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
import uvicorn
from app.model_loader import LocalWhisper
from app.transcript_document import clean_transcript, make_transcript_document
from src.streaming.config import ROOT, load_settings
from src.streaming.session import Session


class TranscriptExport(BaseModel):
    text: str = Field(max_length=100_000)


def browser_origin():
    value = os.environ.get("DENGERKELAS_PUBLIC_ORIGIN", "").strip()
    if not value:
        return None
    parsed = urlparse(value)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise ValueError("DENGERKELAS_PUBLIC_ORIGIN must be a single HTTPS origin")
    port = parsed.port
    host = parsed.hostname if ":" not in parsed.hostname else f"[{parsed.hostname}]"
    return f"https://{host}" if port in (None, 443) else f"https://{host}:{port}"


def create_app():
    config = os.environ.get("DENGERKELAS_CONFIG") or ROOT / "config/config.yaml"
    settings = load_settings(config)
    public_origin = browser_origin()
    backend, model_error = None, None
    try:
        backend = LocalWhisper(settings)
    except Exception as exc:
        model_error = str(exc)
        logging.getLogger(__name__).error("Local model load failed: %s", model_error)
    api = FastAPI()
    single_session = asyncio.Lock()

    @api.get("/", include_in_schema=False)
    @api.get("/dengarkan", include_in_schema=False)
    @api.get("/hasil", include_in_schema=False)
    def website():
        return FileResponse(ROOT / "app/interface.html", media_type="text/html")

    @api.get("/assets/interface.css", include_in_schema=False)
    def stylesheet():
        return FileResponse(ROOT / "app/interface.css", media_type="text/css")

    @api.get("/assets/client.js", include_in_schema=False)
    def browser_client():
        return FileResponse(ROOT / "app/client.js", media_type="text/javascript")

    @api.post("/api/transkrip.docx")
    def export_transcript(export: TranscriptExport):
        text = clean_transcript(export.text)
        if not text:
            raise HTTPException(422, "Transkrip masih kosong.")
        return Response(
            make_transcript_document(text),
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={
                "Content-Disposition": 'attachment; filename="DengerKelas-Transkrip.docx"',
                "Cache-Control": "no-store",
            },
        )

    @api.get("/step2/health")
    def health():
        if public_origin:
            return {"model_ready": backend is not None}
        return {"model_ready": backend is not None, "error": model_error,
                "runtime": backend.metadata() if backend else None}

    @api.get("/step2/fixture")
    def fixture():
        path = ROOT / "data/fixtures/fleurs_id_sample.wav"
        if not path.is_file():
            raise HTTPException(404, "Run the single-fixture download command first")
        return FileResponse(path, media_type="audio/wav")

    @api.websocket("/step2/audio")
    async def audio_socket(socket: WebSocket):
        origin = socket.headers.get("origin")
        if public_origin:
            allowed_origin = origin == public_origin
        else:
            allowed_origin = not origin or urlparse(origin).hostname in ("localhost", "127.0.0.1", "::1")
        if not allowed_origin:
            await socket.close(code=1008)
            return
        await socket.accept()
        session = None
        owns_lock = False
        send_lock = asyncio.Lock()

        async def send(value):
            async with send_lock:
                await socket.send_json(value)

        async def publish():
            while True:
                if session:
                    await send(session.snapshot())
                await asyncio.sleep(.25)

        async def dispose(cancel):
            nonlocal session, owns_lock
            if session:
                await asyncio.to_thread(session.close, cancel=cancel)
                session = None
            if owns_lock:
                single_session.release()
                owns_lock = False

        publisher = asyncio.create_task(publish())
        try:
            while True:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                try:
                    if message.get("bytes") is not None:
                        if session is None:
                            raise RuntimeError("Start a session before sending audio")
                        payload = message["bytes"]
                        if not 0 < len(payload) <= 4 * 192000 or len(payload) % 4:
                            raise ValueError("Invalid PCM packet size")
                        # Web Audio sends little-endian float32, incremental mono.
                        session.push(np.frombuffer(payload, dtype="<f4"))
                        continue
                    command = json.loads(message.get("text") or "{}")
                    kind = command.get("type")
                    if kind == "start":
                        if backend is None:
                            raise RuntimeError("Model lokal belum siap. Periksa langkah unduh model di README, lalu jalankan ulang aplikasi.")
                        if session:
                            await dispose(cancel=True)
                        if single_session.locked():
                            raise RuntimeError("Sesi lain masih aktif. Hentikan sesi tersebut terlebih dahulu.")
                        await single_session.acquire()
                        owns_lock = True
                        session = Session(backend, settings, int(command["sample_rate"]),
                                          source=command.get("source", "browser_microphone"),
                                          persist_log=public_origin is None)
                        await send({"type": "started", "session": session.id})
                    elif kind == "stop" and session:
                        session.stop()
                        await send(session.snapshot())
                    elif kind == "reset":
                        await dispose(cancel=True)
                        await send({"type": "reset", "status": "Siap untuk sesi baru", "history": "", "partial": ""})
                    elif kind == "capture_error":
                        if session:
                            session.fail("Browser microphone: " + str(command.get("message")))
                        await send({"error": "Akses mikrofon gagal. Periksa izin browser dan pilihan mikrofon.", "done": True})
                    elif kind == "render_ack" and session and command.get("session") == session.id:
                        update_id = command.get("update_id")
                        with session.log_lock:
                            emitted = next((e["t"] for e in reversed(session.events)
                                            if e["event"] == "transcript_emitted" and e["update_id"] == update_id), None)
                        session.log("browser_render_ack", update_id=update_id,
                                    emission_to_ack_s=time.perf_counter()-session.started-emitted if emitted is not None else None,
                                    browser_ms=command.get("browser_ms"))
                except Exception as exc:
                    if session:
                        session.fail(str(exc))
                    await send({"error": str(exc), "done": True})
        except WebSocketDisconnect:
            pass
        finally:
            publisher.cancel()
            try:
                await publisher
            except (asyncio.CancelledError, RuntimeError):
                pass
            try:
                await dispose(cancel=True)
            except RuntimeError:
                # Keep exclusive ownership until the decoder actually exits.
                if session:
                    await asyncio.to_thread(session.worker.join)
                    await dispose(cancel=True)

    return api


def run():
    uvicorn.run(create_app(), host="127.0.0.1", port=7860, ws="websockets-sansio",
                ws_max_size=768000, ws_max_queue=4)


if __name__ == "__main__":
    run()
