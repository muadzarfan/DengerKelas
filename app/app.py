"""Aplikasi demo DengerKelas dan endpoint transkripsi."""
import asyncio
import json
import os
import time
import logging
import re
from io import BytesIO
from urllib.parse import urlparse
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field
import uvicorn
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from app.model_loader import LocalWhisper, ROOT, Session, load_settings


class TranscriptExport(BaseModel):
    text: str = Field(max_length=100_000)


def clean_transcript(text):
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", "", text).strip()


def make_transcript_document(text):
    document = Document()
    document.core_properties.title = "Transkrip kelas"
    document.core_properties.author = "DengerKelas"
    document.core_properties.language = "id"

    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)

    normal = document.styles["Normal"]
    title = document.styles["Title"]
    for style, size in ((normal, 12), (title, 18)):
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        fonts = style.element.xpath("./w:rPr/w:rFonts")[0]
        for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn("w:" + attribute), None)
        style.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1
    title.paragraph_format.keep_with_next = True
    title.font.bold = True
    for border in title.element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")

    document.add_paragraph("Transkrip kelas", style="Title")
    for line in text.splitlines():
        document.add_paragraph(line)

    output = BytesIO()
    document.save(output)
    return output.getvalue()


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
        return HTMLResponse(INTERFACE_HTML)

    @api.get("/assets/interface.css", include_in_schema=False)
    def stylesheet():
        return Response(INTERFACE_CSS, media_type="text/css")

    @api.get("/assets/client.js", include_in_schema=False)
    def browser_client():
        return Response(CLIENT_JS, media_type="text/javascript")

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
        path = ROOT / "data/processed/fleurs_id_sample.wav"
        if not path.is_file():
            raise HTTPException(404, "Place a local replay WAV at data/processed/fleurs_id_sample.wav")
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


# Frontend bundle kept in this module to match the project directory layout.
INTERFACE_HTML = r'''<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#f7f2ea">
  <title>DengerKelas</title>
  <link rel="stylesheet" href="/assets/interface.css">
  <script src="/assets/client.js" defer></script>
</head>
<body>
<main class="dk-page" id="dk-root">
  <header class="dk-header">
    <div class="dk-wrap dk-header-inner">
      <a class="dk-brand" href="/" data-page-link aria-label="Beranda DengerKelas">
        <span class="dk-mark" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
        <span>DengerKelas</span>
      </a>
      <span class="dk-language">Bahasa Indonesia</span>
    </div>
  </header>

  <section class="dk-wrap dk-stage dk-home" id="dk-home" aria-labelledby="dk-home-title">
    <div class="dk-intro">
      <h1 id="dk-home-title" tabindex="-1">Caption kelas<br>secara <em>langsung</em></h1>
      <a class="dk-start dk-cta" href="/dengarkan" data-page-link>Denger sekarang <span aria-hidden="true">↗</span></a>
    </div>
    <div class="dk-console dk-home-art" aria-hidden="true">
      <div class="dk-art-wave"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
      <div class="dk-art-caption"><i></i><i></i><i></i></div>
    </div>
  </section>

  <div class="dk-wrap dk-stage" id="dk-listen" hidden>
    <section class="dk-intro" aria-labelledby="dk-listen-title">
      <h1 id="dk-listen-title" tabindex="-1">Dengerin <em>kelas</em></h1>
      <p class="dk-lead">Izinkan akses mikrofon agar penjelasan dosen muncul sebagai teks.</p>
      <div class="dk-actions dk-listen-actions">
        <button type="button" class="dk-start" id="dk-start">
          <span class="dk-mic" aria-hidden="true"></span>Mulai dengerin
        </button>
        <button type="button" class="dk-button" id="dk-pause" disabled>Pause</button>
        <button type="button" class="dk-button" id="dk-stop" disabled>Selesai</button>
        <button type="button" class="dk-button" id="dk-reset" disabled>Reset dari awal</button>
      </div>
    </section>
    <section class="dk-console" aria-labelledby="dk-caption-title">
      <header class="dk-console-header">
        <h2 id="dk-caption-title">Transkripsi</h2>
        <p class="dk-status-line">
          <span class="dk-status-dot" aria-hidden="true"></span>
          <span id="dk-status" role="status">Siap mendengarkan</span>
        </p>
      </header>
      <section class="dk-transcript-region" aria-labelledby="dk-history-label">
        <h3 id="dk-history-label">Riwayat</h3>
        <p class="dk-transcript" id="dk-history"></p>
      </section>
      <section class="dk-transcript-region dk-provisional" aria-labelledby="dk-partial-label">
        <h3 id="dk-partial-label">Sedang diperbarui</h3>
        <p class="dk-transcript" id="dk-partial"></p>
      </section>
    </section>
  </div>

  <div class="dk-wrap dk-result" id="dk-result" hidden>
    <section class="dk-intro" aria-labelledby="dk-result-title">
      <h1 id="dk-result-title" tabindex="-1">Transkrip kelas</h1>
      <p class="dk-lead" id="dk-result-summary"></p>
      <div class="dk-actions">
        <button type="button" class="dk-start" id="dk-read" aria-controls="dk-reader" aria-expanded="false">Baca transkrip</button>
        <button type="button" class="dk-button" id="dk-download">Unduh Word (.docx)</button>
      </div>
      <p class="dk-download-status" role="status" id="dk-download-status" hidden></p>
      <a class="dk-again" href="/dengarkan" data-page-link>Dengerin lagi <span aria-hidden="true">↗</span></a>
    </section>
    <article class="dk-reader" id="dk-reader" aria-labelledby="dk-reader-title" hidden>
      <h2 id="dk-reader-title" tabindex="-1">Hasil transkripsi</h2>
      <div id="dk-result-text"></div>
    </article>
  </div>

  <details class="dk-wrap dk-tools" id="dk-tools" hidden>
    <summary>Panel pengembangan</summary>
    <div class="dk-actions">
      <button type="button" class="dk-button" id="dk-replay">Replay sampel singkat</button>
      <button type="button" class="dk-button" id="dk-long">Replay berulang 125 detik</button>
    </div>
    <p id="dk-timing">Belum ada audio.</p>
    <p id="dk-session"></p>
  </details>
</main>
</body>
</html>
'''

INTERFACE_CSS = r'''body { margin: 0; background: #f7f2ea; }
.dk-page {
  --dk-cream: #f7f2ea;
  --dk-navy: #1c2b5a;
  --dk-orange: #ff7a1a;
  --dk-muted: #4d5876;
  --dk-console-text: #f7f2ea;
  --dk-console-muted: #cbd2e8;
  box-sizing: border-box;
  min-height: 100svh;
  color-scheme: light;
  color: var(--dk-navy);
  background-color: var(--dk-cream);
  background-image: radial-gradient(rgba(28, 43, 90, .105) 1px, transparent 1px);
  background-size: 1.42rem 1.42rem;
  font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
}
.dk-page *, .dk-page *::before, .dk-page *::after { box-sizing: inherit; }
.dk-page [hidden] { display: none !important; }
.dk-page a { color: inherit; }
.dk-wrap {
  width: min(calc(100% - 2 * clamp(1rem, 5.3vw, 4.4rem)), 83rem);
  margin-inline: auto;
}
.dk-header { border-bottom: 1px solid rgba(28, 43, 90, .16); background: var(--dk-cream); }
.dk-header-inner { min-height: 4.7rem; display: flex; justify-content: space-between; align-items: center; gap: .85rem; }
.dk-brand { display: inline-flex; align-items: center; gap: .62rem; font-weight: 750; letter-spacing: -.05em; font-size: 1.36rem; text-decoration: none; }
.dk-brand > span:last-child { color: var(--dk-navy); }
.dk-mark {
  height: 2.25rem;
  width: 2.25rem;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: .14rem;
  border-radius: .48rem;
  background: var(--dk-navy);
}
.dk-mark i { width: .16rem; height: .55rem; border-radius: .2rem; background: var(--dk-cream); }
.dk-mark i:nth-child(2) { height: .9rem; background: var(--dk-orange); }
.dk-mark i:nth-child(3) { height: .72rem; }
.dk-mark i:nth-child(4) { height: .4rem; }
.dk-language { color: var(--dk-muted); font-size: .89rem; font-weight: 600; text-align: end; }
.dk-stage {
  display: grid;
  grid-template-columns: minmax(0, .95fr) minmax(0, 1fr);
  align-items: center;
  gap: clamp(2rem, 4.6vw, 4.7rem);
  min-height: min(43rem, calc(100svh - 4.7rem));
  padding-block: clamp(2.1rem, 7vw, 6.4rem);
}
.dk-intro h1 {
  margin: 0;
  color: var(--dk-navy);
  font-family: inherit;
  font-weight: 750;
  font-size: clamp(2.5rem, 5.4vw, 5.3rem);
  line-height: 1.04;
  letter-spacing: -.07em;
}
.dk-intro h1 em {
  color: inherit;
  font-style: normal;
  text-decoration: underline;
  text-decoration-color: var(--dk-orange);
  text-decoration-thickness: .075em;
  text-underline-offset: .115em;
  text-decoration-skip-ink: none;
}
.dk-lead { margin: 1.65rem 0 1.85rem; color: var(--dk-muted); font-size: clamp(1rem, 1.32vw, 1.15rem); line-height: 1.56; max-width: 27rem; }
.dk-actions { display: flex; flex-wrap: wrap; align-items: center; gap: .6rem; }
.dk-page button, .dk-page .dk-cta {
  min-height: 3rem;
  padding: .66rem .95rem;
  margin: 0;
  border-radius: .48rem;
  border: 1px solid transparent;
  color: var(--dk-navy);
  font: inherit;
  font-size: .98rem;
  font-weight: 670;
  cursor: pointer;
  white-space: nowrap;
}
.dk-page button:disabled { cursor: default; opacity: .5; }
.dk-page :is(a, button, summary):focus-visible { outline: 3px solid var(--dk-navy); outline-offset: .23rem; }
.dk-page :is(h1, h2)[tabindex]:focus { outline: none; }
.dk-page .dk-button { background: var(--dk-cream); border-color: #7b829b; }
.dk-page .dk-button:not(:disabled):hover { background: #ede5d9; border-color: var(--dk-navy); }
.dk-page .dk-start {
  display: inline-flex;
  gap: .6rem;
  align-items: center;
  justify-content: center;
  min-width: 10.1rem;
  background: var(--dk-orange);
  border-color: var(--dk-orange);
}
.dk-page .dk-start:not(:disabled):hover { background: #ff9447; border-color: #ff9447; }
.dk-home .dk-cta {
  min-height: 4rem;
  margin-top: clamp(1.65rem, 4vw, 2.55rem);
  padding: .85rem 1.3rem;
  gap: 1.8rem;
  font-size: 1.14rem;
  text-decoration: none;
}
.dk-home-art {
  min-height: clamp(14rem, 35vw, 23rem);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: clamp(1.35rem, 4vw, 2.4rem);
  background-image: radial-gradient(rgba(247, 242, 234, .15) 1px, transparent 1px);
  background-size: 1rem 1rem;
}
.dk-art-wave { display: flex; align-items: center; gap: clamp(.34rem, .8vw, .68rem); height: clamp(3.2rem, 8vw, 6.3rem); }
.dk-art-wave i { height: 40%; width: clamp(.32rem, .75vw, .64rem); border-radius: 1em; background: var(--dk-cream); }
.dk-art-wave i:is(:nth-child(2), :nth-child(6)) { height: 63%; }
.dk-art-wave i:is(:nth-child(3), :nth-child(5)) { height: 80%; }
.dk-art-wave i:nth-child(4) { height: 100%; background: var(--dk-orange); }
.dk-art-caption {
  display: grid;
  gap: .62rem;
  width: min(100%, 17.5rem);
  padding: 1.02rem;
  border: 1px solid rgba(247, 242, 234, .23);
  border-radius: .6rem;
  background: var(--dk-navy);
}
.dk-art-caption i { height: .3rem; border-radius: 1em; background: rgba(247, 242, 234, .62); }
.dk-art-caption i:nth-child(2) { width: 78%; }
.dk-art-caption i:nth-child(3) { width: 43%; background: var(--dk-orange); }
.dk-mic { display: inline-block; width: 1rem; height: 1.18rem; position: relative; border: solid currentColor; border-width: 0 1.5px 1.5px; border-radius: 0 0 .5rem .5rem; clip-path: polygon(0 45%, 25% 45%, 25% 0, 75% 0, 75% 45%, 100% 45%, 100% 100%, 0 100%); }
.dk-mic::before { content: ""; position: absolute; width: .38rem; height: .78rem; left: 50%; top: 0; transform: translateX(-50%); border-radius: .3rem; background: currentColor; }
.dk-console {
  min-width: 0;
  color: var(--dk-console-text);
  background: var(--dk-navy);
  border-radius: 1.1rem;
  padding: clamp(1.1rem, 2.5vw, 2.15rem);
  box-shadow: 0 1rem 2.7rem rgba(28, 43, 90, .14);
}
.dk-console-header { padding-bottom: 1.1rem; display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: .6rem 1.1rem; }
.dk-console h2, .dk-console h3 { font-family: inherit; margin: 0; color: inherit; }
.dk-console h2 { font-size: clamp(1.35rem, 2vw, 1.75rem); font-weight: 730; line-height: 1.18; letter-spacing: -.04em; }
.dk-status-line { display: flex; gap: .45rem; align-items: center; margin: 0; color: var(--dk-console-muted); font-size: .88rem; line-height: 1.35; }
.dk-status-dot { height: .44rem; width: .44rem; flex: none; border-radius: 50%; background: var(--dk-orange); }
.dk-transcript-region { border-top: 1px solid rgba(247, 242, 234, .23); min-height: 9.4rem; padding-block: 1.03rem; }
.dk-transcript-region h3 { margin-bottom: .5rem; font-size: .86rem; font-weight: 650; color: var(--dk-console-muted); }
.dk-provisional { min-height: 7rem; padding-bottom: .25rem; }
.dk-provisional h3 { color: #ffae76; }
.dk-transcript {
  max-height: min(16rem, 33vh);
  overflow: auto;
  margin: 0;
  color: var(--dk-console-text);
  font-size: clamp(1.16rem, 1.65vw, 1.5rem);
  line-height: 1.55;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.dk-transcript:empty::before { content: "—"; color: var(--dk-console-muted); }
.dk-result { padding-block: clamp(2.6rem, 8vw, 6.1rem); }
.dk-result > section, .dk-reader { max-width: 49rem; }
.dk-result .dk-lead { max-width: none; }
.dk-again { display: inline-block; margin-top: 1.35rem; font-weight: 650; text-underline-offset: .18em; }
.dk-download-status { margin: .8rem 0 0; }
.dk-reader {
  margin-top: 2rem;
  padding: clamp(1.15rem, 4vw, 2.35rem);
  border: 1px solid rgba(28, 43, 90, .22);
  border-radius: .9rem;
  background: var(--dk-cream);
}
.dk-reader h2 { margin: 0 0 .9rem; font-size: 1.45rem; }
.dk-reader p { margin: 0; font-size: clamp(1.03rem, 1.8vw, 1.18rem); line-height: 1.75; white-space: pre-wrap; overflow-wrap: anywhere; }
.dk-reader p + p { margin-top: .9rem; }
.dk-timed-paragraph { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: .8rem; }
.dk-timed-paragraph time { font-size: .88em; font-weight: 650; font-variant-numeric: tabular-nums; align-self: baseline; }
.dk-tools { padding-bottom: 2rem; font-size: .9rem; }
.dk-tools summary { cursor: pointer; margin-bottom: .6rem; }
.dk-tools p { margin: .5rem 0 0; }
@media (max-width: 53rem) {
  .dk-header-inner { min-height: 3.9rem; }
  .dk-stage { min-height: 0; grid-template-columns: minmax(0, 1fr); gap: 2rem; padding-block: 2.8rem 2.6rem; }
  .dk-intro h1 { font-size: clamp(2.7rem, 8.5vw, 4.35rem); }
  .dk-lead { margin: 1.15rem 0 1.25rem; }
  .dk-transcript-region { min-height: 6.65rem; }
  .dk-provisional { min-height: 5.3rem; }
}
@media (max-width: 28rem) {
  .dk-stage { gap: 1.5rem; padding-block: 2.1rem 2rem; }
  .dk-actions { gap: .48rem; }
  .dk-page button { padding-inline: .7rem; font-size: .92rem; }
  .dk-page .dk-start { min-width: 0; }
  .dk-listen-actions > .dk-start { flex-basis: 100%; }
  .dk-result .dk-actions > button { flex: 1 1 auto; }
  .dk-language { font-size: .79rem; }
  .dk-console-header { gap: .55rem; }
}
'''

CLIENT_JS = r'''const el = (id) => document.getElementById('dk-' + id);
const routes = {'/': 'home', '/dengarkan': 'listen', '/hasil': 'result'};
const titles = {home: 'DengerKelas', listen: 'Dengerin kelas | DengerKelas', result: 'Transkrip kelas | DengerKelas'};
const storageKey = 'dengerkelas.transkrip.v2';
let capture = null;
let phase = 'idle';
let page = null;
let transcript = {text: '', paragraphs: []};

try {
  const saved = JSON.parse(sessionStorage.getItem(storageKey));
  if (typeof saved?.text === 'string' && Array.isArray(saved.paragraphs)) {
    transcript = saved;
  } else {
    transcript.text = sessionStorage.getItem('dengerkelas.transkrip') || '';
  }
} catch (_) {}

function status(text) { el('status').textContent = text; }

function setPhase(next) {
  phase = next;
  const idle = phase === 'idle';
  const paused = phase === 'paused';
  el('start').disabled = !idle;
  el('pause').disabled = phase !== 'listening' && !paused;
  el('pause').textContent = paused ? 'Lanjutkan' : 'Pause';
  el('stop').disabled = phase !== 'listening' && !paused;
  el('reset').disabled = !['listening', 'paused', 'idle'].includes(phase) ||
    (idle && !el('history').textContent && !el('partial').textContent);
  el('replay').disabled = !idle;
  el('long').disabled = !idle;
}

function clearCaptions() {
  el('history').textContent = '';
  el('partial').textContent = '';
  el('timing').textContent = 'Belum ada audio.';
  el('session').textContent = '';
}

function updateCaption(id, text) {
  const region = el(id);
  if (region.textContent === text) return;
  const atBottom = region.scrollHeight - region.scrollTop - region.clientHeight < 16;
  region.textContent = text;
  if (atBottom) region.scrollTop = region.scrollHeight;
}

function formatTimestamp(seconds) {
  const minutes = String(Math.floor(seconds / 60)).padStart(2, '0');
  return minutes + ':' + String(seconds % 60).padStart(2, '0');
}

function renderTranscript() {
  const reader = el('result-text');
  reader.replaceChildren();
  if (!transcript.paragraphs.length) {
    const paragraph = document.createElement('p');
    paragraph.textContent = transcript.text;
    reader.append(paragraph);
    return;
  }
  for (const {seconds, text} of transcript.paragraphs) {
    const paragraph = document.createElement('p');
    paragraph.className = 'dk-timed-paragraph';
    const time = document.createElement('time');
    time.dateTime = 'PT' + seconds + 'S';
    time.textContent = formatTimestamp(seconds);
    const content = document.createElement('span');
    content.textContent = text;
    paragraph.append(time, content);
    reader.append(paragraph);
  }
}

function showPage(moveFocus) {
  const next = routes[location.pathname.replace(/\/$/, '') || '/'] || 'home';
  if (page === 'listen' && next !== 'listen') {
    if (capture) closeCapture(capture);
    clearCaptions();
    setPhase('idle');
    status('Siap mendengarkan');
  }
  page = next;
  Object.values(routes).forEach((view) => { el(view).hidden = view !== page; });
  document.title = titles[page];
  el('tools').hidden = page !== 'listen' || new URLSearchParams(location.search).get('debug') !== '1';
  if (page === 'result') {
    el('result-summary').textContent = transcript.text
      ? 'Baca di sini atau simpan sebagai dokumen Word.'
      : 'Belum ada transkrip untuk ditampilkan.';
    el('read').disabled = el('download').disabled = !transcript.text;
    el('read').setAttribute('aria-expanded', 'false');
    el('reader').hidden = true;
    el('download-status').hidden = true;
    renderTranscript();
  }
  if (moveFocus) {
    window.scrollTo(0, 0);
    el(page + '-title').focus({preventScroll: true});
  }
}

function navigate(path, replace = false) {
  if (location.pathname + location.search !== path) {
    history[replace ? 'replaceState' : 'pushState'](null, '', path);
  }
  showPage(true);
}

function send(run, message) {
  if (run.socket?.readyState === WebSocket.OPEN) run.socket.send(JSON.stringify(message));
}

function releaseAudio(run) {
  run.media?.getTracks().forEach((track) => track.stop());
  if (run.source) {
    run.source.onended = null;
    run.source.disconnect();
  }
  run.node?.disconnect();
  run.silentGain?.disconnect();
  const audio = run.audio;
  run.media = run.source = run.node = run.silentGain = run.audio = null;
  if (audio && audio.state !== 'closed') void audio.close().catch(() => {});
}

function closeCapture(run) {
  if (capture === run) capture = null;
  run.rejectStart?.(new Error('Sesi ditutup'));
  releaseAudio(run);
  run.socket?.close();
}

function fail(run, message) {
  if (capture !== run) return;
  closeCapture(run);
  setPhase('idle');
  status(message);
}

function finish(run, paragraphs) {
  transcript = {text: el('history').textContent.trim(), paragraphs: paragraphs ?? []};
  try { sessionStorage.setItem(storageKey, JSON.stringify(transcript)); } catch (_) {}
  closeCapture(run);
  navigate('/hasil');
}

function onSnapshot(run, data) {
  if (capture !== run) return;
  if (data.type === 'started') {
    run.session = data.session;
    run.resolveStart?.();
    return;
  }
  if (data.type === 'reset' && phase === 'resetting') {
    closeCapture(run);
    setPhase('idle');
    status('Siap mendengarkan');
    return;
  }
  if (data.session && data.session !== run.session) return;
  if (data.error) { fail(run, data.error); return; }
  if (phase === 'resetting') return;
  if (data.status && phase === 'listening') status(data.status);
  if (data.history !== undefined) updateCaption('history', data.history);
  if (data.partial !== undefined) updateCaption('partial', data.partial);
  if (data.audio_seconds !== undefined) {
    const proc = data.processing_seconds === null ? '—' : data.processing_seconds.toFixed(2) + ' s';
    el('timing').textContent = 'Audio ' + data.audio_seconds.toFixed(2) + ' s · proses terakhir ' + proc
      + ' · audio belum diproses ' + data.lag_seconds.toFixed(2) + ' s';
    el('session').textContent = 'Sesi: ' + data.session;
  }
  if (data.update_id > run.lastAck) {
    run.lastAck = data.update_id;
    requestAnimationFrame(() => requestAnimationFrame(() => send(run, {
      type: 'render_ack', session: data.session, update_id: data.update_id, browser_ms: performance.now(),
    })));
  }
  if (data.done) finish(run, data.paragraphs);
}

const workletCode = `
class ChunkCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(Math.round(sampleRate / 4));
    this.used = 0;
    this.running = true;
    this.port.onmessage = ({data}) => {
      this.running = data === 'resume';
      if (this.running) return;
      this.flush();
      this.port.postMessage({control: data});
    };
  }
  flush() {
    if (!this.used) return;
    const packet = this.buffer.slice(0, this.used);
    this.used = 0;
    this.port.postMessage(packet, [packet.buffer]);
  }
  process(inputs) {
    const channels = inputs[0];
    if (!this.running || !channels?.length) return true;
    for (let i = 0; i < channels[0].length; i++) {
      let value = 0;
      for (const channel of channels) value += channel[i] / channels.length;
      this.buffer[this.used++] = value;
      if (this.used === this.buffer.length) this.flush();
    }
    return true;
  }
}
registerProcessor('dk-chunk-capture', ChunkCapture);`;

async function loadReplay(audio, seconds) {
  const response = await fetch('/step2/fixture');
  if (!response.ok) throw new Error('Sampel replay belum tersedia.');
  const clip = await audio.decodeAudioData(await response.arrayBuffer());
  if (!seconds) return clip;
  const replay = audio.createBuffer(clip.numberOfChannels, Math.ceil(seconds * audio.sampleRate), audio.sampleRate);
  const unit = clip.length + audio.sampleRate;
  for (let c = 0; c < clip.numberOfChannels; c++) {
    const dst = replay.getChannelData(c);
    const input = clip.getChannelData(c);
    for (let offset = 0; offset < dst.length; offset += unit) {
      dst.set(input.subarray(0, dst.length - offset), offset);
    }
  }
  return replay;
}

async function connect(run) {
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const socket = run.socket = new WebSocket(protocol + '//' + location.host + '/step2/audio');
  await new Promise((resolve, reject) => {
    const error = new Error('Koneksi terputus. Coba mulai lagi.');
    socket.onmessage = ({data}) => onSnapshot(run, JSON.parse(data));
    socket.onopen = resolve;
    socket.onerror = () => reject(error);
    socket.onclose = () => { reject(error); fail(run, error.message); };
  });
}

function startSession(run, source) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => run.rejectStart(new Error('Model belum siap. Coba mulai lagi.')), 10000);
    const settle = (callback) => (value) => {
      clearTimeout(timer);
      run.resolveStart = run.rejectStart = null;
      callback(value);
    };
    run.resolveStart = settle(resolve);
    run.rejectStart = settle(reject);
    send(run, {type: 'start', sample_rate: run.audio.sampleRate, source});
  });
}

function submitStop(run) {
  send(run, {type: 'stop'});
  releaseAudio(run);
}

async function onAudioPacket(run, data) {
  if (capture !== run || phase === 'resetting') return;
  if (data.control === 'stop') { submitStop(run); return; }
  if (data.control === 'pause') {
    run.media?.getTracks().forEach((track) => { track.enabled = false; });
    try {
      await run.audio.suspend();
      if (capture !== run) return;
      setPhase('paused');
      status('Dijeda');
    } catch (_) { fail(run, 'Audio gagal dijeda. Coba mulai lagi.'); }
    return;
  }
  if (run.socket.bufferedAmount > 256000) {
    fail(run, 'Pengiriman audio tertinggal. Coba mulai lagi.');
    return;
  }
  if (run.socket.readyState === WebSocket.OPEN) run.socket.send(data.buffer);
}

async function start(replaySeconds = null) {
  if (page !== 'listen' || phase !== 'idle') return;
  const run = capture = {session: null, lastAck: 0};
  clearCaptions();
  setPhase('starting');
  status('Menyiapkan audio…');
  try {
    const microphone = replaySeconds === null;
    if (microphone && !navigator.mediaDevices?.getUserMedia) {
      throw new Error('Mikrofon memerlukan halaman HTTPS atau localhost.');
    }
    const audio = run.audio = new AudioContext();
    const resumed = audio.resume().then(() => true, () => false);
    if (microphone) {
      const media = await navigator.mediaDevices.getUserMedia({
        audio: {channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false},
      });
      if (capture !== run) { media.getTracks().forEach((track) => track.stop()); return; }
      run.media = media;
    }
    if (!await resumed || !audio.audioWorklet) throw new Error('Audio belum bisa diproses di browser ini.');
    if (capture !== run) return;
    const replay = microphone ? null : await loadReplay(audio, replaySeconds);
    if (capture !== run) return;
    const blob = URL.createObjectURL(new Blob([workletCode], {type: 'text/javascript'}));
    try { await audio.audioWorklet.addModule(blob); } finally { URL.revokeObjectURL(blob); }
    if (capture !== run) return;
    run.node = new AudioWorkletNode(audio, 'dk-chunk-capture');
    run.node.port.onmessage = (event) => { void onAudioPacket(run, event.data); };
    run.silentGain = audio.createGain();
    run.silentGain.gain.value = 0;
    run.node.connect(run.silentGain);
    run.silentGain.connect(audio.destination);
    await connect(run);
    if (capture !== run) return;
    await startSession(run, microphone ? 'browser_microphone' : 'browser_paced_public_fixture');
    if (capture !== run) return;
    run.source = microphone ? audio.createMediaStreamSource(run.media) : audio.createBufferSource();
    run.source.connect(run.node);
    if (replay) {
      run.source.buffer = replay;
      run.source.onended = stop;
      run.source.start();
    }
    setPhase('listening');
    status(microphone ? 'Sedang mendengarkan' : 'Replay berjalan sesuai waktu audio');
  } catch (error) {
    fail(run, error.name === 'NotAllowedError' ? 'Izinkan akses mikrofon untuk mulai dengerin.' : error.message);
  }
}

async function togglePause() {
  const run = capture;
  if (phase === 'listening') {
    setPhase('pausing');
    run.node.port.postMessage('pause');
    return;
  }
  if (phase !== 'paused') return;
  setPhase('resuming');
  try {
    run.media?.getTracks().forEach((track) => { track.enabled = true; });
    run.node.port.postMessage('resume');
    await run.audio.resume();
    if (capture !== run) return;
    setPhase('listening');
    status('Sedang mendengarkan');
  } catch (_) { fail(run, 'Audio gagal dilanjutkan. Coba mulai lagi.'); }
}

function stop() {
  if (phase !== 'listening' && phase !== 'paused') return;
  const paused = phase === 'paused';
  const run = capture;
  setPhase('stopping');
  status('Menyelesaikan transkrip…');
  if (paused) submitStop(run);
  else run.node.port.postMessage('stop');
}

function reset() {
  clearCaptions();
  if (!capture) { setPhase('idle'); status('Siap mendengarkan'); return; }
  setPhase('resetting');
  status('Mengulang dari awal…');
  releaseAudio(capture);
  send(capture, {type: 'reset'});
}

async function download() {
  const button = el('download');
  const feedback = el('download-status');
  button.disabled = true;
  feedback.hidden = true;
  const text = transcript.paragraphs.length
    ? transcript.paragraphs.map(({seconds, text}) => formatTimestamp(seconds) + '  ' + text).join('\n')
    : transcript.text;
  try {
    const response = await fetch('/api/transkrip.docx', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text}),
    });
    if (!response.ok) throw new Error();
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement('a');
    link.href = url;
    link.download = 'DengerKelas-Transkrip.docx';
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  } catch (_) {
    feedback.textContent = 'Unduhan gagal. Coba lagi.';
    feedback.hidden = false;
  } finally { button.disabled = !transcript.text; }
}

el('start').onclick = () => start();
el('pause').onclick = togglePause;
el('stop').onclick = stop;
el('reset').onclick = reset;
el('replay').onclick = () => start(0);
el('long').onclick = () => start(125);
el('read').onclick = () => {
  el('reader').hidden = false;
  el('read').setAttribute('aria-expanded', 'true');
  el('reader-title').focus();
};
el('download').onclick = download;
document.querySelectorAll('[data-page-link]').forEach((link) => {
  link.onclick = (event) => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate(link.pathname);
  };
});
window.addEventListener('popstate', () => showPage(true));
window.addEventListener('pagehide', () => {
  if (!capture) return;
  closeCapture(capture);
  clearCaptions();
  setPhase('idle');
  status('Siap mendengarkan');
});

setPhase('idle');
// Keep the existing replay entry point available to local diagnostics.
if (location.pathname === '/' && new URLSearchParams(location.search).get('debug') === '1') {
  navigate('/dengarkan?debug=1', true);
} else {
  showPage(false);
}
'''


if __name__ == "__main__":
    run()
