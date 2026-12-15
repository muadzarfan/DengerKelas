"""Model lokal, pemrosesan audio, dan sesi caption."""
from collections import deque
from dataclasses import asdict, dataclass
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
import json
import os
import threading
import time
import uuid

import av
import ctranslate2
from faster_whisper import WhisperModel
import numpy as np
import psutil


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    model_path: str = "outputs/models/whisper-small-ct2"
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = 4
    beam_size: int = 1
    language: str = "id"
    task: str = "transcribe"
    initial_seconds: float = 2.5
    update_seconds: float = 1.0
    window_seconds: float = 18.0
    overlap_seconds: float = 3.0
    max_audio_seconds: float = 24.0
    max_session_seconds: float = 300.0
    energy_threshold: float = 0.003
    sample_rate: int = 16000
    stabilize_captions: bool = True

    def __post_init__(self):
        if type(self.stabilize_captions) is not bool:
            raise ValueError("stabilize_captions must be true or false")
        if not (0 < self.overlap_seconds < self.window_seconds < self.max_audio_seconds):
            raise ValueError("Require 0 < overlap < window < maximum audio storage")
        if not (0 < self.initial_seconds <= self.window_seconds and self.update_seconds > 0):
            raise ValueError("Invalid inference cadence")
        if self.sample_rate != 16000 or self.language != "id" or self.task != "transcribe":
            raise ValueError("The caption app uses 16 kHz Indonesian transcription")
        if self.max_session_seconds <= 0 or self.energy_threshold < 0:
            raise ValueError("Invalid session limit or energy threshold")

    @property
    def local_model_path(self):
        return str((ROOT / self.model_path).resolve())

    def to_dict(self):
        return asdict(self)


def load_settings(path=None):
    path = Path(path or os.environ.get("DENGERKELAS_CONFIG", ROOT / "config/config.yaml"))
    contents = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        from yaml import safe_load

        data = safe_load(contents)
    else:
        data = json.loads(contents)
    if not isinstance(data, dict):
        raise ValueError("Streaming config must contain a mapping")
    data = data.get("demo", data)
    if not isinstance(data, dict):
        raise ValueError("Demo config must contain a mapping")
    for key in ("model_path", "device", "compute_type"):
        value = os.environ.get("DENGERKELAS_" + key.upper())
        if value:
            data[key] = value
    stabilization = os.environ.get("DENGERKELAS_STABILIZE_CAPTIONS")
    if stabilization is not None:
        if stabilization not in ("0", "1"):
            raise ValueError("DENGERKELAS_STABILIZE_CAPTIONS must be 0 or 1")
        data["stabilize_captions"] = stabilization == "1"
    return Settings(**data)


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str

    @property
    def midpoint(self):
        return (self.start + self.end) / 2


class Transcript:
    """Freeze by audio-window age, not agreement or confidence.

    The active window is replaced on each decode. History uses timestamp coverage,
    never global string deduplication, so genuinely repeated words remain possible.
    """
    def __init__(self):
        self.history = []
        self.active = []
        self.boundary = 0.0

    def update(self, words, window_start):
        self.history.extend(w for w in self.active if w.midpoint < window_start)
        # The actual end of the last historical word protects a crossing word
        # against reappearance in the overlapping decode. Timestamp drift remains
        # a known limitation of this feasibility merge (not forced alignment).
        self.boundary = max(window_start, self.history[-1].end if self.history else 0)
        self.active = [w for w in words if w.midpoint >= self.boundary]

    def advance(self, boundary):
        old = [w for w in self.active if w.midpoint < boundary]
        self.history.extend(old)
        self.active = [w for w in self.active if w.midpoint >= boundary]
        self.boundary = max(boundary, self.history[-1].end if self.history else 0)

    def finish(self):
        self.history.extend(self.active)
        self.active = []

    @staticmethod
    def text(words):
        return "".join(w.text for w in words).strip()

    def snapshot(self):
        return {"history": self.text(self.history), "partial": self.text(self.active)}

    def paragraphs(self):
        """Group final words by pause or length on the recorded audio timeline."""
        paragraphs = []
        group = []

        def append_group():
            text = self.text(group)
            if text:
                seconds = max(0, int(group[0].start))
                if paragraphs:
                    seconds = max(seconds, paragraphs[-1]["seconds"])
                paragraphs.append({"seconds": seconds, "text": text})

        for word in self.history:
            if group and (word.start - group[-1].end >= 2 or word.start - group[0].start >= 20):
                append_group()
                group = []
            if word.text.strip() or group:
                group.append(word)
        append_group()
        return paragraphs


class AgreementTranscript(Transcript):
    """Lock the shared prefix of successive decodes, with timestamp checks."""

    timestamp_tolerance = 0.25

    @classmethod
    def agrees(cls, first, second):
        return (first.text.strip() == second.text.strip()
                and abs(first.midpoint - second.midpoint) <= cls.timestamp_tolerance)

    def update(self, words, window_start):
        previous = self.active
        super().update(words, window_start)
        # A timestamp shift can put the last locked word just beyond the cutoff.
        # Require time overlap so a later repetition can still appear in full.
        if self.history and self.active:
            last, first = self.history[-1], self.active[0]
            if first.start < last.end and self.agrees(last, first):
                self.active = self.active[1:]

        previous = (word for word in previous if word.midpoint >= window_start)
        count = 0
        for first, second in zip(previous, self.active):
            if not self.agrees(first, second):
                break
            count += 1

        if count:
            self.history.extend(self.active[:count])
            self.active = self.active[count:]
            self.boundary = max(self.boundary, self.history[-1].end)


def normalize_mono(samples):
    x = np.asarray(samples)
    if x.ndim not in (1, 2) or (x.ndim == 2 and not 1 <= x.shape[1] <= 8):
        raise ValueError("Audio must have shape (samples,) or (samples, channels<=8)")
    if x.dtype.kind in "iu":
        info = np.iinfo(x.dtype)
        center = (info.max + 1) / 2 if x.dtype.kind == "u" else 0
        scale = (info.max + 1) / 2 if x.dtype.kind == "u" else max(abs(info.min), info.max)
        x = (x.astype(np.float32) - center) / scale
    elif x.dtype.kind == "f":
        x = x.astype(np.float32)
    else:
        raise ValueError("Unsupported audio sample representation")
    if not np.isfinite(x).all() or (x.size and np.max(np.abs(x)) > 1.001):
        raise ValueError("Audio contains nonfinite or out-of-range samples")
    if x.ndim == 2:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32)


class StreamResampler:
    def __init__(self, sample_rate):
        if not 8000 <= sample_rate <= 192000:
            raise ValueError("Unsupported input sample rate")
        self.input_rate = int(sample_rate)
        self.input_samples = 0
        self.output_samples = 0
        self.closed = False
        self.resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)

    def _collect(self, frames):
        parts = [frame.to_ndarray().reshape(-1) for frame in frames]
        result = np.concatenate(parts) if parts else np.empty(0, np.float32)
        self.output_samples += len(result)
        return result.astype(np.float32, copy=False)

    def push(self, samples):
        if self.closed:
            raise ValueError("Resampler is already closed")
        x = normalize_mono(samples)
        if not len(x):
            return x
        frame = av.AudioFrame.from_ndarray(x[None, :], format="fltp", layout="mono")
        frame.sample_rate = self.input_rate
        frame.pts = self.input_samples
        frame.time_base = Fraction(1, self.input_rate)
        self.input_samples += len(x)
        return self._collect(self.resampler.resample(frame))

    def flush(self):
        if self.closed:
            return np.empty(0, np.float32)
        self.closed = True
        return self._collect(self.resampler.resample(None))


class LocalWhisper:
    def __init__(self, settings):
        self.settings = settings
        path = Path(settings.local_model_path)
        for name in ("model.bin", "config.json", "tokenizer.json"):
            if not (path / name).is_file():
                raise FileNotFoundError(f"Missing local model file {name} in {path}")
        if not any((path / name).is_file() for name in ("vocabulary.json", "vocabulary.txt")):
            raise FileNotFoundError(f"Missing vocabulary.json or vocabulary.txt in {path}")
        self.model = WhisperModel(
            str(path), device=settings.device, compute_type=settings.compute_type,
            cpu_threads=settings.cpu_threads, num_workers=1, local_files_only=True,
        )

    def decode(self, audio, offset):
        segments, _ = self.model.transcribe(
            audio, language=self.settings.language, task=self.settings.task,
            beam_size=self.settings.beam_size, best_of=1, temperature=0,
            word_timestamps=True, condition_on_previous_text=False,
            vad_filter=False, no_speech_threshold=0.6,
        )
        # Iterating the generator is part of inference and must be timed.
        return [Word(offset + word.start, offset + word.end, word.word)
                for segment in segments for word in (segment.words or [])]

    def metadata(self):
        return {"faster_whisper": version("faster-whisper"),
                "ctranslate2": version("ctranslate2"),
                "cuda_devices": ctranslate2.get_cuda_device_count(),
                "model_path": self.settings.local_model_path,
                "device": self.settings.device, "compute_type": self.settings.compute_type,
                "stabilize_captions": self.settings.stabilize_captions}


class Session:
    def __init__(self, backend, settings, input_rate, log_dir=None, source="microphone", *, persist_log=True):
        self.id = uuid.uuid4().hex
        self.settings, self.backend = settings, backend
        self.resampler = StreamResampler(input_rate)
        self.condition = threading.Condition(threading.RLock())
        self.log_lock = threading.Lock()
        self.parts = deque()
        self.base = self.total = self.cursor = self.decoded = 0
        self.max_buffer = 0
        self.transcript = AgreementTranscript() if settings.stabilize_captions else Transcript()
        self.capturing, self.processing = True, False
        self.stop_requested = self.cancelled = self.done = False
        self.error = None
        self.started = time.perf_counter()
        self.first_voice = self.first_text = None
        self.decode_total = 0.0
        self.update_id = 0
        self.last_decode_seconds = None
        self.events = deque(maxlen=2000)
        self.process = psutil.Process()
        self.log_dir = Path(log_dir or ROOT / "outputs/logs/streaming")
        self.log_path = self.log_dir / f"{self.id}.jsonl"
        self.log_handle = None
        if persist_log:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.log_handle = self.log_path.open("w", encoding="utf-8", buffering=1)
        self.log("session_start", source=source, input_rate=input_rate, config=settings.to_dict())
        self.worker = threading.Thread(target=self._run, name="DengerKelas-ASR", daemon=True)
        self.worker.start()

    def log(self, event, **values):
        row = {"event": event, "session": self.id, "t": time.perf_counter() - self.started, **values}
        with self.log_lock:
            self.events.append(row)
            if self.log_handle is not None and not self.log_handle.closed:
                self.log_handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def push(self, samples):
        with self.condition:
            if not self.capturing or self.done:
                raise RuntimeError(self.error or "Session is not capturing audio")
            x = self.resampler.push(samples)
            self._append(x)
            self.log("chunk_arrival", input_samples=len(samples), output_samples=len(x),
                     audio_end=self.total / 16000, buffered_samples=self.total - self.base)
            self.condition.notify_all()

    def _append(self, x):
        if not len(x):
            return
        if self.total + len(x) > int(self.settings.max_session_seconds * 16000):
            raise RuntimeError("Session limit reached. Stop and reset before a new session.")
        if self.total - self.base + len(x) > int(self.settings.max_audio_seconds * 16000):
            raise RuntimeError("Audio buffer is full: recognition cannot keep up. No speech was silently discarded. Stop and review the log.")
        self.parts.append(x.copy())
        self.total += len(x)
        self.max_buffer = max(self.max_buffer, self.total - self.base)
        rms = float(np.sqrt(np.mean(x * x)))
        if self.first_voice is None and rms >= self.settings.energy_threshold:
            self.first_voice = time.perf_counter() - self.started
            self.log("first_energy_onset", rms=rms, note="RMS heuristic, not trained VAD")

    def stop(self):
        with self.condition:
            if not self.stop_requested and not self.done:
                self._append(self.resampler.flush())
                self.capturing = False
                self.stop_requested = True
                self.log("stop_received", audio_end=self.total / 16000)
                self.condition.notify_all()

    def fail(self, message):
        with self.condition:
            self.error = str(message)
            self.capturing = False
            self.cancelled = True
            self.log("error", message=self.error)
            self.condition.notify_all()

    def close(self, cancel=False, timeout=30):
        if cancel:
            with self.condition:
                self.capturing = False
                self.cancelled = True
                self.log("cancel_requested")
                self.condition.notify_all()
        else:
            self.stop()
        self.worker.join(timeout)
        if self.worker.is_alive():
            raise RuntimeError("Previous decoder is still finishing; wait before starting a new session")
        with self.log_lock:
            if self.log_handle is not None:
                self.log_handle.close()

    def _trim(self, new_base):
        remove = new_base - self.base
        while remove > 0 and self.parts:
            part = self.parts.popleft()
            if len(part) > remove:
                self.parts.appendleft(part[remove:].copy())
                remove = 0
            else:
                remove -= len(part)
        self.base = new_base

    def _run(self):
        try:
            while True:
                with self.condition:
                    if self.cancelled:
                        break
                    pending = self.total - self.decoded
                    minimum = self.settings.initial_seconds if self.decoded == 0 else self.settings.update_seconds
                    ready = pending >= int(minimum * 16000)
                    if self.stop_requested and pending <= 0:
                        self.transcript.finish()
                        break
                    if not ready and not self.stop_requested:
                        self.condition.wait(0.1)
                        continue
                    start = self.cursor
                    end = min(self.total, start + int(self.settings.window_seconds * 16000))
                    if end <= start:
                        break
                    audio = np.concatenate(list(self.parts))[:end - self.base].copy()
                    if start != self.base:
                        raise RuntimeError("Audio timeline invariant failed")
                    final = self.stop_requested and end == self.total
                    self.processing = True
                    self.log("inference_start", audio_start=start / 16000, audio_end=end / 16000, final=final)
                begin = time.perf_counter()
                energy = float(np.sqrt(np.mean(audio * audio)))
                words = self.backend.decode(audio, start / 16000) if energy >= self.settings.energy_threshold else None
                elapsed = time.perf_counter() - begin
                with self.condition:
                    if self.cancelled:
                        break
                    self.processing = False
                    self.decoded = end
                    self.decode_total += elapsed
                    self.last_decode_seconds = elapsed
                    self.log("inference_finish", duration=elapsed, audio_start=start / 16000,
                             audio_end=end / 16000, lag=(self.total - end) / 16000,
                             rms=energy, gated=words is None, rss=self.process.memory_info().rss)
                    if words is not None:
                        self.transcript.update(words, start / 16000)
                    if end - start >= int(self.settings.window_seconds * 16000):
                        self.cursor = end - int(self.settings.overlap_seconds * 16000)
                        self.transcript.advance(self.cursor / 16000)
                        self._trim(self.cursor)
                        self.log("buffer_rollover", new_start=self.cursor / 16000, audio_end=self.total / 16000)
                    self.update_id += 1
                    text = self.transcript.snapshot()
                    if self.first_text is None and (text["history"] or text["partial"]):
                        self.first_text = time.perf_counter() - self.started
                    self.log("transcript_emitted", update_id=self.update_id, **text)
                    if final:
                        self.transcript.finish()
                        self.log("final_flush", audio_end=end / 16000)
                        break
        except Exception as exc:
            self.error = f"Local recognition failed: {exc}"
            self.log("error", message=self.error)
        finally:
            with self.condition:
                self.done, self.processing, self.capturing = True, False, False
                self.log("session_finished", audio_seconds=self.total / 16000,
                         decode_seconds=self.decode_total, max_buffer_samples=self.max_buffer,
                         error=self.error, cancelled=self.cancelled)
                self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            if self.error:
                status = "Error: " + self.error
            elif self.done:
                status = "Sesi berhenti"
            elif self.stop_requested:
                status = "Menyelesaikan audio terakhir"
            elif self.processing:
                status = "Audio masuk · model sedang memproses"
            elif self.decoded == 0:
                status = "Audio masuk · menunggu cukup audio"
            else:
                status = "Audio masuk · menunggu pembaruan berikutnya"
            return {"session": self.id, "status": status, "capturing": self.capturing,
                    "processing": self.processing, "done": self.done, "error": self.error,
                    "update_id": self.update_id, "audio_seconds": self.total / 16000,
                    "lag_seconds": (self.total - self.decoded) / 16000,
                    "processing_seconds": self.last_decode_seconds,
                    "buffer_seconds": (self.total - self.base) / 16000,
                    **({"paragraphs": self.transcript.paragraphs()} if self.done and not self.error else {}),
                    **self.transcript.snapshot()}
