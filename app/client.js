const el = (id) => document.getElementById('dk-' + id);
const routes = {'/': 'home', '/dengarkan': 'listen', '/hasil': 'result'};
const titles = {home: 'DengerKelas', listen: 'Dengerin kelas | DengerKelas', result: 'Transkrip kelas | DengerKelas'};
const storageKey = 'dengerkelas.transkrip';
let capture = null;
let phase = 'idle';
let page = null;
let transcript = '';

try { transcript = sessionStorage.getItem(storageKey) || ''; } catch (_) {}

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
    el('result-summary').textContent = transcript
      ? 'Baca di sini atau simpan sebagai dokumen Word.'
      : 'Belum ada transkrip untuk ditampilkan.';
    el('read').disabled = el('download').disabled = !transcript;
    el('read').setAttribute('aria-expanded', 'false');
    el('reader').hidden = true;
    el('download-status').hidden = true;
    el('result-text').textContent = transcript;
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

function finish(run) {
  transcript = el('history').textContent.trim();
  try { sessionStorage.setItem(storageKey, transcript); } catch (_) {}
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
  if (data.done) finish(run);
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
  try {
    const response = await fetch('/api/transkrip.docx', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: transcript}),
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
  } finally { button.disabled = !transcript; }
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
