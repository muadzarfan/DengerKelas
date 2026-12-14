const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const controller = fs.readFileSync(path.join(__dirname, '../app/client.js'), 'utf8');
const settle = () => new Promise(setImmediate);

function harness() {
  const elements = new Map(), contexts = [], sockets = [], worklets = [], tracks = [], storage = new Map();
  const location = {protocol: 'http:', host: '127.0.0.1:7860', pathname: '/', search: ''};
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, {textContent: '', disabled: false, setAttribute() {}, focus() {}});
      return elements.get(id);
    },
    querySelectorAll: () => [],
  };
  class Socket {
    static OPEN = 1;
    constructor() {
      this.readyState = 1;
      this.sent = [];
      this.bufferedAmount = 0;
      sockets.push(this);
      setImmediate(() => this.onopen?.());
    }
    send(value) { this.sent.push(typeof value === 'string' ? JSON.parse(value) : value); }
    close() { this.readyState = 3; }
  }
  class Context {
    constructor() {
      this.sampleRate = 48000;
      this.state = 'running';
      this.audioWorklet = {addModule: async () => {}};
      contexts.push(this);
    }
    async resume() { this.state = 'running'; }
    async suspend() { this.state = 'suspended'; }
    createGain() { return {gain: {value: 0}, connect() {}, disconnect() {}}; }
    createMediaStreamSource() { return {connect() {}, disconnect() {}}; }
    close() {
      this.state = 'closed';
      return this.delayClose ? new Promise((resolve) => { this.resolveClose = resolve; }) : Promise.resolve();
    }
  }
  const box = vm.createContext({
    document, location,
    history: {pushState(_state, _unused, pathname) { location.pathname = pathname; }},
    sessionStorage: {getItem: (key) => storage.get(key), setItem: (key, value) => storage.set(key, value)},
    WebSocket: Socket, AudioContext: Context,
    AudioWorkletNode: class {
      constructor() {
        this.messages = [];
        this.port = {postMessage: (value) => this.messages.push(value)};
        worklets.push(this);
      }
      connect() {}
      disconnect() {}
    },
    navigator: {mediaDevices: {async getUserMedia() {
      const track = {enabled: true, stopped: false, stop() { this.stopped = true; }};
      tracks.push(track);
      return {getTracks: () => [track]};
    }}},
    URL: {createObjectURL: () => 'blob:test', revokeObjectURL() {}}, Blob, URLSearchParams,
    setTimeout: (...args) => setTimeout(...args).unref(), clearTimeout,
    requestAnimationFrame: (callback) => setImmediate(callback), performance,
    window: {addEventListener() {}, scrollTo() {}},
  });
  vm.runInContext(controller, box);
  const el = (id) => document.getElementById('dk-' + id);
  const click = (id) => el(id).onclick();
  const navigate = (target) => vm.runInContext('navigate(' + JSON.stringify(target) + ')', box);
  const send = (data, socket = sockets.at(-1)) => socket.onmessage({data: JSON.stringify(data)});
  const packet = async (data) => { worklets.at(-1).port.onmessage({data}); await settle(); };
  async function begin(id) {
    const starting = click('start');
    await settle();
    await settle();
    assert.equal(sockets.at(-1).sent.at(-1).type, 'start');
    send({type: 'started', session: id});
    await starting;
    return sockets.at(-1);
  }
  return {box, el, click, navigate, send, packet, begin, contexts, sockets, tracks, worklets, location, storage};
}

test('home and listen routes wait for an explicit start', () => {
  const app = harness();
  assert.equal(app.el('home').hidden, false);
  assert.equal(app.el('listen').hidden, true);
  app.navigate('/dengarkan');
  assert.equal(app.el('listen').hidden, false);
  assert.equal(app.contexts.length, 0);
  assert.equal(app.sockets.length, 0);
});

test('pause and resume keep the original session and finish waits for final text', async () => {
  const app = harness();
  app.navigate('/dengarkan');
  const socket = await app.begin('session-one');
  const worklet = app.worklets[0];
  await app.click('pause');
  assert.deepEqual(worklet.messages, ['pause']);
  await app.packet({control: 'pause'});
  assert.equal(app.tracks[0].enabled, false);
  assert.equal(app.contexts[0].state, 'suspended');
  assert.equal(app.el('pause').textContent, 'Lanjutkan');
  await app.click('pause');
  assert.deepEqual(worklet.messages, ['pause', 'resume']);
  assert.equal(app.tracks[0].enabled, true);
  assert.equal(socket.sent.filter((message) => message.type === 'start').length, 1);
  app.click('stop');
  await app.packet({control: 'stop'});
  assert.equal(socket.sent.at(-1).type, 'stop');
  assert.equal(app.location.pathname, '/dengarkan');
  app.send({session: 'session-one', done: true, history: 'Halo kelas.', partial: ''});
  assert.equal(app.location.pathname, '/hasil');
  assert.equal(app.storage.get('dengerkelas.transkrip'), 'Halo kelas.');
  app.click('read');
  assert.equal(app.el('reader').hidden, false);
  assert.equal(app.el('result-text').textContent, 'Halo kelas.');
});

test('finish from pause bypasses the suspended worklet', async () => {
  const app = harness();
  app.navigate('/dengarkan');
  const socket = await app.begin('paused');
  await app.click('pause');
  await app.packet({control: 'pause'});
  app.click('stop');
  assert.equal(socket.sent.at(-1).type, 'stop');
  assert.deepEqual(app.worklets[0].messages, ['pause']);
});

test('reset from pause clears captions and waits until the server frees the session', async () => {
  const app = harness();
  app.navigate('/dengarkan');
  const socket = await app.begin('paused');
  await app.click('pause');
  await app.packet({control: 'pause'});
  app.send({session: 'paused', history: 'Kalimat lama.'});
  app.click('reset');
  assert.equal(app.tracks[0].stopped, true);
  assert.equal(app.el('history').textContent, '');
  assert.equal(app.el('start').disabled, true);
  assert.equal(socket.sent.at(-1).type, 'reset');
  app.send({session: 'paused', done: true, history: 'Teks terlambat.'});
  assert.equal(app.location.pathname, '/dengarkan');
  app.send({type: 'reset'});
  assert.equal(app.el('start').disabled, false);
  await app.begin('fresh');
  assert.equal(app.el('history').textContent, '');
});

test('a stale completion or unresolved close cannot affect the next capture', async () => {
  const app = harness();
  app.navigate('/dengarkan');
  const oldSocket = await app.begin('old');
  const oldAudio = app.contexts[0];
  oldAudio.delayClose = true;
  app.navigate('/');
  app.navigate('/dengarkan');
  const newSocket = await app.begin('new');
  app.send({session: 'old', done: true, history: 'Teks lama.'}, oldSocket);
  oldAudio.resolveClose();
  await settle();
  assert.equal(app.location.pathname, '/dengarkan');
  assert.equal(app.el('history').textContent, '');
  assert.equal(app.contexts[1].state, 'running');
  assert.equal(newSocket.readyState, 1);
});
