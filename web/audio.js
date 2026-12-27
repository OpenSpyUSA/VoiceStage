const gain = (db) => (db <= -60 ? 0 : 10 ** (db / 20));
function wav(parts, rate) {
  const length = parts.reduce((n, p) => n + p.length, 0);
  const data = new DataView(new ArrayBuffer(44 + length * 2));
  const put = (i, n) => data.setUint32(i, n, true),
    short = (i, n) => data.setInt16(i, n, true);
  put(0, 0x46464952);
  put(4, 36 + length * 2);
  put(8, 0x45564157);
  put(12, 0x20746d66);
  put(16, 16);
  short(20, 1);
  short(22, 1);
  put(24, rate);
  put(28, 2 * rate);
  short(32, 2);
  short(34, 16);
  put(36, 0x61746164);
  put(40, 2 * length);
  let j = 44;
  for (const p of parts)
    for (let value of p) {
      short(j, Math.round(Math.min(1, Math.max(-1, value)) * 32767));
      j += 2;
    }
  return new Blob([data], { type: "audio/wav" });
}

// Mirror capture()'s 15 ms joins in a private preview with one second on
// either side. The cached original must survive retries and discards intact.
export function previewPatch(original, part, start, rate) {
  const left = Math.round(start * rate),
    right = Math.min(original.length, left + part.length);
  const first = Math.max(0, left - rate),
    last = Math.min(original.length, right + rate);
  const samples = original.slice(first, last);
  samples.set(part.subarray(0, right - left), left - first);
  const fade = Math.min(
    Math.round(rate * 0.015),
    Math.floor((right - left) / 2),
  );
  for (let i = 0; i < fade; i++) {
    const mix = Math.sin((Math.PI * 0.5 * i) / (fade - 1)) ** 2;
    if (left > 0)
      samples[left - first + i] =
        part[i] * mix + original[left + i] * (1 - mix);
    if (right < original.length)
      samples[right - first - i - 1] =
        part[right - left - i - 1] * mix + original[right - i - 1] * (1 - mix);
  }
  return { samples, offset: first / rate };
}

export class Engine {
  constructor(fetchAudio) {
    this.ctx = new AudioContext({
      sampleRate: 44100,
      latencyHint: "interactive",
    });
    this.fetchAudio = fetchAudio;
    this.cache = new Map();
    this.nodes = [];
    this.bus = this.ctx.createGain();
    this.bus.gain.value = 0.68;
    this.bus.connect(this.ctx.destination);
  }
  buffer(path) {
    if (!this.cache.has(path)) {
      const req = this.fetchAudio(path).then((b) =>
        this.ctx.decodeAudioData(b),
      );
      this.cache.set(path, req);
      req.catch(() => this.cache.delete(path));
    }
    return this.cache.get(path);
  }
  clear() {
    this.stop();
    this.cache.clear();
  }
  get time() {
    return this.ctx.currentTime - this.zero;
  }
  stop() {
    clearTimeout(this.watchdog);
    this.cancelCapture = null;
    this.interrupted = null;
    for (const node of this.nodes) {
      try {
        node.stop?.();
        node.disconnect();
      } catch {}
    }
    this.nodes = [];
    this.active = false;
    this.mix = {};
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.work = null;
  }
  halt() {
    if (!this.work) return this.stop();
    this.work.port.postMessage("end");
    this.watchdog = setTimeout(() => this.interrupted?.(), 1500);
  }
  // Review the in-memory take against the same backing without saving,
  // uploading a file or invoking the conversion model.
  async listenDraft(blob, track, start, levels, signal, done, priorTrack) {
    const ctx = this.ctx;
    await ctx.resume();
    const [music, draft, previous] = await Promise.all([
      this.buffer(track),
      blob.arrayBuffer().then((data) => ctx.decodeAudioData(data)),
      priorTrack ? this.buffer(priorTrack) : null,
    ]);
    if (signal.aborted) return;
    let vocal = draft;
    if (previous) {
      const { samples, offset } = previewPatch(
        previous.getChannelData(0),
        draft.getChannelData(0),
        start,
        ctx.sampleRate,
      );
      vocal = ctx.createBuffer(1, samples.length, ctx.sampleRate);
      vocal.copyToChannel(samples, 0);
      start = offset;
    }
    const when = ctx.currentTime + 0.05;
    const play = (buffer, offset, db) => {
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      const volume = ctx.createGain();
      volume.gain.value = gain(db);
      source.connect(volume);
      volume.connect(this.bus);
      source.start(when, offset, vocal.duration);
      signal.addEventListener(
        "abort",
        () => {
          source.stop();
          source.disconnect();
          volume.disconnect();
        },
        { once: true },
      );
      return source;
    };
    play(music, start, levels.music);
    play(vocal, 0, levels.voice).onended = () => {
      if (!signal.aborted) done();
    };
  }
  route(buffer, destination, delay = 0) {
    const node = this.ctx.createBufferSource();
    node.buffer = buffer;
    node.connect(destination);
    const left = Math.max(this.left, delay);
    if (this.end > left && buffer.duration > left - delay) {
      node.start(this.zero + left, left - delay, this.end - left);
    }
    this.nodes.push(node);
    return node;
  }
  volume(name, value) {
    const g = this.mix?.[name]?.gain;
    if (g)
      g.setTargetAtTime(
        name === "reverb" ? value : gain(value),
        this.ctx.currentTime,
        0.016,
      );
  }
  automate(edits) {
    const p = this.mix?.phrase?.gain;
    if (!p) return;
    const now = this.ctx.currentTime;
    p.cancelScheduledValues(now);
    p.setValueAtTime(1, now);
    for (const e of edits) {
      const a = this.zero + e.start + this.delay,
        b = this.zero + e.end + this.delay;
      if (!e.gain || b <= now) continue;
      p.setValueAtTime(a > now ? 1 : gain(e.gain), Math.max(now, a));
      if (a + 0.02 > now) p.linearRampToValueAtTime(gain(e.gain), a + 0.02);
      p.setValueAtTime(gain(e.gain), Math.max(now, b - 0.02));
      p.linearRampToValueAtTime(1, b);
    }
  }
  async start({
    song,
    key,
    take,
    kind,
    start,
    end,
    levels,
    edits,
    record,
    onFinish,
  }) {
    const c = this.ctx;
    await c.resume();
    this.stop();
    const track = (name) =>
      this.buffer("/api/track/" + song + "/" + name + "/" + key);
    const own = kind === "raw" || kind === "voice";
    const background =
      kind === "original" || kind === "vocal" ? kind : "backing";
    const [base, guide, singer, ir] = await Promise.all([
      track(background),
      background === "backing" && !own ? track("vocal") : null,
      own ? this.buffer("/api/take/" + song + "/" + take + "/" + kind) : null,
      own ? this.buffer("/api/room") : null,
    ]);
    if (record) {
      if (!navigator.mediaDevices?.getUserMedia || !c.audioWorklet)
        throw Error("浏览器不支持录音。请使用本机的 Safari 或 Chrome。");
      if (!this.loaded) {
        await c.audioWorklet.addModule("/capture.js");
        this.loaded = true;
      }
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
        video: false,
      });
    }
    this.end = end;
    this.left = record ? Math.max(0, start - 2.5) : start;
    this.zero =
      c.currentTime - this.left + (record ? 2.65 - (start - this.left) : 0.08);
    let master = this.bus;
    if (own) {
      master = c.createDynamicsCompressor();
      master.threshold.value = 0;
      master.knee.value = 0;
      master.ratio.value = 20;
      master.attack.value = 0.001;
      master.release.value = 0.09;
      master.connect(this.bus);
      this.nodes.push(master);
    }
    const channel = (name, dst = master) => {
      const g = c.createGain();
      g.connect(dst);
      this.nodes.push(g);
      this.mix[name] = g;
      if (name in levels)
        g.gain.value = name === "reverb" ? levels[name] : gain(levels[name]);
      return g;
    };
    const main = this.route(
      base,
      channel(background === "backing" ? "music" : "solo"),
    );
    if (guide) this.route(guide, channel("guide"));
    if (own) {
      const vocal = channel("voice"),
        room = c.createConvolver();
      this.nodes.push(room);
      room.normalize = false;
      room.buffer = ir;
      vocal.connect(room);
      room.connect(channel("reverb"));
      this.delay = levels.offset / 1000;
      this.route(singer, channel("phrase", vocal), this.delay);
      this.automate(edits);
    }
    this.active = true;
    if (!record) {
      main.onended = () => {
        if (this.active && this.nodes.includes(main)) {
          this.stop();
          onFinish();
        }
      };
      return;
    }
    const input = c.createMediaStreamSource(this.stream);
    this.analyzer = c.createAnalyser();
    this.analyzer.fftSize = 2048;
    this.signal = new Float32Array(2048);
    input.connect(this.analyzer);
    const inputTrack = this.stream.getAudioTracks()[0];
    // Shift both boundaries equally to compensate for device I/O without
    // retiming any sung notes. The mix offset is an additional manual trim.
    const latency =
      (c.baseLatency || 0) +
      (c.outputLatency || 0) +
      (inputTrack.getSettings().latency || 0);
    this.latency = Math.max(0, Math.min(0.32, latency));
    const first = Math.round((this.zero + start + this.latency) * c.sampleRate);
    this.work = new AudioWorkletNode(c, "take", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: {
        first,
        last: first + Math.round((end - start) * c.sampleRate),
      },
    });
    input.connect(this.work);
    this.work.connect(c.destination);
    this.nodes.push(input, this.analyzer, this.work);
    const parts = [];
    let done = false;
    const finish = (interrupted) => {
      if (done) return;
      done = true;
      this.stop();
      onFinish(wav(parts, c.sampleRate), interrupted);
    };
    this.interrupted = () => finish(true);
    this.cancelCapture = () => {
      done = true;
      inputTrack.onended = null;
      this.work.port.close();
      this.stop();
    };
    this.work.onprocessorerror = this.interrupted;
    this.work.port.onmessage = ({ data }) => {
      if (data === null) finish(false);
      else if (!done) parts.push(data);
    };
    inputTrack.onended = this.interrupted;
    this.watchdog = setTimeout(
      () => finish(true),
      (end - this.time + 3) * 1000,
    );
  }
  // Live guide only. After saving, the server measures pitch from the full PCM.
  pitch() {
    const x = this.signal;
    this.analyzer.getFloatTimeDomainData(x);
    let sum = 0;
    for (let j = 0; j < x.length; j++) sum += x[j] * x[j];
    this.level = Math.sqrt(sum / x.length);
    if (this.level < 0.003) return 0;
    let best = 0.76,
      loc = 0,
      prev = 0;
    const rate = this.ctx.sampleRate;
    for (let lag = Math.floor(rate / 1050); lag < rate / 72; lag++) {
      let dot = 0,
        s = 0;
      for (let j = 0; j < 1360; j += 2) {
        const a = x[j],
          b = x[j + lag];
        dot += a * b;
        s += a * a + b * b;
      }
      const v = (2 * dot) / (s + 1e-8);
      if (v > best) {
        best = v;
        loc = lag;
      }
      if (prev > 0.83 && v < prev) break;
      prev = v;
    }
    return loc ? rate / loc : 0;
  }
}
