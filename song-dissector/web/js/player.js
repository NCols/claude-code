// Web Audio player: the original mix + any number of stems, started sample-synchronously so
// solo/mute switches are instant and stems never drift. Looping uses the native loop points of
// every AudioBufferSourceNode, so loops are sample-accurate too.
export class Player {
  constructor() {
    this.ctx = null;
    this.tracks = new Map(); // id -> {name, url, color, buffer, gain, mute, solo, vol, loading}
    this.playing = false;
    this.offset = 0;       // song position when (re)started
    this.startedAt = 0;    // ctx.currentTime at (re)start
    this.loop = null;      // [a, b] seconds
    this.duration = 0;
    this.sources = [];
    this.onchange = () => {};
  }
  _ctx() {
    if (!this.ctx) { this.ctx = new (window.AudioContext || window.webkitAudioContext)(); this.master = this.ctx.createGain(); this.master.connect(this.ctx.destination); }
    return this.ctx;
  }
  add(id, name, url, { color = '#888', audible = false } = {}) {
    if (this.tracks.has(id)) return this.tracks.get(id);
    const t = { id, name, url, color, buffer: null, mute: !audible, solo: false, vol: 1, loading: null };
    this.tracks.set(id, t);
    return t;
  }
  clear() { this.stop(); this.tracks.clear(); this.duration = 0; }
  async load(id) {
    const t = this.tracks.get(id);
    if (!t || t.buffer) return t;
    if (!t.loading) {
      t.loading = (async () => {
        const ab = await (await fetch(t.url)).arrayBuffer();
        t.buffer = await this._ctx().decodeAudioData(ab);
        this.duration = Math.max(this.duration, t.buffer.duration);
        this.onchange();
      })();
    }
    await t.loading;
    return t;
  }
  audible(t) {
    const anySolo = [...this.tracks.values()].some((x) => x.solo);
    return anySolo ? t.solo : !t.mute;
  }
  _gainFor(t) { return this.audible(t) ? t.vol : 0; }
  updateGains() {
    for (const t of this.tracks.values()) if (t.gain) t.gain.gain.setTargetAtTime(this._gainFor(t), this.ctx.currentTime, 0.008);
    this.onchange();
  }
  get time() {
    if (!this.playing) return this.offset;
    let t = this.offset + (this.ctx.currentTime - this.startedAt);
    if (this.loop && t >= this.loop[1]) t = this.loop[0] + ((t - this.loop[0]) % (this.loop[1] - this.loop[0]));
    return t;
  }
  async play(from = null) {
    const ctx = this._ctx();
    if (ctx.state === 'suspended') await ctx.resume();
    if (from != null) this.offset = from;
    // make sure every audible track is decoded before starting (keeps everything in sync)
    await Promise.all([...this.tracks.values()].filter((t) => this.audible(t)).map((t) => this.load(t.id)));
    this._stopSources();
    let off = this.offset;
    if (this.loop && (off < this.loop[0] || off >= this.loop[1])) off = this.loop[0];
    const when = ctx.currentTime + 0.05;
    for (const t of this.tracks.values()) {
      if (!t.buffer) continue;
      const src = ctx.createBufferSource();
      src.buffer = t.buffer;
      if (this.loop) { src.loop = true; src.loopStart = this.loop[0]; src.loopEnd = this.loop[1]; }
      t.gain = ctx.createGain(); t.gain.gain.value = this._gainFor(t);
      src.connect(t.gain).connect(this.master);
      src.start(when, Math.min(off, t.buffer.duration - 0.001));
      this.sources.push(src);
    }
    this.offset = off; this.startedAt = when; this.playing = true;
    this.onchange();
  }
  _stopSources() { for (const s of this.sources) { try { s.stop(); } catch (e) { /* already stopped */ } } this.sources = []; }
  pause() { if (!this.playing) return; this.offset = this.time; this._stopSources(); this.playing = false; this.onchange(); }
  stop() { this._stopSources(); this.playing = false; this.offset = this.loop ? this.loop[0] : 0; this.onchange(); }
  toggle() { return this.playing ? this.pause() : this.play(); }
  seek(t) { const was = this.playing; this.offset = Math.max(0, t); if (was) this.play(); else this.onchange(); }
  setLoop(a, b) {
    this.loop = a != null && b > a ? [a, b] : null;
    if (this.playing) this.play(this.loop ? this.loop[0] : this.time); else this.onchange();
  }
  async setMute(id, v) { const t = this.tracks.get(id); t.mute = v; await this._ensure(t); this.updateGains(); }
  async setSolo(id, v) { const t = this.tracks.get(id); t.solo = v; await this._ensure(t); this.updateGains(); }
  setVol(id, v) { this.tracks.get(id).vol = v; this.updateGains(); }
  async _ensure(t) {
    // a newly-audible track that is not decoded yet: decode, then restart in sync
    if (this.audible(t) && !t.buffer) { await this.load(t.id); if (this.playing) this.play(this.time); }
  }
}
