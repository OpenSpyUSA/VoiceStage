// AudioContext frame numbers are shared by the accompaniment and the input.
class Take extends AudioWorkletProcessor {
  constructor({ processorOptions: { first, last } }) {
    super();
    this.first = first;
    this.last = last;
    this.pos = 0;
    this.samples = new Float32Array(4096);
    this.port.onmessage = () => this.finish();
  }
  flush() {
    if (!this.pos) return;
    const chunk = this.samples.slice(0, this.pos);
    this.port.postMessage(chunk, [chunk.buffer]);
    this.pos = 0;
  }
  finish() {
    if (this.done) return;
    this.flush();
    this.done = true;
    this.port.postMessage(null);
  }
  process(inputs, outputs) {
    if (this.done) return false;
    const block = inputs[0][0],
      n = outputs[0][0].length;
    for (
      let i = Math.max(0, this.first - currentFrame);
      i < Math.min(n, this.last - currentFrame);
      i++
    ) {
      this.samples[this.pos++] = block?.[i] || 0;
      if (this.pos === this.samples.length) this.flush();
    }
    if (currentFrame + n >= this.last) this.finish();
    return !this.done;
  }
}
registerProcessor("take", Take);
