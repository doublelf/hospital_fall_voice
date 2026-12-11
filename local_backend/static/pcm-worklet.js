/**
 * PCM 采集 worklet — 把麦克风流转成 Int16 PCM 送回主线程.
 *
 * AudioContext 用 {sampleRate: 16000} 创建时, 浏览器已把 48kHz 的麦克风
 * 自动重采样到 16kHz, 这里直接取 Float32 转 Int16 即可, 无需自己做重采样.
 */
class PcmTapProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this._frameSize = 128;
    this._buffer = new Float32Array(this._frameSize);
    this._offset = 0;
    if (options && options.processorOptions && options.processorOptions.frameSize) {
      this._frameSize = options.processorOptions.frameSize;
      this._buffer = new Float32Array(this._frameSize);
    }
    this.port.onmessage = (e) => {
      if (e.data === "stop") { this.port.postMessage({ type: "stopped" }); }
    };
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch = input[0];
    if (!ch) return true;

    for (let i = 0; i < ch.length; i++) {
      this._buffer[this._offset++] = ch[i];
      if (this._offset >= this._frameSize) {
        // Float32 [-1,1] -> Int16
        const out = new Int16Array(this._frameSize);
        for (let k = 0; k < this._frameSize; k++) {
          let s = this._buffer[k];
          if (s > 1) s = 1; else if (s < -1) s = -1;
          out[k] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        this.port.postMessage(out.buffer, [out.buffer]);
        this._offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("pcm-tap", PcmTapProcessor);
