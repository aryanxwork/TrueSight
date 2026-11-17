import { useEffect, useRef, useState } from "react";

/** Decodes the audio in the browser and draws a peak waveform. Fails silently for unsupported codecs. */
export default function Waveform({ file, progress }: { file: File; progress: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [peaks, setPeaks] = useState<number[] | null>(null);

  useEffect(() => {
    let cancelled = false;
    setPeaks(null);
    if (file.size > 30 * 1024 * 1024) return;
    const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AC) return;
    const ctx = new AC();
    file
      .arrayBuffer()
      .then((buf) => ctx.decodeAudioData(buf))
      .then((audio) => {
        if (cancelled) return;
        const data = audio.getChannelData(0);
        const bars = 120;
        const step = Math.floor(data.length / bars) || 1;
        const out: number[] = [];
        for (let i = 0; i < bars; i++) {
          let max = 0;
          for (let j = i * step; j < Math.min(data.length, (i + 1) * step); j += 16) max = Math.max(max, Math.abs(data[j]));
          out.push(max);
        }
        const top = Math.max(...out, 0.01);
        setPeaks(out.map((v) => v / top));
      })
      .catch(() => setPeaks(null))
      .finally(() => ctx.close().catch(() => undefined));
    return () => {
      cancelled = true;
    };
  }, [file]);

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth;
    const h = c.clientHeight;
    c.width = w * dpr;
    c.height = h * dpr;
    const g = c.getContext("2d")!;
    g.scale(dpr, dpr);
    g.clearRect(0, 0, w, h);
    const data = peaks ?? Array.from({ length: 120 }, (_, i) => 0.15 + 0.1 * Math.sin(i / 3));
    const bw = w / data.length;
    data.forEach((v, i) => {
      const bh = Math.max(2, v * (h - 6));
      const played = i / data.length < progress;
      g.fillStyle = played ? "#C6F432" : peaks ? "rgba(255,255,255,0.35)" : "rgba(255,255,255,0.12)";
      const x = i * bw + bw * 0.2;
      const y = (h - bh) / 2;
      g.beginPath();
      g.roundRect?.(x, y, Math.max(1, bw * 0.6), bh, 2);
      if (!g.roundRect) g.rect(x, y, Math.max(1, bw * 0.6), bh);
      g.fill();
    });
  }, [peaks, progress]);

  return <canvas ref={canvas} className="waveform" aria-hidden />;
}
