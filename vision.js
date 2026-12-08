// vision.js — pure, testable helpers for browser-ai-vision.
// No DOM / no network / no model dependency here: everything in this
// file is unit-testable with node:test.

export const MODEL_ID = 'Xenova/resnet-50';
export const MODEL_SIZE_MB = 26; // quantized (q8) weights, approx.
export const TOP_K = 5;

/** Return the top-k predictions sorted by score descending. */
export function topK(predictions, k = TOP_K) {
  if (!Array.isArray(predictions)) return [];
  const valid = predictions.filter(
    (p) => p && typeof p.label === 'string' && typeof p.score === 'number' && Number.isFinite(p.score),
  );
  valid.sort((a, b) => b.score - a.score);
  return valid.slice(0, Math.max(0, k));
}

/** 0.8732 -> "87.3%". */
export function formatPercent(score) {
  if (typeof score !== 'number' || !Number.isFinite(score)) return '—';
  return `${(Math.max(0, Math.min(1, score)) * 100).toFixed(1)}%`;
}

/** Width (0-100) for a confidence bar. */
export function barWidth(score) {
  if (typeof score !== 'number' || !Number.isFinite(score)) return 0;
  return Math.round(Math.max(0, Math.min(1, score)) * 100);
}

/** Human-readable latency, e.g. 142 -> "142 ms", 1830 -> "1.83 s". */
export function formatLatency(ms) {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms < 0) return '—';
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

/** Download progress (0..1) -> "Loading model… 42%". */
export function progressText(progress) {
  if (typeof progress !== 'number' || !Number.isFinite(progress)) return 'Loading model…';
  const pct = Math.round(Math.max(0, Math.min(1, progress)) * 100);
  return `Loading model… ${pct}%`;
}

/** True when the value looks like an image File/Blob. */
export function isImageFile(file) {
  return Boolean(file && typeof file.type === 'string' && file.type.startsWith('image/'));
}

/** Hue (0-360) -> coarse color name used by the offline fallback. */
export function hueToColorName(hue) {
  if (typeof hue !== 'number' || !Number.isFinite(hue)) return 'unknown';
  const h = ((hue % 360) + 360) % 360;
  if (h < 15 || h >= 345) return 'red';
  if (h < 45) return 'orange';
  if (h < 70) return 'yellow';
  if (h < 160) return 'green';
  if (h < 200) return 'cyan';
  if (h < 260) return 'blue';
  if (h < 300) return 'purple';
  return 'pink';
}

/**
 * Offline fallback classifier (heuristic, NOT a neural model).
 * Input: average hue/saturation/value of the image (0..1 saturation/value).
 * Returns top-3 guesses with modest confidences, clearly labelled heuristic.
 * Used only when the real model cannot be downloaded (offline / CDN blocked).
 */
export function heuristicGuess({ hue, saturation, value }) {
  const color = hueToColorName(hue);
  const table = {
    red: [
      ['apple', 0.58],
      ['strawberry', 0.22],
      ['pomegranate', 0.09],
    ],
    orange: [
      ['orange', 0.61],
      ['peach', 0.19],
      ['apricot', 0.08],
    ],
    yellow: [
      ['banana', 0.55],
      ['lemon', 0.24],
      ['pineapple', 0.1],
    ],
    green: [
      ['Granny Smith apple', 0.52],
      ['lime', 0.26],
      ['cucumber', 0.11],
    ],
    cyan: [
      ['jellyfish', 0.4],
      ['swimming pool', 0.25],
      ['ocean', 0.15],
    ],
    blue: [
      ['blueberry', 0.45],
      ['ocean', 0.28],
      ['sky', 0.14],
    ],
    purple: [
      ['eggplant', 0.5],
      ['grape', 0.27],
      ['plum', 0.12],
    ],
    pink: [
      ['strawberry', 0.46],
      ['rose', 0.26],
      ['flamingo', 0.12],
    ],
    unknown: [
      ['unknown object', 0.3],
      ['background', 0.2],
      ['texture', 0.1],
    ],
  };
  let guesses = table[color] || table.unknown;
  // Very desaturated images are probably not fruit at all.
  if (typeof saturation === 'number' && saturation < 0.15) {
    guesses = [
      ['grayscale object', 0.42],
      ['rock', 0.2],
      ['paper', 0.12],
    ];
  } else if (typeof value === 'number' && value < 0.12) {
    guesses = [
      ['dark object', 0.4],
      ['shadow', 0.22],
      ['night scene', 0.13],
    ];
  }
  return guesses.map(([label, score]) => ({ label, score, heuristic: true }));
}

/**
 * Draw the built-in sample image (a red apple) onto a 2D canvas context.
 * The drawing is procedural, so the demo needs no external asset.
 * `ctx` only needs the subset of CanvasRenderingContext2D used below,
 * which makes this function testable with a stub context.
 */
export function drawSampleApple(ctx, w = 224, h = 224) {
  // Background
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, w, h);

  // Soft shadow under the apple
  ctx.fillStyle = 'rgba(0,0,0,0.12)';
  ctx.beginPath();
  ctx.ellipse(w / 2, h * 0.86, w * 0.26, h * 0.05, 0, 0, Math.PI * 2);
  ctx.fill();

  // Apple body (radial shading via two circles: base + highlight)
  ctx.fillStyle = '#d92027';
  ctx.beginPath();
  ctx.arc(w / 2, h * 0.52, w * 0.3, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#ef5350';
  ctx.beginPath();
  ctx.arc(w * 0.42, h * 0.42, w * 0.13, 0, Math.PI * 2);
  ctx.fill();

  // Stem
  ctx.strokeStyle = '#6d4c41';
  ctx.lineWidth = Math.max(2, w * 0.02);
  ctx.beginPath();
  ctx.moveTo(w / 2, h * 0.24);
  ctx.quadraticCurveTo(w * 0.52, h * 0.16, w * 0.56, h * 0.1);
  ctx.stroke();

  // Leaf
  ctx.fillStyle = '#43a047';
  ctx.beginPath();
  ctx.ellipse(w * 0.62, h * 0.17, w * 0.11, h * 0.045, -0.5, 0, Math.PI * 2);
  ctx.fill();

  return { width: w, height: h, subject: 'apple' };
}

/** Average RGB of ImageData-like {data, width, height} -> {r,g,b}. */
export function averageColor(imageData) {
  const data = imageData && imageData.data;
  if (!data || data.length < 4) return { r: 0, g: 0, b: 0 };
  let r = 0;
  let g = 0;
  let b = 0;
  const n = Math.floor(data.length / 4);
  // Sample at most ~4096 pixels for speed.
  const step = Math.max(1, Math.floor(n / 4096));
  let count = 0;
  for (let i = 0; i < n; i += step) {
    r += data[i * 4];
    g += data[i * 4 + 1];
    b += data[i * 4 + 2];
    count += 1;
  }
  return {
    r: Math.round(r / count),
    g: Math.round(g / count),
    b: Math.round(b / count),
  };
}

/** RGB (0-255) -> HSV hue (0-360), saturation/value (0-1). */
export function rgbToHsv(r, g, b) {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;
  let hue = 0;
  if (d !== 0) {
    if (max === rn) hue = ((gn - bn) / d) % 6;
    else if (max === gn) hue = (bn - rn) / d + 2;
    else hue = (rn - gn) / d + 4;
    hue *= 60;
    if (hue < 0) hue += 360;
  }
  const saturation = max === 0 ? 0 : d / max;
  return { hue, saturation, value: max };
}

/**
 * Built-in sample image: a photorealistic red apple (224x224 JPEG,
 * embedded so the demo needs no external asset). Source: AI-generated
 * photo, downscaled with ffmpeg. The earlier procedural cartoon apple
 * was classified as "computer mouse" by ResNet-50, so the sample is now
 * a real photo; drawSampleApple() remains as the offline fallback.
 */
export const SAMPLE_APPLE_DATA_URL = 'data:image/jpeg;base64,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';
