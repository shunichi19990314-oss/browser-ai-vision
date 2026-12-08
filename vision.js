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
