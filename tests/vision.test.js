import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  MODEL_ID,
  SAMPLE_APPLE_DATA_URL,
  averageColor,
  barWidth,
  drawSampleApple,
  formatLatency,
  formatPercent,
  heuristicGuess,
  hueToColorName,
  isImageFile,
  progressText,
  rgbToHsv,
  topK,
} from '../vision.js';

test('topK sorts by score and limits to k', () => {
  const out = topK(
    [
      { label: 'a', score: 0.1 },
      { label: 'b', score: 0.9 },
      { label: 'c', score: 0.5 },
    ],
    2,
  );
  assert.deepEqual(out.map((p) => p.label), ['b', 'c']);
});

test('topK drops invalid entries and non-arrays', () => {
  assert.deepEqual(topK(null), []);
  assert.deepEqual(topK([{ label: 'a' }, { label: 'b', score: 0.2 }]), [
    { label: 'b', score: 0.2 },
  ]);
  assert.equal(topK([{ label: 'a', score: 0.5 }], 0).length, 0);
});

test('formatPercent formats and clamps', () => {
  assert.equal(formatPercent(0.8732), '87.3%');
  assert.equal(formatPercent(0), '0.0%');
  assert.equal(formatPercent(1), '100.0%');
  assert.equal(formatPercent(2), '100.0%');
  assert.equal(formatPercent('x'), '—');
});

test('barWidth returns 0..100', () => {
  assert.equal(barWidth(0.8732), 87);
  assert.equal(barWidth(-1), 0);
  assert.equal(barWidth(2), 100);
  assert.equal(barWidth(NaN), 0);
});

test('formatLatency switches ms/s at 1000', () => {
  assert.equal(formatLatency(142), '142 ms');
  assert.equal(formatLatency(1830), '1.83 s');
  assert.equal(formatLatency(-5), '—');
  assert.equal(formatLatency(undefined), '—');
});

test('progressText shows percent', () => {
  assert.equal(progressText(0.42), 'Loading model… 42%');
  assert.equal(progressText(1), 'Loading model… 100%');
  assert.equal(progressText(undefined), 'Loading model…');
});

test('isImageFile checks MIME type', () => {
  assert.equal(isImageFile({ type: 'image/png' }), true);
  assert.equal(isImageFile({ type: 'image/jpeg' }), true);
  assert.equal(isImageFile({ type: 'text/plain' }), false);
  assert.equal(isImageFile(null), false);
});

test('hueToColorName covers the wheel', () => {
  assert.equal(hueToColorName(0), 'red');
  assert.equal(hueToColorName(30), 'orange');
  assert.equal(hueToColorName(55), 'yellow');
  assert.equal(hueToColorName(120), 'green');
  assert.equal(hueToColorName(180), 'cyan');
  assert.equal(hueToColorName(220), 'blue');
  assert.equal(hueToColorName(280), 'purple');
  assert.equal(hueToColorName(330), 'pink');
  assert.equal(hueToColorName(359), 'red');
  assert.equal(hueToColorName(NaN), 'unknown');
});

test('heuristicGuess returns red->apple for a red image', () => {
  const out = heuristicGuess({ hue: 5, saturation: 0.8, value: 0.8 });
  assert.equal(out[0].label, 'apple');
  assert.equal(out.length, 3);
  assert.equal(out.every((p) => p.heuristic === true), true);
});

test('heuristicGuess handles desaturated and dark images', () => {
  assert.equal(heuristicGuess({ hue: 5, saturation: 0.05, value: 0.8 })[0].label, 'grayscale object');
  assert.equal(heuristicGuess({ hue: 200, saturation: 0.8, value: 0.05 })[0].label, 'dark object');
});

test('rgbToHsv converts primary colors', () => {
  assert.deepEqual(rgbToHsv(255, 0, 0), { hue: 0, saturation: 1, value: 1 });
  const green = rgbToHsv(0, 255, 0);
  assert.equal(Math.round(green.hue), 120);
  assert.equal(green.saturation, 1);
  const gray = rgbToHsv(128, 128, 128);
  assert.equal(gray.saturation, 0);
  assert.ok(Math.abs(gray.value - 128 / 255) < 1e-9);
});

test('averageColor averages sampled pixels', () => {
  const imageData = {
    data: new Uint8ClampedArray([255, 0, 0, 255, 0, 0, 255, 255]),
    width: 2,
    height: 1,
  };
  assert.deepEqual(averageColor(imageData), { r: 128, g: 0, b: 128 });
  assert.deepEqual(averageColor(null), { r: 0, g: 0, b: 0 });
});

test('drawSampleApple paints with a stub context', () => {
  const calls = [];
  const ctx = new Proxy(
    {},
    {
      get(_t, prop) {
        if (prop === 'ellipse' || prop === 'arc' || prop === 'fillRect' || prop === 'fill' || prop === 'stroke' || prop === 'beginPath' || prop === 'moveTo' || prop === 'quadraticCurveTo') {
          return (...args) => calls.push(prop);
        }
        return undefined;
      },
      set(_t, prop, value) {
        calls.push(`set:${String(prop)}=${value}`);
        return true;
      },
    },
  );
  const info = drawSampleApple(ctx, 224, 224);
  assert.equal(info.subject, 'apple');
  assert.equal(info.width, 224);
  assert.ok(calls.includes('arc'), 'apple body should be drawn with arc');
  assert.ok(calls.some((c) => c.startsWith('set:fillStyle=#d92027')), 'apple body should be red');
});

test('MODEL_ID is the expected quantized ResNet-50', () => {
  assert.equal(MODEL_ID, 'Xenova/resnet-50');
});

test('SAMPLE_APPLE_DATA_URL is an embedded 224x224 JPEG', () => {
  assert.ok(SAMPLE_APPLE_DATA_URL.startsWith('data:image/jpeg;base64,'));
  const buf = Buffer.from(SAMPLE_APPLE_DATA_URL.split(',')[1], 'base64');
  // JPEG magic bytes FF D8 FF
  assert.equal(buf[0], 0xff);
  assert.equal(buf[1], 0xd8);
  assert.equal(buf[2], 0xff);
  assert.ok(buf.length > 1000, 'sample image should not be trivially small');
});
