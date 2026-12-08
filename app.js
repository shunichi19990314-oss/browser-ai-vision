// app.js — UI wiring for browser-ai-vision.
// The model is loaded lazily from the jsDelivr CDN (@xenova/transformers).
// If the CDN/model is unreachable, the page falls back to a clearly
// labelled offline color heuristic so the demo never goes blank.
import {
  MODEL_ID,
  MODEL_SIZE_MB,
  SAMPLE_APPLE_DATA_URL,
  TOP_K,
  averageColor,
  barWidth,
  drawSampleApple,
  formatLatency,
  formatPercent,
  heuristicGuess,
  isImageFile,
  progressText,
  rgbToHsv,
  topK,
} from './vision.js?v=3';

const TRANSFORMERS_URL =
  'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2';

const I18N = {
  en: {
    title: 'Browser AI Vision',
    subtitle:
      'On-device image classification — a real ResNet-50 neural network running in your browser. No server, no upload.',
    modelHeading: 'Neural model',
    modelDesc: `ResNet-50 (ImageNet, 1,000 classes), quantized to ~${MODEL_SIZE_MB} MB, executed with ONNX Runtime Web (WebAssembly) inside this page.`,
    loadModel: 'Load model',
    imageHeading: 'Image',
    sample: 'Use sample apple',
    upload: 'Upload image',
    camera: 'Use camera',
    snap: 'Take snapshot',
    privacy: 'Your image never leaves this device. Classification runs locally in WebAssembly.',
    resultHeading: 'Prediction',
    classify: 'Classify image',
    resultHint: 'Load the model first, then classify the sample image or your own photo.',
    howHeading: 'How it works',
    step1: `The quantized ResNet-50 weights (~${MODEL_SIZE_MB} MB) are downloaded once from the Hugging Face CDN and cached in your browser.`,
    step2: 'Transformers.js runs the model with ONNX Runtime Web — pure WebAssembly, no native install, no server round-trip.',
    step3: 'The image is resized to 224×224 and classified into one of 1,000 ImageNet categories. Top-5 predictions are shown with confidence.',
    step4: 'If the model cannot be downloaded (offline / CDN blocked), an offline color heuristic takes over so the page still works — clearly labelled as a heuristic, not the neural model.',
    note: 'Note: the first load downloads ~26 MB. On a slow connection this can take a while; progress is shown above.',
  },
  ja: {
    title: 'ブラウザAIビジョン',
    subtitle: 'オンデバイス画像認識 — ResNet-50 ニューラルネットがブラウザ内で動きます。サーバ不要・アップロードなし。',
    modelHeading: 'ニューラルモデル',
    modelDesc: `ResNet-50（ImageNet・1,000クラス）を量子化（約${MODEL_SIZE_MB}MB）し、ONNX Runtime Web（WebAssembly）でこのページ内で実行します。`,
    loadModel: 'モデルを読み込む',
    imageHeading: '画像',
    sample: 'サンプルのリンゴを使う',
    upload: '画像をアップロード',
    camera: 'カメラを使う',
    snap: '撮影する',
    privacy: '画像がこのデバイスの外に出ることはありません。分類はWebAssemblyでローカルに実行されます。',
    resultHeading: '予測結果',
    classify: '画像を分類する',
    resultHint: 'まずモデルを読み込み、サンプル画像または自分の写真を分類してください。',
    howHeading: '仕組み',
    step1: `量子化されたResNet-50の重み（約${MODEL_SIZE_MB}MB）をHugging Face CDNから一度だけダウンロードし、ブラウザにキャッシュします。`,
    step2: 'Transformers.js が ONNX Runtime Web でモデルを実行します。純粋なWebAssemblyで、ネイティブのインストールもサーバへの往復も不要です。',
    step3: '画像を224×224にリサイズし、1,000のImageNetカテゴリに分類します。上位5件を信頼度付きで表示します。',
    step4: 'モデルをダウンロードできない場合（オフライン／CDNブロック時）は、オフラインの色ヒューリスティックに切り替わります。ニューラルモデルではないことが明示されます。',
    note: '注意：初回読み込みで約26MBをダウンロードします。低速回線では時間がかかる場合があります。進捗は上に表示されます。',
  },
};

let lang = 'en';
let classifier = null;
let RawImageCtor = null;
let modelFailed = false;
let cameraStream = null;

const $ = (id) => document.getElementById(id);
const els = {
  loadModelBtn: $('loadModelBtn'),
  modelStatus: $('modelStatus'),
  progressWrap: $('progressWrap'),
  progressBar: $('progressBar'),
  modelError: $('modelError'),
  preview: $('preview'),
  camera: $('camera'),
  sampleBtn: $('sampleBtn'),
  uploadInput: $('uploadInput'),
  cameraBtn: $('cameraBtn'),
  snapBtn: $('snapBtn'),
  classifyBtn: $('classifyBtn'),
  latency: $('latency'),
  resultHint: $('resultHint'),
  results: $('results'),
  fallbackNote: $('fallbackNote'),
  langToggle: $('langToggle'),
};

function t(key) {
  return (I18N[lang] && I18N[lang][key]) || I18N.en[key] || key;
}

function applyLang() {
  document.documentElement.lang = lang === 'ja' ? 'ja' : 'en';
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  els.langToggle.textContent = lang === 'ja' ? 'English' : '日本語';
  if (classifier) {
    setStatus(
      lang === 'ja'
        ? `モデル読み込み完了（${MODEL_ID}・量子化）`
        : `Model ready (${MODEL_ID}, quantized)`,
    );
  } else if (modelFailed) {
    setStatus(
      lang === 'ja'
        ? 'モデルを読み込めませんでした — オフライン分類に切り替えます'
        : 'Model could not be loaded — switching to offline classification',
    );
  }
  if (modelFailed) showFallbackNote();
}

function setStatus(text) {
  els.modelStatus.textContent = text;
}

function showProgress(show, pct = 0) {
  els.progressWrap.classList.toggle('hidden', !show);
  els.progressWrap.setAttribute('aria-hidden', String(!show));
  els.progressBar.style.width = `${Math.round(pct * 100)}%`;
}

function showFallbackNote() {
  els.fallbackNote.classList.remove('hidden');
  els.fallbackNote.textContent =
    lang === 'ja'
      ? '注意：ニューラルモデルを読み込めなかったため、オフラインの色ヒューリスティックで分類しています（参考程度の結果です）。'
      : 'Note: the neural model could not be loaded, so results below come from an offline color heuristic (indicative only).';
}

function renderResults(predictions) {
  els.results.innerHTML = '';
  els.resultHint.classList.add('hidden');
  for (const p of topK(predictions, TOP_K)) {
    const li = document.createElement('li');
    li.className = 'result-row';
    const name = document.createElement('span');
    name.className = 'result-label';
    name.textContent = p.label;
    const bar = document.createElement('span');
    bar.className = 'result-bar';
    const fill = document.createElement('span');
    fill.className = 'result-fill';
    fill.style.width = `${barWidth(p.score)}%`;
    bar.appendChild(fill);
    const score = document.createElement('span');
    score.className = 'result-score';
    score.textContent = formatPercent(p.score);
    if (p.heuristic) {
      const tag = document.createElement('span');
      tag.className = 'heuristic-tag';
      tag.textContent = lang === 'ja' ? 'ヒューリスティック' : 'heuristic';
      li.append(name, tag, bar, score);
    } else {
      li.append(name, bar, score);
    }
    els.results.appendChild(li);
  }
}

function currentImageData() {
  const ctx = els.preview.getContext('2d');
  return ctx.getImageData(0, 0, els.preview.width, els.preview.height);
}

function classifyHeuristic() {
  const avg = averageColor(currentImageData());
  const { hue, saturation, value } = rgbToHsv(avg.r, avg.g, avg.b);
  return heuristicGuess({ hue, saturation, value });
}

async function classify() {
  els.classifyBtn.disabled = true;
  els.latency.textContent = '';
  try {
    if (classifier) {
      const started = performance.now();
      // Build a RawImage from the canvas pixels directly. transformers.js
      // v2's RawImage.read() only accepts RawImage|string|URL — a canvas
      // element throws "Unsupported input type: object", and a data URL
      // goes through the Hub's getFile() which is not meant for data URLs.
      // Passing a RawImage instance makes read() return it as-is.
      const imageData = currentImageData();
      const raw = new RawImageCtor(
        imageData.data,
        imageData.width,
        imageData.height,
        4,
      );
      const output = await classifier(raw, { topk: TOP_K });
      els.latency.textContent = formatLatency(performance.now() - started);
      renderResults(output);
    } else {
      // Offline fallback path — instant, no network.
      const started = performance.now();
      const output = classifyHeuristic();
      els.latency.textContent = formatLatency(performance.now() - started);
      showFallbackNote();
      renderResults(output);
    }
  } catch (err) {
    els.modelError.classList.remove('hidden');
    els.modelError.textContent = `Classification failed: ${err.message}`;
  } finally {
    els.classifyBtn.disabled = false;
  }
}

async function loadModel() {
  els.loadModelBtn.disabled = true;
  els.modelError.classList.add('hidden');
  setStatus(progressText(0));
  showProgress(true, 0);
  try {
    const { pipeline, env, RawImage } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;
    if (env.backends?.onnx?.wasm) env.backends.onnx.wasm.numThreads = 1;
    RawImageCtor = RawImage;
    classifier = await pipeline('image-classification', MODEL_ID, {
      quantized: true,
      progress_callback: (data) => {
        if (data.status === 'progress' && typeof data.progress === 'number') {
          setStatus(progressText(data.progress / 100));
          showProgress(true, data.progress / 100);
        } else if (data.status === 'downloading' || data.status === 'loading') {
          setStatus(progressText(0));
        }
      },
    });
    modelFailed = false;
    showProgress(false);
    setStatus(
      lang === 'ja'
        ? `モデル読み込み完了（${MODEL_ID}・量子化）`
        : `Model ready (${MODEL_ID}, quantized)`,
    );
    els.classifyBtn.disabled = false;
  } catch (err) {
    modelFailed = true;
    showProgress(false);
    setStatus(
      lang === 'ja'
        ? 'モデルを読み込めませんでした — オフライン分類に切り替えます'
        : 'Model could not be loaded — switching to offline classification',
    );
    els.modelError.classList.remove('hidden');
    els.modelError.textContent = `Model load failed: ${err.message}. The offline heuristic fallback is available.`;
    els.classifyBtn.disabled = false;
    showFallbackNote();
  } finally {
    els.loadModelBtn.disabled = false;
  }
}

function useSample() {
  stopCamera();
  // Default sample: the embedded apple photo. If it fails to load, fall
  // back to the procedural drawing so the page is never blank.
  const img = new Image();
  img.onload = () => {
    const ctx = els.preview.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, els.preview.width, els.preview.height);
    ctx.drawImage(img, 0, 0, els.preview.width, els.preview.height);
    els.results.innerHTML = '';
    els.resultHint.classList.remove('hidden');
    els.fallbackNote.classList.add('hidden');
  };
  img.onerror = () => {
    const ctx = els.preview.getContext('2d');
    drawSampleApple(ctx, els.preview.width, els.preview.height);
    els.results.innerHTML = '';
    els.resultHint.classList.remove('hidden');
    els.fallbackNote.classList.add('hidden');
  };
  img.src = SAMPLE_APPLE_DATA_URL;
}

function loadUploadedFile(file) {
  if (!isImageFile(file)) {
    els.modelError.classList.remove('hidden');
    els.modelError.textContent = 'Please choose an image file.';
    return;
  }
  els.modelError.classList.add('hidden');
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    stopCamera();
    const ctx = els.preview.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, els.preview.width, els.preview.height);
    const scale = Math.min(
      els.preview.width / img.width,
      els.preview.height / img.height,
    );
    const w = img.width * scale;
    const h = img.height * scale;
    ctx.drawImage(img, (els.preview.width - w) / 2, (els.preview.height - h) / 2, w, h);
    URL.revokeObjectURL(url);
    els.results.innerHTML = '';
    els.resultHint.classList.remove('hidden');
    els.fallbackNote.classList.add('hidden');
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    els.modelError.classList.remove('hidden');
    els.modelError.textContent = 'Could not read that image file.';
  };
  img.src = url;
}

async function startCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
    els.camera.srcObject = cameraStream;
    els.camera.classList.remove('hidden');
    els.preview.classList.add('hidden');
    els.snapBtn.classList.remove('hidden');
    els.cameraBtn.disabled = true;
  } catch (err) {
    els.modelError.classList.remove('hidden');
    els.modelError.textContent = `Camera unavailable: ${err.message}`;
  }
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
  }
  els.camera.classList.add('hidden');
  els.preview.classList.remove('hidden');
  els.snapBtn.classList.add('hidden');
  els.cameraBtn.disabled = false;
}

function takeSnapshot() {
  if (!cameraStream) return;
  const ctx = els.preview.getContext('2d');
  const vw = els.camera.videoWidth || els.preview.width;
  const vh = els.camera.videoHeight || els.preview.height;
  const scale = Math.min(els.preview.width / vw, els.preview.height / vh);
  const w = vw * scale;
  const h = vh * scale;
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, els.preview.width, els.preview.height);
  ctx.drawImage(els.camera, (els.preview.width - w) / 2, (els.preview.height - h) / 2, w, h);
  stopCamera();
  els.results.innerHTML = '';
  els.resultHint.classList.remove('hidden');
  els.fallbackNote.classList.add('hidden');
}

els.loadModelBtn.addEventListener('click', loadModel);
els.classifyBtn.addEventListener('click', classify);
els.sampleBtn.addEventListener('click', useSample);
els.uploadInput.addEventListener('change', (e) => {
  if (e.target.files && e.target.files[0]) loadUploadedFile(e.target.files[0]);
});
els.cameraBtn.addEventListener('click', startCamera);
els.snapBtn.addEventListener('click', takeSnapshot);
els.langToggle.addEventListener('click', () => {
  lang = lang === 'en' ? 'ja' : 'en';
  applyLang();
});

// Default state: sample apple on the canvas so the page is never blank.
useSample();
applyLang();
