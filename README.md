# Browser AI Vision

[![CI](https://github.com/shunichi19990314-oss/browser-ai-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/shunichi19990314-oss/browser-ai-vision/actions/workflows/ci.yml)

**Live demo:** https://shunichi19990314-oss.github.io/browser-ai-vision/

On-device image classification in the browser. A real ResNet-50 neural network (ImageNet, 1,000 classes) runs entirely on your device via [Transformers.js](https://github.com/xenova/transformers.js) and ONNX Runtime Web (WebAssembly). **No server, no upload — your image never leaves the device.**

- Load the quantized ResNet-50 model (~26 MB, downloaded once from the Hugging Face CDN and cached)
- Classify the built-in sample image (a photorealistic red apple photo, embedded in the page — no external assets), an uploaded photo, or a camera snapshot
- Top-5 predictions with confidence bars and inference latency
- Loading progress is shown while the model downloads; if the model cannot be fetched (offline / CDN blocked), an offline color heuristic takes over so the page still works — clearly labelled as a heuristic, not the neural model
- English UI with a 日本語 toggle

## What's new

Most "AI image recognition" web demos send your photo to a cloud API. This one does the opposite: the model itself is downloaded once and the inference runs locally in WebAssembly. Image-classification demos that run a real, full-size ImageNet model fully in the browser — with a camera path, an offline fallback, and a sample image that needs no assets — are still rare. The demo proves the point in one click: load the model, classify the sample apple, and watch a neural network answer from inside your own browser tab.

## Usage

1. Open the [live demo](https://shunichi19990314-oss.github.io/browser-ai-vision/) (or open `index.html` from a local static server — ES modules require `http(s)`, e.g. `npx serve .`).
2. Click **Load model** and wait for the download (~26 MB, first time only).
3. Click **Classify image**. Try the sample apple, upload your own photo, or use the camera.

## How it works

- `@xenova/transformers@2.17.2` (loaded from jsDelivr) provides the `image-classification` pipeline.
- The pipeline loads `Xenova/resnet-50` in quantized (q8) form and executes it with ONNX Runtime Web (WASM, single thread).
- The image is resized to 224×224 by the pipeline's preprocessor and classified into one of 1,000 ImageNet categories.
- `vision.js` holds the pure, testable logic (top-k selection, confidence formatting, the offline heuristic classifier, the procedural sample image). `app.js` wires the DOM and the model lifecycle.

## Tests

```sh
npm test   # node:test, 14 tests
```

## License

MIT — see [LICENSE](LICENSE).

---

## 日本語の説明

ブラウザ完結のオンデバイス画像認識ツールです。ResNet-50（ImageNet・1,000クラス）という本物のニューラルネットワークを、Transformers.js と ONNX Runtime Web（WebAssembly）であなたのデバイス上で動かします。**サーバ不要・画像のアップロードなし** — 画像がデバイスの外に出ることはありません。

- 量子化された ResNet-50 モデル（約26MB）を Hugging Face CDN から一度だけダウンロードしてブラウザにキャッシュ
- 内蔵サンプル画像（手続き生成のリンゴ・外部アセット不要）、アップロードした写真、カメラ撮影のいずれも分類可能
- 上位5件の予測を信頼度バーと推論レイテンシ付きで表示
- モデル読み込み中は進捗を表示。モデルを取得できない場合（オフライン／CDNブロック時）はオフラインの色ヒューリスティックに切り替わり、ページが真っ白になることはありません（ヒューリスティックであることが明示されます）
- 英語UI＋日本語切替付き

### 何が新しいのか

「AI画像認識」のWebデモの多くは写真をクラウドAPIに送ります。このツールは逆で、モデル自体を一度ダウンロードし、推論はWebAssemblyでローカルに実行します。フルサイズのImageNetモデルをブラウザだけで動かし、カメラ対応・オフライン時のフォールバック・アセット不要のサンプル画像まで備えたデモはまだ珍しいです。「モデルを読み込む→サンプルを分類する」のワンクリックで、ニューラルネットが自分のブラウザタブの中で答える様子を確認できます。

### 使い方

1. [ライブデモ](https://shunichi19990314-oss.github.io/browser-ai-vision/)を開きます（ローカルで試す場合は `npx serve .` などの静的サーバ経由で開いてください。ESモジュールのため `file://` では動きません）。
2. **Load model** をクリックし、ダウンロード（約26MB・初回のみ）を待ちます。
3. **Classify image** をクリックします。サンプルのリンゴ、自分の写真、カメラ撮影のいずれでも試せます。
