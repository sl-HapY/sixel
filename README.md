# Sixel

**Sixel** is a browser-based generator for 16×16 pixel-art sprites. Type a short English caption, press Generate, and refine the result in the built-in pixel editor. Everything runs locally in your browser: no server, no account, and captions and images never leave your device.

🌐 **Live demo:** [sixel.slgo.ir](https://sixel.slgo.ir) · [فارسی](README.fa.md) · [Русский](README.ru.md)

## Features

- **Text to sprite** — 1 to 32 images per run, with WebGPU acceleration and an automatic CPU fallback.
- **Four models** — pick between size, speed and quality.
- **Built-in pixel editor** — pencil, eraser, flood fill, eyedropper, HSV/HEX/RGB color picker, undo/redo, grid toggle.
- **Export** — PNG per sprite, 16× PNG (256×256) and crisp SVG.
- **Solid output mode** — the sampler itself is forced to generate a fully opaque image (the alpha prediction is clamped positive at every step), so the model fills the whole 16×16 frame instead of leaving a background — great for Minecraft-style texture blocks.
- **Dark / light theme**, fully responsive, mobile bottom-sheet color picker.
- **Offline-friendly** — downloaded models are cached in the browser's Cache Storage.

## Models

| Model | Params | Width × blocks | Patch | Size | Notes |
|---|---|---|---|---|---|
| `Sixel-S-P1` | 1.93M | 128 × 6 | 1×1 | 7.4 MB | Fastest; noticeably lower subject accuracy |
| `Sixel-M-P1` | 4.35M | 192 × 8 | 1×1 | 4.3 MB | **Recommended** balance of quality, size and speed |
| `Sixel-L-P1` | 8.75M | 256 × 10 | 1×1 | 8.5 MB | Best quality; about 1.8× slower than M-P1 |
| `Sixel-M-P2` | 4.36M | 192 × 8 | 2×2 | 16.6 MB | Each token covers 2×2 pixels: about 2.5× faster than M-P1, a bit less detail |

Models are downloaded on demand from this repository (`models/`) the first time you select one.

## How it works

All models are single-stream DiTs with 4 heads. Text is split into words and looked up in a 10,944-word table built from the training captions. Each image is predicted as continuous RGBA in [-1, 1], then each pixel is snapped to the nearest colour in the dataset's 4,096-colour palette (pixels with alpha < 0 become transparent). There is no VAE and no pretrained text encoder.

**Writing captions:** short noun phrases work best, optionally starting with a view word (`front-view`, `three-quarter-view`, `top-down`, `side-view`). Up to 12 words are used. Words that are not in the vocabulary are ignored, and the page warns you about them.

**Sampler:** 16 Euler steps, guidance 1.5 on RGB and 1.5 on alpha (1.0 on alpha for L-P1), and the grid stops at t = 0.05, with the last step jumping straight to the prediction. **Keep `t_stop = 0.05`.** The models were trained with `max(t, 0.05)` in the loss, so their predictions below t = 0.05 are biased; a uniform grid with more than 16 steps gets *worse* as you add steps.

## Evaluation

All numbers use 4,096 held-out captions with their real images (rows randomly held out from the official *train* split, never used in training).

| Model | Params | Subject hit ↑ (real 0.733) | Feature Fréchet ↓ | Real/fake AUC ↓ (0.5 = indistinguishable) | Colours / image (real 22.3) |
|---|---|---|---|---|---|
| S-P1 | 1.93M | 0.609 | 6.02 | 0.557 | 53.6 |
| **M-P1** | 4.35M | 0.692 | 5.41 | 0.533 | 50.7 |
| L-P1 | 8.75M | 0.714 | 4.96 | 0.528 | 47.9 |
| M-P2 | 4.36M | 0.684 | 5.84 | 0.536 | 66.7 |
| UbaNova-16 | 42.4M | 0.448 | 9.62 | 0.786 | 21.1 |
| tessera-small | 47.6M | 0.693 | 13.31 | 0.703 | 19.5 |
| pixelsprite-canvas-v2 | 39.1M | 0.430 | 7.16 | 0.630 | 23.8 |

- **Subject hit:** a classifier trained on real images predicts the subject (out of 6,194) of each generated image (top-1 accuracy). **Feature Fréchet:** Fréchet distance in that classifier's feature space. **Real/fake AUC:** a small CNN trained on 20k real vs 20k generated images, then tested on the held-out set.
- None of the 4,096 generated images is an exact copy of a training image.
- **The comparison is not even-handed. Read it as a rough reference.** The community models use their model-card defaults with no tuning and their own palettes; the held-out rows come from the official train split, which those models were likely trained on; their parameter counts exclude their frozen text encoders; and their numbers come from an earlier run (32 steps).
- One training seed per model. Two seeds of M-P1 differed by at most 0.012 AUC and 0.03 Fréchet.

**Speed** for 16 steps with guidance, excluding text preprocessing:

| | S-P1 | M-P1 | L-P1 | M-P2 |
|---|---|---|---|---|
| Browser, WebGPU (Apple-silicon Mac, batch 8) | ~70 ms / image | ~130 ms | ~210 ms | ~48 ms |
| PyTorch CPU, 4 threads, batch 1, fp32 | ~134 ms | ~250 ms | ~430 ms | ~100 ms |
| RTX 5090, batch 1024, bf16 | 1,799 images / s | 873 | 532 | 3,168 |

## Limitations

- **Smoother than hand-made pixel art.** Shapes and colours are usually right, but edges and detail are softer than in the training images or the larger community models.
- **Near-duplicate colours.** Flat areas are often split into several colours a few levels apart (about 51 colours per image versus 22 in real sprites). Mostly invisible at 1×, but it matters if you need a tight palette.
- **int8 weights only for M-P1 and L-P1.** For M-P2 and S-P1 int8 measures worse, so the demo loads their fp32 weights.
- **Closed vocabulary.** Only words and subjects in the training captions are known; the model does not generalise to unseen subjects. Attributes such as counts and materials are followed loosely.
- **Single training seed** per released model.

## Training

- **Data:** a private dataset of 1.4M synthetic 16×16 sprites with captions, minus 4,096 held-out rows.
- **Objective:** flow matching with x-prediction and velocity loss; t sampled from a logit-normal distribution; captions dropped 10% of the time for guidance.
- **Optimisation:** AdamW at lr 1e-3 with 5k warm-up, batch 512, 300k steps, EMA 0.9999. One RTX 5090 for about 2.5 / 5 / 8.5 hours (s / m / l).

## File structure

```
index.html        markup
style.css         styles (dark / light theme)
app.js            model loading, inference (WebGPU + CPU), editor and UI logic
models/           weights, vocab and palette, downloaded only when a model is selected
```

## Local usage

No build step. Because the app uses Cache Storage, serve it over HTTP rather than opening the file directly:

```bash
git clone https://github.com/sl-HapY/sixel.git
cd sixel
python -m http.server 8000
# open http://localhost:8000
```

Python inference (PyTorch) and ONNX are available in the upstream repository.

## Credits & License

This project was built on the work of [anticpan/mini-pixel-art](https://github.com/anticpan/mini-pixel-art). The model architecture, weights, evaluation figures and much of the documentation above come from that project; Sixel adds the split front-end, the pixel editor, the model picker and a solid-output mode for texture blocks. Code and weights are MIT licensed — see the upstream [LICENSE](https://github.com/anticpan/mini-pixel-art/blob/main/LICENSE) and [NOTICE](https://github.com/anticpan/mini-pixel-art/blob/main/NOTICE).

The weights were trained from scratch on synthetic pixel-art data. This project is not affiliated with or endorsed by AnticPan.
