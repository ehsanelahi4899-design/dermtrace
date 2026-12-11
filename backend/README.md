# DermTrace backend — real-model API (Flask + PyTorch)

This folder is the backend for the DermTrace Next.js frontend. It runs the
**real trained models** from Ehsan's MSc rebuild — nothing here is simulated.
Upload a lesion photo and it returns real predictions, real Grad-CAM heatmaps
and the hybrid image+patient-data result.

> **Demo / research only — not a medical diagnosis.** The models were trained
> on dermatoscopic (clinic close-up) photos and the best one is right about
> 83% of the time. Never use the output as medical advice.

## Measured results (lesion-grouped test set, 1,019 HAM10000 images)

| Model | Test accuracy | Best val | Macro F1 |
| --- | --- | --- | --- |
| **Hybrid, layer4 unfrozen (image + age/sex/site)** | **82.7%** | 81.5% | 0.707 |
| Hybrid, frozen backbone (image + age/sex/site) | 81.8% | 81.2% | 0.712 |
| ResNet-50 (best image-only) | 81.0% | 81.5% | 0.720 |
| ResNet-18 | 78.3% | 79.2% | 0.694 |
| InceptionV3 | 72.6% | 74.0% | 0.576 |
| VGG16 | 67.0% | 68.8% | 0.471 |

Honest note: the original MSc thesis reported 89% validation accuracy. The
rebuild from scratch (PyTorch, HAM10000 only — the original DermNet images
and symptom data were lost) measured 82.7% for the hybrid (layer4-unfrozen
run) and 81.0% for the best image-only model on the held-out lesion-grouped
test set. An earlier image-level split leaked and was discarded. Those are the numbers this
API reports; 89% is not claimed as a measured result.

## Setup — model files (not in this repo)

The trained checkpoint files are too large for git, so they are **not**
included here. Download them from Google Drive — folder
**"MSc Skin Lesion Models"** — and put them here:

```
backend/checkpoints/resnet50_best.pt     (91 MB)
backend/checkpoints/resnet18_best.pt     (43 MB)
backend/checkpoints/vgg16_best.pt        (513 MB)
backend/checkpoints/inception_v3_best.pt (97 MB)
backend/phase2/outputs/hybrid_unfreeze_best.pt    (45 MB)
backend/phase2/outputs/hybrid_unfreeze_eval.json  (small — comes with the checkpoint)
```

`hybrid_unfreeze_best.pt` without a matching `hybrid_unfreeze_eval.json` showing at least 500
test images is treated as untrained: the hybrid result is then reported as
unavailable instead of guessing. (A 1-epoch smoke-test checkpoint exists from
7 Dec 2026 — the API refuses it on purpose.)

The hybrid model code (`phase2/common.py`, `phase2/hybrid_model.py`) is
already in this folder — only the checkpoint files need downloading.

## Install & run

```bash
cd backend
python -m venv venv
venv/bin/pip install -r requirements.txt   # torch CPU, flask, matplotlib, ...
venv/bin/python app.py                     # → http://127.0.0.1:5000
```

The models load once at startup (a few seconds). The HTML page at `/` is a
simple upload form; the Next.js frontend uses the JSON API below.

## API — POST /api/predict

Multipart form fields:

| Field | Required | Meaning |
| --- | --- | --- |
| `photo` | yes | Lesion photo, JPG or PNG (max 10 MB) |
| `age` | no | Patient age in years, e.g. `55` |
| `sex` | no | `female` or `male` |
| `site` | no | Lesion site, e.g. `abdomen`, `back`, `face`, `scalp` |

Response JSON:

```jsonc
{
  "main": { "model": "ResNet-50", "label": "Melanocytic nevus",
            "code": "nv", "confidence": 97.4 },
  "probabilities": [ { "name": "Melanocytic nevus", "code": "nv", "pct": 97.4 }, "... 7 classes, highest first" ],
  "comparison": [ { "model": "ResNet-50", "label": "...", "code": "nv",
                    "confidence": 97.4, "test_accuracy": 81.0 }, "... 4 models" ],
  "original_uri": "data:image/jpeg;base64,...",   // uploaded photo
  "overlay_uri": "data:image/jpeg;base64,...",    // Grad-CAM heatmap overlay (ResNet-50)
  "hybrid": { "model": "Hybrid (image + age/sex/site)",
              "label": "Melanocytic nevus", "code": "nv",
              "confidence": 79.0, "test_accuracy": 82.7,
              "note": "Measured test accuracy 82.7% on 1,019 images." },
  "hybrid_note": null,
  "disclaimer": "Demo / research only — not a medical diagnosis."
}
```

- `hybrid` is `null` when age/sex/site are not all supplied (with
  `hybrid_note` explaining why) or when the hybrid model is unavailable.
- No photo → HTTP 400 with `{"error": "..."}`.
- CORS is open (`Access-Control-Allow-Origin: *`) so the Next.js frontend
  on another port can call it. This is a local demo API — do not expose it
  publicly.

## Files

```
backend/
  app.py               Flask app: HTML page + POST /api/predict (commented step by step)
  templates/index.html Simple upload form + side-by-side results page
  phase2/common.py     Metadata encoder, datasets, checkpoint loading (hybrid)
  phase2/hybrid_model.py  HybridNet (ResNet-18 + metadata MLP)
  requirements.txt     Exact Python package versions
  checkpoints/         Model files — download, not committed
  phase2/outputs/      hybrid_unfreeze_best.pt + hybrid_unfreeze_eval.json — download, not committed
```
