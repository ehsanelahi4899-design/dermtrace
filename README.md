# DermTrace — Skin Lesion Classifier

An interactive app presenting my MSc research: **skin disease prediction and
classification using deep learning on the HAM10000 dataset**. The Analyse page
runs the **real trained models** through the Flask backend in `backend/` — or a
clearly-labelled demo simulation when the backend is not running.

> **⚠ Demo / research only — not a medical diagnosis.**
>
> The models were trained on dermatoscopic (clinic close-up) photos and the
> best one is right about 83% of the time. Never use any result here as
> medical advice. If you are worried about a skin lesion, see a clinician.

## Measured results — the honest numbers

The original thesis (TensorFlow/Keras) reported **89% validation accuracy**.
After the thesis data was lost, the work was rebuilt from scratch in PyTorch
on HAM10000 alone. An earlier image-level split leaked (38% of test lesions
also appeared in training), so it was discarded and everything re-measured
on a clean lesion-grouped split. The rebuild measured, on the held-out
grouped test set of 1,019 images:

| Model | Test accuracy | Best val | Macro F1 |
| --- | --- | --- | --- |
| **Hybrid, layer4 unfrozen (image + age/sex/site)** | **82.7%** | 81.5% | 0.707 |
| Hybrid, frozen backbone (image + age/sex/site) | 81.8% | 81.2% | 0.712 |
| ResNet-50 (best image-only) | 81.0% | 81.5% | 0.720 |
| ResNet-18 | 78.3% | 79.2% | 0.694 |
| InceptionV3 | 72.6% | 74.0% | 0.576 |
| VGG16 | 67.0% | 68.8% | 0.471 |

The 89% thesis headline was **not** reproduced — it is reported here only as
the original claim, never as a measured result of the rebuild. The hybrid
model (ResNet-18 backbone + a small metadata network over age, sex and
lesion site) is the first step toward the thesis's original image+symptoms
hybrid; the symptom data was lost, so HAM10000 patient data stands in for it.

## What it is

My MSc thesis (MSc Computer Science, Data Science — Ulster University,
**Distinction**) trained a convolutional neural network on the
[HAM10000 dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
(10,015 dermatoscopic images, 7 lesion classes) to classify skin lesions,
with Grad-CAM heatmaps so every prediction could be inspected.

DermTrace is the interactive companion to that research, rebuilt as a modern
web app. It presents the research as a product you can try: analyse an image
with the real models, explore the dataset, inspect the measured training
results, and see real Grad-CAM heatmaps.

## Features

- **Analyse page** — upload a skin image, add age/sex/lesion site for the
  hybrid result, and run the **live models** via the backend: real
  predictions from all four image-only models plus the hybrid, real Grad-CAM
  heatmap, 7-class probability bars. If the backend is not running, it says
  so plainly and offers the labelled **demo simulation** instead.
- **Dataset explorer** — the real published HAM10000 stats (nv 6,705 · mel
  1,113 · bkl 1,099 · bcc 514 · akiec 327 · vasc 142 · df 115) as interactive
  bar and donut charts, plain-English class cards, and the real 80/10/10
  lesion-grouped train/validation/test split (7,989 / 1,007 / 1,019).
- **Model & training dashboard** — the measured results table for all six
  models, the rebuild setup, the hybrid model's real per-epoch accuracy/loss
  curves, per-class precision/recall/F1, and the real confusion matrix — plus
  an honest note about the 89% thesis headline.
- **Grad-CAM explainer** — what Grad-CAM is, how the heatmap is produced,
  and **real** Grad-CAM figures from the rebuild (three-panel original /
  heatmap / overlay), including examples the model got wrong.

## Live models vs demo simulation

The live path runs the trained PyTorch models in `backend/` (Flask). Start it
first — see `backend/README.md` for the checkpoint files, which are
downloaded from Google Drive and are not in this repo.

The demo simulation (`lib/inference.ts`, `demoInference`) is a
clearly-commented, deterministic simulation that derives a plausible
probability distribution from a seed (a hash of downsampled pixel values for
uploads, or the sample id for built-in samples). The same image always gives
the same result; a different image gives a different one. The heatmap is a
smooth radial-gradient overlay blended over the image on a canvas — a visual
stand-in for Grad-CAM, not a gradient computation. The UI says "Demo
simulation — not a real model result" everywhere a simulated result appears.

The sample images are procedural SVG placeholders (abstract skin-toned shapes),
not photographs of real lesions. No medical imagery is downloaded or bundled,
except the real Grad-CAM figures in `public/gradcam/` (three-panel figures
from the rebuild's test set).

## Stack

- **Next.js 16** (App Router) · **React 19** · **TypeScript** · **Tailwind CSS v4**
- **Flask + PyTorch** backend (`backend/`) running the trained models
- **Vitest** for unit tests of the pure logic
- No database — the frontend calls the local backend over HTTP

## Getting started

```bash
# 1. Backend (needs the checkpoint files — see backend/README.md)
cd backend
python -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/python app.py        # http://127.0.0.1:5000

# 2. Frontend (from the repo root, in a second terminal)
npm install
npm run dev                   # http://localhost:3000
```

```bash
npm run build      # production build
npm start          # serve the production build
npm test           # run the Vitest suite
npm run lint       # ESLint
```

Set `NEXT_PUBLIC_API_URL` to point the frontend at a backend on another
address (default `http://127.0.0.1:5000`).

## Project structure

```
app/
  page.tsx           Home — research summary and feature links
  analyse/page.tsx   The analyser — live models or demo simulation
  dataset/page.tsx   HAM10000 explorer (real counts, 80/10/10 split)
  model/page.tsx     Measured results, rebuild setup, curves, confusion matrix
  grad-cam/page.tsx  Grad-CAM explainer with real heatmap figures
components/
  GradCamOverlay.tsx Canvas heatmap overlay (demo mode)
  ProbabilityBars.tsx 7-class probability distribution
  SampleImage.tsx    Procedural SVG placeholder images
  charts.tsx         Donut chart, SVG line charts, confusion matrix
  Disclaimer.tsx     The demo/medical disclaimer shown on every page
lib/
  classes.ts         HAM10000 classes, counts and the 80/10/10 split
  inference.ts       demoInference — the labelled demo simulation
  live.ts            Live-backend client (POST /api/predict) + site list
  training.ts        Measured rebuild results (real numbers only)
  samples.ts         Built-in procedural sample definitions
  logic.test.ts      Vitest tests (normalisation, stats, determinism, results)
backend/
  app.py             Flask app: HTML page + POST /api/predict
  templates/         Upload form + side-by-side results page
  phase2/            Hybrid model code (common.py, hybrid_model.py)
  requirements.txt   Python package versions
  README.md          Backend setup, checkpoints, API contract
public/gradcam/      Real Grad-CAM figures from the rebuild
```

## Author

**Ehsan Elahi** — MSc Computer Science (Data Science), Ulster University.
Lead Full-Stack Engineer (React / Next.js / TypeScript). Rebuild stack: Python,
PyTorch, NumPy, Pandas, Flask; frontend Next.js / TypeScript / Tailwind.

## Licence

Portfolio project — free to read and learn from. The HAM10000 dataset is
published under its own terms (Tschandl, Rosendahl & Kittler, 2018); only its
published aggregate statistics and the rebuild's own Grad-CAM figures are
reproduced here.
