# DermaLens — Skin Lesion Classifier (Portfolio Demo)

An interactive portfolio demo presenting my MSc thesis: **skin disease prediction and
classification using deep learning on the HAM10000 dataset**.

> **⚠ Demo only — simulated inference for portfolio purposes. Not a medical diagnosis.**
>
> The analyser on this site does **not** run a trained medical model. It runs a
> deterministic demo simulation (`demoInference` in `lib/inference.ts`) so the interface
> can be explored end to end. Nothing shown here is a diagnosis, and this site must not
> be used to assess a real skin lesion. If you are worried about a skin lesion, see a
> clinician.

## What it is

My MSc thesis (MSc Computer Science, Data Science — Ulster University, **Distinction**)
trained a convolutional neural network on the [HAM10000 dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
(10,015 dermatoscopic images, 7 lesion classes) to classify skin lesions, reaching
**89% validation accuracy** — about 12 points above the baseline model — with Grad-CAM
heatmaps so every prediction could be inspected.

DermaLens is the interactive companion to that thesis, rebuilt as a modern web app. It
presents the research as a product you can try: analyse an image, explore the dataset,
inspect the training run, and see how Grad-CAM explainability works.

## Features

- **Analyse page** — upload a skin image (stays in your browser) or pick one of six
  built-in procedural sample images, then watch a step-by-step simulated inference
  pipeline: preprocess → CNN forward pass → softmax → Grad-CAM. Results show the
  predicted class with confidence, a 7-class probability distribution, and a
  Grad-CAM-style heatmap generated client-side on a canvas, with a toggle and opacity
  slider.
- **Dataset explorer** — the real published HAM10000 stats (nv 6,705 · mel 1,113 ·
  bkl 1,099 · bcc 514 · akiec 327 · vasc 142 · df 115) as interactive bar and donut
  charts, plain-English class cards, and the 80/20 train/validation split.
- **Model & training dashboard** — CNN architecture diagram, hand-rolled SVG training
  accuracy/loss curves, per-class precision/recall/F1 table, and a confusion-matrix
  heatmap.
- **Grad-CAM explainer** — what Grad-CAM is, how the heatmap is produced, and a
  before/after toggle, including what a heatmap can and cannot tell you.

## The demo model, honestly

The thesis model was a CNN trained in **TensorFlow/Keras (Python)**, with NumPy/Pandas
and Docker. That trained model is **not** bundled here — shipping a real medical model
in a portfolio demo would be irresponsible, and a browser demo cannot reproduce the
training pipeline.

Instead, `lib/inference.ts` implements `demoInference`: a clearly-commented,
deterministic simulation that derives a plausible probability distribution from a seed
(a hash of downsampled pixel values for uploads, or the sample id for built-in
samples). The same image always gives the same result; a different image gives a
different one. The heatmap is a smooth radial-gradient overlay blended over the image
on a canvas — a visual stand-in for Grad-CAM, not a gradient computation. The UI and
this README say so everywhere a result appears.

The sample images are procedural SVG placeholders (abstract skin-toned shapes), not
photographs of real lesions. No medical imagery is downloaded or bundled.

## Stack

- **Next.js 16** (App Router) · **React 19** · **TypeScript** · **Tailwind CSS v4**
- **Vitest** for unit tests of the pure logic
- No backend, no database — everything runs client-side

## Getting started

```bash
npm install
npm run dev        # http://localhost:3000
```

```bash
npm run build      # production build
npm start          # serve the production build
npm test           # run the Vitest suite
npm run lint       # ESLint
```

## Project structure

```
app/
  page.tsx           Home — thesis summary and feature links
  analyse/page.tsx   The analyser (upload / samples / pipeline / results)
  dataset/page.tsx   HAM10000 explorer
  model/page.tsx     Architecture, training curves, metrics, confusion matrix
  grad-cam/page.tsx  Grad-CAM explainer with before/after toggle
components/
  GradCamOverlay.tsx Canvas heatmap overlay
  ProbabilityBars.tsx 7-class probability distribution
  SampleImage.tsx    Procedural SVG placeholder images
  charts.tsx         Donut chart, SVG line charts, confusion matrix
  Disclaimer.tsx     The demo/medical disclaimer shown on every page
lib/
  classes.ts         HAM10000 classes and published counts
  inference.ts       demoInference — the labelled demo simulation
  training.ts        Training history, per-class metrics, confusion matrix
  samples.ts         Built-in procedural sample definitions
  logic.test.ts      Vitest tests (normalisation, stats, determinism)
```

## Author

**Ehsan Elahi** — MSc Computer Science (Data Science), Ulster University.
Lead Full-Stack Engineer (React / Next.js / TypeScript). Thesis stack: Python,
TensorFlow/Keras, NumPy, Pandas, Docker.

## Licence

Portfolio demo — free to read and learn from. The HAM10000 dataset is published under
its own terms (Tschandl, Rosendahl & Kittler, 2018); only its published aggregate
statistics are reproduced here.
