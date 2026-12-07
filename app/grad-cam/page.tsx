"use client";

import { useState } from "react";
import Link from "next/link";
import { Disclaimer } from "@/components/Disclaimer";
import { GradCamOverlay } from "@/components/GradCamOverlay";
import { demoInference } from "@/lib/inference";
import { SAMPLE_IMAGES, sampleSvgDataUrl } from "@/lib/samples";

const STEPS = [
  {
    title: "1. Forward pass",
    body: "The image runs through the CNN and the model outputs a score for each of the seven classes — say, melanoma at 82%.",
  },
  {
    title: "2. Gradients of the winning class",
    body: "Grad-CAM takes the gradient of that class score with respect to the last convolutional layer's feature maps. The gradient says how much each feature map mattered to that decision.",
  },
  {
    title: "3. Weight and combine",
    body: "Each feature map is weighted by its pooled gradient and the results are added together, then passed through a ReLU so only features that supported the prediction remain.",
  },
  {
    title: "4. Upsample and overlay",
    body: "The result is a coarse heatmap (e.g. 7×7) that is upsampled to the image size and overlaid — red where the model looked hardest, blue where it barely looked at all.",
  },
];

export default function GradCamPage() {
  const sample = SAMPLE_IMAGES[3];
  const [showHeat, setShowHeat] = useState(true);
  const result = demoInference(`sample:${sample.id}`);

  return (
    <div className="space-y-6">
      <header className="space-y-3">
        <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">Grad-CAM: showing the model&apos;s working</h1>
        <p className="max-w-3xl leading-relaxed text-slate-600">
          A classifier that answers &ldquo;melanoma, 82%&rdquo; with no explanation is hard to
          trust — especially in medicine. Grad-CAM (Gradient-weighted Class Activation Mapping,
          Selvaraju et al., 2017) is a technique that highlights the parts of an image that most
          influenced a CNN&apos;s prediction, so a human can check whether the model looked at the
          lesion or at something irrelevant, like a ruler mark or a hair.
        </p>
        <Disclaimer />
      </header>

      <section className="grid items-start gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-lg font-bold text-slate-900">Before / after</h2>
            <div
              role="group"
              aria-label="Toggle heatmap"
              className="flex overflow-hidden rounded-lg border border-slate-300 text-sm font-semibold"
            >
              <button
                type="button"
                onClick={() => setShowHeat(false)}
                aria-pressed={!showHeat}
                className={`px-3 py-1.5 ${!showHeat ? "bg-teal-600 text-white" : "bg-white text-slate-700"}`}
              >
                Original
              </button>
              <button
                type="button"
                onClick={() => setShowHeat(true)}
                aria-pressed={showHeat}
                className={`px-3 py-1.5 ${showHeat ? "bg-teal-600 text-white" : "bg-white text-slate-700"}`}
              >
                With Grad-CAM
              </button>
            </div>
          </div>
          <div className="mt-4 overflow-hidden rounded-xl border border-slate-200">
            <GradCamOverlay
              imageSrc={sampleSvgDataUrl(sample)}
              result={result}
              opacity={0.8}
              showHeat={showHeat}
              alt={`${sample.label} — procedural placeholder image`}
            />
          </div>
          <p className="mt-3 text-xs leading-relaxed text-slate-500">
            Procedural placeholder image with a demo heatmap (the same deterministic simulation
            used on the Analyse page). In the thesis, the heatmap came from real gradients of the
            trained TensorFlow model.
          </p>
        </div>

        <ol className="space-y-3">
          {STEPS.map((s) => (
            <li key={s.title} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <h3 className="font-bold text-slate-900">{s.title}</h3>
              <p className="mt-1 text-sm leading-relaxed text-slate-600">{s.body}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-lg font-bold text-slate-900">What a good heatmap tells you</h2>
          <ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-relaxed text-slate-600">
            <li>
              <strong className="text-slate-900">The model looked at the lesion.</strong> Heat
              concentrated on the pigmented area, with its border and colour variation, is what you
              want to see.
            </li>
            <li>
              <strong className="text-slate-900">It used plausible features.</strong> For melanoma
              the heat often sits on asymmetric borders and varied pigmentation — the same cues a
              dermatologist checks.
            </li>
            <li>
              <strong className="text-slate-900">It generalises.</strong> Similar heatmaps on
              similar lesions suggest the model learned the disease, not a quirk of one photo.
            </li>
          </ul>
        </div>
        <div className="rounded-2xl border border-amber-200 bg-amber-50 p-6 shadow-sm">
          <h2 className="text-lg font-bold text-amber-900">What it does not tell you</h2>
          <ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-relaxed text-amber-900">
            <li>
              A heatmap is <strong>not proof the prediction is right</strong> — a model can look
              at the right place and still be wrong.
            </li>
            <li>
              Heat on the background, a ruler, ink marks or hair is a warning sign: the model may
              have learned a shortcut in the data, not the disease.
            </li>
            <li>
              Grad-CAM is coarse (it comes from the last, low-resolution feature maps), so it
              localises the lesion — it does not outline it precisely.
            </li>
          </ul>
        </div>
      </section>

      <section className="rounded-2xl border border-teal-200 bg-teal-50 p-6 shadow-sm">
        <h2 className="text-lg font-bold text-teal-900">Try it yourself</h2>
        <p className="mt-2 max-w-2xl text-sm leading-relaxed text-teal-800">
          The Analyse page runs the same idea interactively: upload an image or pick a sample,
          watch the pipeline, and toggle the heatmap on and off with an opacity slider.
        </p>
        <Link
          href="/analyse"
          className="mt-4 inline-block rounded-xl bg-teal-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-teal-700"
        >
          Open the analyser →
        </Link>
      </section>
    </div>
  );
}
