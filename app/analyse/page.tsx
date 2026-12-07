"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Disclaimer } from "@/components/Disclaimer";
import { GradCamOverlay } from "@/components/GradCamOverlay";
import { ProbabilityBars } from "@/components/ProbabilityBars";
import { SampleImageSvg } from "@/components/SampleImage";
import { demoInference, seedFromImageData, type DemoResult } from "@/lib/inference";
import { SAMPLE_IMAGES, sampleSvgDataUrl, type SampleImageDef } from "@/lib/samples";

type Stage = "idle" | "preprocess" | "cnn" | "softmax" | "gradcam" | "done";

const STAGES: { id: Stage; label: string; detail: string }[] = [
  { id: "preprocess", label: "Preprocess", detail: "Resize to 224×224 · normalise pixels · augment off" },
  { id: "cnn", label: "CNN forward pass", detail: "Convolutional blocks extract lesion features" },
  { id: "softmax", label: "Softmax", detail: "Dense layer scores converted to 7-class probabilities" },
  { id: "gradcam", label: "Grad-CAM", detail: "Class gradients weight the final feature maps → heatmap" },
];

const STAGE_ORDER: Stage[] = ["preprocess", "cnn", "softmax", "gradcam"];

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

type Source =
  | { kind: "sample"; sample: SampleImageDef }
  | { kind: "upload"; dataUrl: string; name: string; seed: string };

export default function AnalysePage() {
  const [source, setSource] = useState<Source>({ kind: "sample", sample: SAMPLE_IMAGES[0] });
  const [stage, setStage] = useState<Stage>("idle");
  const [result, setResult] = useState<DemoResult | null>(null);
  const [showHeat, setShowHeat] = useState(true);
  const [heatOpacity, setHeatOpacity] = useState(0.75);
  const [error, setError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const runId = useRef(0);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const imageSrc = source.kind === "sample" ? sampleSvgDataUrl(source.sample) : source.dataUrl;
  const imageLabel =
    source.kind === "sample"
      ? `${source.sample.label} — procedural placeholder`
      : `Uploaded image: ${source.name}`;
  const running = stage !== "idle" && stage !== "done";

  const runAnalysis = useCallback(async (seedInput: string) => {
    const id = ++runId.current;
    setResult(null);
    setStage("preprocess");
    for (const s of STAGE_ORDER) {
      if (runId.current !== id) return; // a newer run superseded this one
      setStage(s);
      await sleep(s === "cnn" ? 900 : 650);
    }
    if (runId.current !== id) return;
    setResult(demoInference(seedInput));
    setStage("done");
  }, []);

  // Cancel any in-flight run on unmount.
  useEffect(() => {
    return () => {
      runId.current += 1;
    };
  }, []);

  const seedForUpload = useCallback(async (dataUrl: string): Promise<string> => {
    const img = new Image();
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("Could not read the image file."));
      img.src = dataUrl;
    });
    const canvas = document.createElement("canvas");
    const size = 32;
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    if (!ctx) return `upload:${dataUrl.length}`;
    ctx.drawImage(img, 0, 0, size, size);
    const pixels = ctx.getImageData(0, 0, size, size);
    return seedFromImageData(pixels.data, size, size);
  }, []);

  const handleFile = useCallback(
    async (file: File) => {
      setError(null);
      if (!file.type.startsWith("image/")) {
        setError("Please choose an image file (PNG, JPG or WebP).");
        return;
      }
      if (file.size > 8 * 1024 * 1024) {
        setError("That image is over 8 MB — please choose a smaller one.");
        return;
      }
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result as string);
        reader.onerror = () => reject(new Error("Could not read the file."));
        reader.readAsDataURL(file);
      });
      const seed = await seedForUpload(dataUrl);
      setSource({ kind: "upload", dataUrl, name: file.name, seed });
      void runAnalysis(seed);
    },
    [runAnalysis, seedForUpload],
  );

  const pickSample = useCallback(
    (sample: SampleImageDef) => {
      setError(null);
      setSource({ kind: "sample", sample });
      void runAnalysis(`sample:${sample.id}`);
    },
    [runAnalysis],
  );

  const rerun = useCallback(() => {
    setError(null);
    const seed = source.kind === "sample" ? `sample:${source.sample.id}` : source.seed;
    void runAnalysis(seed);
  }, [runAnalysis, source]);

  const stageIndex = (s: Stage) => (s === "idle" ? -1 : s === "done" ? STAGE_ORDER.length : STAGE_ORDER.indexOf(s));

  return (
    <div className="space-y-6">
      <header className="space-y-3">
        <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">Analyse an image</h1>
        <p className="max-w-3xl leading-relaxed text-slate-600">
          Upload a skin image or pick a built-in sample, then run the demo pipeline. You will see
          each step — preprocessing, the CNN forward pass, softmax probabilities and the Grad-CAM
          heatmap — exactly as the thesis model produced them.
        </p>
        <Disclaimer />
      </header>

      <div className="grid gap-6 lg:grid-cols-[0.9fr_1.1fr]">
        {/* Left: input */}
        <section aria-label="Choose an image" className="space-y-4">
          <div
            className={`rounded-2xl border-2 border-dashed bg-white p-5 transition ${
              dragOver ? "border-teal-500 bg-teal-50" : "border-slate-300"
            }`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              const file = e.dataTransfer.files?.[0];
              if (file) void handleFile(file);
            }}
          >
            <div className="flex flex-col items-center gap-3 text-center">
              <div className="overflow-hidden rounded-xl border border-slate-200">
                {source.kind === "sample" ? (
                  <SampleImageSvg sample={source.sample} className="h-44 w-44" />
                ) : (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img src={source.dataUrl} alt={imageLabel} className="h-44 w-44 object-cover" />
                )}
              </div>
              <p className="text-sm font-medium text-slate-700">{imageLabel}</p>
              <div className="flex flex-wrap justify-center gap-2">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="rounded-xl bg-teal-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-teal-700"
                >
                  Upload an image
                </button>
                <button
                  type="button"
                  onClick={rerun}
                  disabled={running}
                  className="rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 transition hover:border-teal-300 hover:text-teal-800 disabled:opacity-50"
                >
                  {running ? "Analysing…" : "Run analysis"}
                </button>
              </div>
              <p className="text-xs text-slate-500">
                Drag &amp; drop an image here, or use the button. Images stay in your browser —
                nothing is uploaded to a server.
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                aria-label="Upload a skin image"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void handleFile(file);
                  e.target.value = "";
                }}
              />
              {error && (
                <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-800">
                  {error}
                </p>
              )}
            </div>
          </div>

          <div>
            <h2 className="mb-2 text-sm font-semibold text-slate-800">
              Or try a built-in sample <span className="font-normal text-slate-500">(procedural placeholders, not real lesions)</span>
            </h2>
            <div className="grid grid-cols-3 gap-2 sm:grid-cols-6" role="group" aria-label="Sample images">
              {SAMPLE_IMAGES.map((s) => {
                const active = source.kind === "sample" && source.sample.id === s.id;
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => pickSample(s)}
                    aria-pressed={active}
                    className={`overflow-hidden rounded-xl border-2 transition ${
                      active ? "border-teal-600 ring-2 ring-teal-200" : "border-slate-200 hover:border-teal-300"
                    }`}
                  >
                    <SampleImageSvg sample={s} className="aspect-square w-full" title={`${s.label} — procedural placeholder`} />
                    <span className="block bg-white py-1 text-center text-xs font-medium text-slate-700">{s.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Pipeline steps */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm" aria-live="polite">
            <h2 className="text-sm font-bold text-slate-900">Inference pipeline</h2>
            <ol className="mt-3 space-y-3">
              {STAGES.map((s, i) => {
                const current = stageIndex(stage);
                const state = stage === "done" || current > i ? "complete" : current === i ? "active" : "pending";
                return (
                  <li key={s.id} className="flex items-start gap-3">
                    <span
                      aria-hidden="true"
                      className={`mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-bold ${
                        state === "complete"
                          ? "bg-teal-600 text-white"
                          : state === "active"
                            ? "bg-teal-100 text-teal-800"
                            : "bg-slate-100 text-slate-400"
                      }`}
                    >
                      {state === "complete" ? "✓" : state === "active" ? <span className="animate-pulse-dot">●</span> : i + 1}
                    </span>
                    <div>
                      <p className={`text-sm font-semibold ${state === "pending" ? "text-slate-400" : "text-slate-900"}`}>
                        {s.label}
                        {state === "active" && <span className="ml-2 text-xs font-normal text-teal-700">running…</span>}
                      </p>
                      <p className="text-xs text-slate-500">{s.detail}</p>
                    </div>
                  </li>
                );
              })}
            </ol>
            {stage === "idle" && (
              <p className="mt-3 text-xs text-slate-500">Pick a sample or upload an image, then run the analysis.</p>
            )}
          </div>
        </section>

        {/* Right: results */}
        <section aria-label="Analysis results" className="space-y-4">
          {running && (
            <div className="space-y-4" aria-label="Analysis in progress">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <div className="skeleton-shimmer h-6 w-2/3 rounded" />
                <div className="skeleton-shimmer mt-3 h-4 w-1/2 rounded" />
                <div className="skeleton-shimmer mt-4 h-2.5 w-full rounded-full" />
                <div className="skeleton-shimmer mt-2 h-2.5 w-5/6 rounded-full" />
                <div className="skeleton-shimmer mt-2 h-2.5 w-4/6 rounded-full" />
              </div>
              <div className="skeleton-shimmer aspect-square w-full rounded-2xl" />
              <p className="text-center text-sm text-slate-500">Running the demo pipeline…</p>
            </div>
          )}

          {!running && result && (
            <div className="animate-slide-up space-y-4">
              <div className="rounded-2xl border border-teal-200 bg-white p-5 shadow-sm">
                <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Demo prediction</p>
                <p className="mt-1 text-2xl font-extrabold text-slate-900">{result.predicted.name}</p>
                <p className="mt-1 text-sm text-slate-600">
                  Confidence{" "}
                  <span className="font-mono font-bold text-teal-700 tabular-nums">
                    {(result.predicted.probability * 100).toFixed(1)}%
                  </span>{" "}
                  · simulated from this image&apos;s pixels (seed {result.seed})
                </p>
                <p className="mt-2 text-xs leading-relaxed text-slate-500">
                  This is a deterministic demo output, not a diagnosis. The same image always gives
                  the same result; a different image gives a different one.
                </p>
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <h2 className="mb-3 text-sm font-bold text-slate-900">Probability distribution — all 7 classes</h2>
                <ProbabilityBars probabilities={result.probabilities} />
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-sm font-bold text-slate-900">Grad-CAM heatmap</h2>
                  <label className="flex cursor-pointer items-center gap-2 text-sm font-medium text-slate-700">
                    <input
                      type="checkbox"
                      checked={showHeat}
                      onChange={(e) => setShowHeat(e.target.checked)}
                      className="h-4 w-4 accent-teal-600"
                    />
                    Show heatmap
                  </label>
                </div>
                <div className="mt-3 overflow-hidden rounded-xl border border-slate-200">
                  <GradCamOverlay imageSrc={imageSrc} result={result} opacity={heatOpacity} showHeat={showHeat} alt={imageLabel} />
                </div>
                <label className="mt-3 block text-xs font-medium text-slate-600">
                  Heatmap opacity: {Math.round(heatOpacity * 100)}%
                  <input
                    type="range"
                    min={0.2}
                    max={1}
                    step={0.05}
                    value={heatOpacity}
                    onChange={(e) => setHeatOpacity(Number(e.target.value))}
                    className="mt-1 w-full accent-teal-600"
                    aria-label="Heatmap opacity"
                  />
                </label>
                <p className="mt-2 text-xs leading-relaxed text-slate-500">
                  Red areas are where the demo model &ldquo;looked&rdquo; most. In the real thesis
                  model this came from Grad-CAM gradients; here the focus is derived from the same
                  deterministic seed as the prediction.
                </p>
              </div>
            </div>
          )}

          {!running && !result && (
            <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center shadow-sm">
              <p className="text-4xl" aria-hidden="true">🔍</p>
              <p className="mt-3 font-semibold text-slate-800">No analysis yet</p>
              <p className="mx-auto mt-1 max-w-sm text-sm text-slate-500">
                Choose a sample image on the left — or upload your own — and run the analysis to see
                the prediction, probabilities and Grad-CAM heatmap.
              </p>
            </div>
          )}

          <details className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <summary className="cursor-pointer text-sm font-bold text-slate-900">How this demo works</summary>
            <div className="mt-3 space-y-2 text-sm leading-relaxed text-slate-600">
              <p>
                The thesis model was a CNN trained in TensorFlow on HAM10000. That trained model
                is <strong className="text-slate-900">not</strong> bundled here — instead,{" "}
                <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs">demoInference</code>{" "}
                in <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs">lib/inference.ts</code>{" "}
                derives a deterministic probability distribution from a seed: for uploads, a hash
                of downsampled pixel values; for samples, the sample id. Same image → same result,
                every time.
              </p>
              <p>
                The pipeline animation, probability bars and canvas heatmap show what the real
                model&apos;s interface looked like. The heatmap is a smooth radial-gradient overlay
                blended over the image in the browser — a visual stand-in for Grad-CAM, not a
                gradient computation.
              </p>
              <p>
                Nothing you upload leaves your browser, and no result shown here is a medical
                diagnosis.
              </p>
            </div>
          </details>
        </section>
      </div>
    </div>
  );
}
