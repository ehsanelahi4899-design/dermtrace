"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Disclaimer } from "@/components/Disclaimer";
import { GradCamOverlay } from "@/components/GradCamOverlay";
import { ProbabilityBars } from "@/components/ProbabilityBars";
import { SampleImageSvg } from "@/components/SampleImage";
import { demoInference, seedFromImageData, type DemoResult } from "@/lib/inference";
import {
  BackendUnreachableError,
  LESION_SITES,
  checkPatientInfo,
  liveProbabilities,
  modelAgreement,
  predictLive,
  type LiveResult,
} from "@/lib/live";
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

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(new Error("Could not read the file."));
    reader.readAsDataURL(file);
  });
}

type Source =
  | { kind: "sample"; sample: SampleImageDef }
  | { kind: "upload"; dataUrl: string; name: string; seed: string; file: File };

export default function AnalysePage() {
  const [source, setSource] = useState<Source>({ kind: "sample", sample: SAMPLE_IMAGES[0] });
  const [stage, setStage] = useState<Stage>("idle");
  const [result, setResult] = useState<DemoResult | null>(null);
  const [showHeat, setShowHeat] = useState(true);
  const [heatOpacity, setHeatOpacity] = useState(0.75);
  const [error, setError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const runId = useRef(0);
  const liveRunId = useRef(0);
  const uploadId = useRef(0);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Live-model state: the real PyTorch backend (backend/app.py).
  const [mode, setMode] = useState<"live" | "demo">("live");
  const [liveResult, setLiveResult] = useState<LiveResult | null>(null);
  const [liveRunning, setLiveRunning] = useState(false);
  const [liveError, setLiveError] = useState<string | null>(null);
  const [age, setAge] = useState("");
  const [sex, setSex] = useState<"" | "female" | "male">("");
  const [site, setSite] = useState("");

  const imageSrc = source.kind === "sample" ? sampleSvgDataUrl(source.sample) : source.dataUrl;
  const imageLabel =
    source.kind === "sample"
      ? `${source.sample.label} — procedural placeholder`
      : `Uploaded image: ${source.name}`;
  const running = stage !== "idle" && stage !== "done";
  const canRunLive = source.kind === "upload";
  // Patient info is optional, but the hybrid model needs all three
  // fields — surface what is missing instead of dropping it silently.
  const patientCheck = checkPatientInfo(age, sex, site);
  // How consistently the models answered this photo (live mode only).
  const agreement = liveResult ? modelAgreement(liveResult) : null;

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

  // Cancel any in-flight demo, live or upload run on unmount.
  useEffect(() => {
    return () => {
      runId.current += 1;
      liveRunId.current += 1;
      uploadId.current += 1;
    };
  }, []);

  /** Send the uploaded photo to the real backend and show its answer. */
  const runLive = useCallback(async () => {
    if (source.kind !== "upload") return;
    const id = ++liveRunId.current;
    setLiveError(null);
    setLiveResult(null);
    setLiveRunning(true);
    // Patient info is optional: without all three fields the API still
    // returns the image-only results, with a note instead of a hybrid one.
    const patient = checkPatientInfo(age, sex, site).patient;
    try {
      const res = await predictLive(source.file, patient);
      // The photo may have changed while the backend was working —
      // never show one photo's result under another.
      if (liveRunId.current !== id) return;
      setLiveResult(res);
    } catch (e) {
      if (liveRunId.current !== id) return;
      if (e instanceof BackendUnreachableError) {
        setLiveError(e.message);
      } else if (e instanceof Error) {
        setLiveError(e.message);
      } else {
        setLiveError("The live backend returned an unexpected error.");
      }
    } finally {
      if (liveRunId.current === id) setLiveRunning(false);
    }
  }, [source, age, sex, site]);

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
      // Only the newest image choice may win: reading/decoding is
      // async, so a slow earlier upload could otherwise finish last
      // and replace the photo (or sample) picked after it.
      const id = ++uploadId.current;
      setError(null);
      setLiveError(null);
      if (!file.type.startsWith("image/")) {
        setError("Please choose an image file (PNG, JPG or WebP).");
        return;
      }
      if (file.size > 8 * 1024 * 1024) {
        setError("That image is over 8 MB — please choose a smaller one.");
        return;
      }
      let dataUrl: string;
      let seed: string;
      try {
        dataUrl = await readFileAsDataUrl(file);
        seed = await seedForUpload(dataUrl);
      } catch {
        // A corrupt or undecodable image used to reject here with no
        // feedback — the upload silently failed. Tell the user instead,
        // unless a newer image choice has already superseded this one.
        if (uploadId.current === id) {
          setError("Could not read that image — please try another file.");
        }
        return;
      }
      if (uploadId.current !== id) return; // a newer choice superseded this upload
      runId.current += 1; // cancel any in-flight demo run for the old image
      liveRunId.current += 1; // any in-flight live result is for the old photo
      setSource({ kind: "upload", dataUrl, name: file.name, seed, file });
      setResult(null);
      setLiveResult(null);
      setLiveRunning(false);
      setStage("idle");
    },
    [seedForUpload],
  );

  const pickSample = useCallback(
    (sample: SampleImageDef) => {
      uploadId.current += 1; // a pending upload must not replace this sample
      liveRunId.current += 1; // any in-flight live result is for the old photo
      setError(null);
      setLiveError(null);
      setSource({ kind: "sample", sample });
      setLiveResult(null);
      setLiveRunning(false);
      void runAnalysis(`sample:${sample.id}`);
    },
    [runAnalysis],
  );

  const rerunDemo = useCallback(() => {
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
          Upload a skin image and run it through the real trained models (live backend), or try
          the labelled demo simulation when the backend is not running. The live models are the
          trained ResNet-50, ResNet-18, VGG16 and InceptionV3, plus the hybrid model when
          you add patient information.
        </p>
        <Disclaimer />
      </header>

      {/* Mode toggle */}
      <div
        role="group"
        aria-label="Analysis mode"
        className="flex max-w-md overflow-hidden rounded-xl border border-slate-300 text-sm font-semibold"
      >
        <button
          type="button"
          onClick={() => setMode("live")}
          aria-pressed={mode === "live"}
          className={`flex-1 px-4 py-2.5 ${mode === "live" ? "bg-teal-600 text-white" : "bg-white text-slate-700 hover:bg-slate-50"}`}
        >
          Live model — real predictions
        </button>
        <button
          type="button"
          onClick={() => setMode("demo")}
          aria-pressed={mode === "demo"}
          className={`flex-1 px-4 py-2.5 ${mode === "demo" ? "bg-teal-600 text-white" : "bg-white text-slate-700 hover:bg-slate-50"}`}
        >
          Demo simulation
        </button>
      </div>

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
                {mode === "live" ? (
                  <button
                    type="button"
                    onClick={() => void runLive()}
                    disabled={!canRunLive || liveRunning}
                    className="rounded-xl bg-slate-900 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-slate-700 disabled:opacity-50"
                  >
                    {liveRunning ? "Contacting live model…" : "Run live model"}
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={rerunDemo}
                    disabled={running}
                    className="rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 transition hover:border-teal-300 hover:text-teal-800 disabled:opacity-50"
                  >
                    {running ? "Analysing…" : "Run demo simulation"}
                  </button>
                )}
              </div>
              {mode === "live" && !canRunLive && (
                <p className="text-xs text-slate-500">
                  The live model needs a real uploaded photo — the built-in samples are procedural
                  placeholders, so upload an image to use it.
                </p>
              )}
              <p className="text-xs text-slate-500">
                Drag &amp; drop an image here, or use the button. In live mode the photo is sent
                to the backend on your own machine (see the note below); in demo mode nothing
                leaves your browser.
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

          {/* Patient info — used by the hybrid model in live mode */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-sm font-bold text-slate-900">Patient information (optional)</h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-500">
              The hybrid model uses the photo <em>and</em> patient information. Give all three
              fields to get its result; otherwise you still get the four image-only models.
            </p>
            <div className="mt-3 grid grid-cols-3 gap-3">
              <label className="block text-xs font-medium text-slate-600">
                Age
                <input
                  type="number"
                  min={0}
                  max={120}
                  value={age}
                  onChange={(e) => setAge(e.target.value)}
                  placeholder="e.g. 55"
                  className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-2 text-sm text-slate-900"
                />
              </label>
              <label className="block text-xs font-medium text-slate-600">
                Sex
                <select
                  value={sex}
                  onChange={(e) => setSex(e.target.value as "" | "female" | "male")}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-sm text-slate-900"
                >
                  <option value="">—</option>
                  <option value="female">Female</option>
                  <option value="male">Male</option>
                </select>
              </label>
              <label className="block text-xs font-medium text-slate-600">
                Lesion site
                <select
                  value={site}
                  onChange={(e) => setSite(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-sm text-slate-900"
                >
                  <option value="">—</option>
                  {LESION_SITES.filter((s) => s !== "unknown").map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            {patientCheck.message && (
              <p
                aria-live="polite"
                className={`mt-3 rounded-lg px-3 py-2 text-xs font-medium ${
                  patientCheck.patient
                    ? "bg-teal-50 text-teal-800"
                    : "bg-amber-50 text-amber-800"
                }`}
              >
                {patientCheck.message}
              </p>
            )}
          </div>

          <div>
            <h2 className="mb-2 text-sm font-semibold text-slate-800">
              Or try a built-in sample <span className="font-normal text-slate-500">(procedural placeholders, not real lesions — demo mode only)</span>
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

          {/* Pipeline steps (demo mode) / live explainer (live mode) */}
          {mode === "demo" ? (
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm" aria-live="polite">
              <h2 className="text-sm font-bold text-slate-900">Demo inference pipeline</h2>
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
                <p className="mt-3 text-xs text-slate-500">Pick a sample or upload an image, then run the demo simulation.</p>
              )}
            </div>
          ) : (
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <h2 className="text-sm font-bold text-slate-900">How the live model works</h2>
              <p className="mt-2 text-sm leading-relaxed text-slate-600">
                Your photo is sent to the Flask backend on this machine
                (<code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs">backend/app.py</code>),
                which runs the trained PyTorch models and returns real predictions, real Grad-CAM
                heatmaps and — when you give age, sex and lesion site — the hybrid result. The
                backend must be running first:{" "}
                <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs">cd backend &amp;&amp; python app.py</code>
              </p>
            </div>
          )}
        </section>

        {/* Right: results */}
        <section aria-label="Analysis results" className="space-y-4">
          {mode === "live" ? (
            <>
              {liveRunning && (
                <div className="space-y-4" aria-label="Live analysis in progress">
                  <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                    <div className="skeleton-shimmer h-6 w-2/3 rounded" />
                    <div className="skeleton-shimmer mt-3 h-4 w-1/2 rounded" />
                    <div className="skeleton-shimmer mt-4 h-2.5 w-full rounded-full" />
                    <div className="skeleton-shimmer mt-2 h-2.5 w-5/6 rounded-full" />
                  </div>
                  <div className="skeleton-shimmer aspect-square w-full rounded-2xl" />
                  <p className="text-center text-sm text-slate-500">Contacting the live model…</p>
                </div>
              )}

              {!liveRunning && liveError && (
                <div className="rounded-2xl border border-red-200 bg-red-50 p-5 shadow-sm" role="alert">
                  <p className="font-bold text-red-900">Live backend not connected</p>
                  <p className="mt-1 font-mono text-sm leading-relaxed text-red-800">{liveError}</p>
                  <button
                    type="button"
                    onClick={() => setMode("demo")}
                    className="mt-3 rounded-xl bg-red-700 px-4 py-2 text-sm font-semibold text-white transition hover:bg-red-800"
                  >
                    Run demo simulation instead
                  </button>
                </div>
              )}

              {!liveRunning && liveResult && (
                <div className="animate-slide-up space-y-4">
                  <div className="rounded-2xl border border-teal-200 bg-white p-5 shadow-sm">
                    <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Live prediction — {liveResult.main.model} (real model)
                    </p>
                    <p className="mt-1 text-2xl font-extrabold text-slate-900">{liveResult.main.label}</p>
                    <p className="mt-1 text-sm text-slate-600">
                      Confidence{" "}
                      <span className="font-mono font-bold text-teal-700 tabular-nums">
                        {liveResult.main.confidence.toFixed(1)}%
                      </span>{" "}
                      · measured test accuracy 81.0% on 1,019 images
                    </p>
                  </div>

                  <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                    <h2 className="mb-3 text-sm font-bold text-slate-900">Photo vs Grad-CAM heatmap (real)</h2>
                    <div className="grid grid-cols-2 gap-3">
                      <figure>
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={liveResult.original_uri} alt="Uploaded lesion photo" className="aspect-square w-full rounded-xl border border-slate-200 object-cover" />
                        <figcaption className="mt-1 text-center text-xs font-medium text-slate-600">Original photo</figcaption>
                      </figure>
                      <figure>
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={liveResult.overlay_uri} alt="Grad-CAM heatmap overlay from ResNet-50" className="aspect-square w-full rounded-xl border border-slate-200 object-cover" />
                        <figcaption className="mt-1 text-center text-xs font-medium text-slate-600">Grad-CAM heatmap — where ResNet-50 looked</figcaption>
                      </figure>
                    </div>
                    <p className="mt-2 text-xs leading-relaxed text-slate-500">
                      The heatmap comes from real gradients of the trained ResNet-50 model, not a
                      drawn overlay. Red areas are where the model looked most.
                    </p>
                  </div>

                  <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                    <h2 className="mb-3 text-sm font-bold text-slate-900">Probability distribution — all 7 classes (ResNet-50)</h2>
                    <ProbabilityBars probabilities={liveProbabilities(liveResult)} />
                  </div>

                  <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                    <h2 className="mb-3 text-sm font-bold text-slate-900">Model comparison</h2>
                    {agreement && agreement.total > 0 && (
                      <p className="mb-3 rounded-lg bg-teal-50 px-3 py-2 text-sm leading-relaxed text-teal-900">
                        <strong>
                          {agreement.agreeing} of {agreement.total} image-only models agree
                        </strong>{" "}
                        on {liveResult.main.label}
                        {agreement.dissenting.length > 0 && (
                          <>
                            {" "}—{" "}
                            {agreement.dissenting
                              .map((d) => `${d.model} predicted ${d.label} instead`)
                              .join("; ")}
                          </>
                        )}
                        {agreement.hybridAgrees !== null && (
                          <>
                            {". The hybrid model "}
                            {agreement.hybridAgrees
                              ? "agrees with the main model"
                              : "chose a different class from the main model"}
                          </>
                        )}
                        . Agreement shows the models are consistent with each other, not that
                        the answer is correct.
                      </p>
                    )}
                    <div className="grid gap-3 sm:grid-cols-2">
                      {liveResult.comparison.map((c) => (
                        <div key={c.model} className="rounded-xl border border-slate-200 bg-slate-50 p-4">
                          <p className="text-sm font-bold text-slate-900">{c.model}</p>
                          <p className="mt-1 text-sm text-slate-700">
                            {c.label} ·{" "}
                            <span className="font-mono font-semibold tabular-nums">{c.confidence.toFixed(1)}%</span>
                          </p>
                          <p className="mt-1 text-xs text-slate-500">
                            Measured test accuracy {c.test_accuracy.toFixed(1)}% (n = 1,019)
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                    <h2 className="mb-3 text-sm font-bold text-slate-900">Hybrid model — image + patient information</h2>
                    {liveResult.hybrid ? (
                      <div>
                        <p className="text-lg font-extrabold text-slate-900">
                          {liveResult.hybrid.label} ·{" "}
                          <span className="font-mono text-teal-700 tabular-nums">
                            {liveResult.hybrid.confidence.toFixed(1)}%
                          </span>
                        </p>
                        <p className="mt-1 text-sm text-slate-600">
                          {liveResult.hybrid.note} Live hybrid model (layer4 unfrozen).
                        </p>
                      </div>
                    ) : (
                      <p className="text-sm leading-relaxed text-slate-600">
                        {liveResult.hybrid_note ?? "No hybrid result for this photo."}
                      </p>
                    )}
                  </div>
                </div>
              )}

              {!liveRunning && !liveResult && !liveError && (
                <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center shadow-sm">
                  <p className="text-4xl" aria-hidden="true">🔍</p>
                  <p className="mt-3 font-semibold text-slate-800">No live analysis yet</p>
                  <p className="mx-auto mt-1 max-w-sm text-sm text-slate-500">
                    Upload a photo on the left — with age, sex and lesion site if you want the
                    hybrid result — then run the live model.
                  </p>
                </div>
              )}
            </>
          ) : (
            <>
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
                    <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Demo simulation — not a real model result</p>
                    <p className="mt-1 text-2xl font-extrabold text-slate-900">{result.predicted.name}</p>
                    <p className="mt-1 text-sm text-slate-600">
                      Confidence{" "}
                      <span className="font-mono font-bold text-teal-700 tabular-nums">
                        {(result.predicted.probability * 100).toFixed(1)}%
                      </span>{" "}
                      · simulated from this image&apos;s pixels (seed {result.seed})
                    </p>
                    <p className="mt-2 text-xs leading-relaxed text-slate-500">
                      This is a deterministic demo output, not a diagnosis and not a real model.
                      The same image always gives the same result; a different image gives a
                      different one.
                    </p>
                  </div>

                  <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                    <h2 className="mb-3 text-sm font-bold text-slate-900">Probability distribution — all 7 classes (simulated)</h2>
                    <ProbabilityBars probabilities={result.probabilities} />
                  </div>

                  <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h2 className="text-sm font-bold text-slate-900">Grad-CAM-style heatmap (simulated)</h2>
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
                      Red areas are where the demo model &ldquo;looked&rdquo; most. In the real model
                      this came from Grad-CAM gradients; here the focus is derived from the same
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
                    Choose a sample image on the left — or upload your own — and run the demo
                    simulation to see the prediction, probabilities and Grad-CAM-style heatmap.
                  </p>
                </div>
              )}
            </>
          )}

          <details className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <summary className="cursor-pointer text-sm font-bold text-slate-900">How this page works</summary>
            <div className="mt-3 space-y-2 text-sm leading-relaxed text-slate-600">
              <p>
                <strong className="text-slate-900">Live model:</strong> your photo is sent to the
                Flask backend (<code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs">backend/app.py</code>),
                which runs the real trained PyTorch models and returns real predictions, real
                Grad-CAM heatmaps and the hybrid result when patient information is supplied.
              </p>
              <p>
                <strong className="text-slate-900">Demo simulation:</strong>{" "}
                <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs">demoInference</code>{" "}
                in <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs">lib/inference.ts</code>{" "}
                derives a deterministic probability distribution from a seed: for uploads, a hash
                of downsampled pixel values; for samples, the sample id. Same image → same result,
                every time. The heatmap is a smooth radial-gradient overlay blended over the image
                in the browser — a visual stand-in for Grad-CAM, not a gradient computation.
              </p>
              <p>Nothing shown here is a medical diagnosis.</p>
            </div>
          </details>
        </section>
      </div>
    </div>
  );
}
