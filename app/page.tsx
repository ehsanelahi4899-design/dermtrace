import Link from "next/link";
import { Disclaimer } from "@/components/Disclaimer";
import { SampleImageSvg } from "@/components/SampleImage";
import { SAMPLE_IMAGES } from "@/lib/samples";
import { BEST_MODEL, improvementOverBaseline } from "@/lib/training";

const STATS = [
  { value: `${(BEST_MODEL.testAccuracy * 100).toFixed(1)}%`, label: "Hybrid test accuracy (n = 1,019)" },
  { value: "10,015", label: "HAM10000 images" },
  { value: "7", label: "Lesion classes" },
  { value: `+${improvementOverBaseline()} pts`, label: "Above majority-class baseline (67.5%)" },
];

const FEATURES = [
  {
    href: "/analyse",
    title: "Analyse an image",
    body: "Upload a photo or pick a sample, run the real trained models (or the labelled demo simulation when the backend is not running), and see the predicted class, full probability distribution and a real Grad-CAM heatmap.",
    cta: "Try the analyser →",
  },
  {
    href: "/dataset",
    title: "Explore the dataset",
    body: "HAM10000 in numbers: 10,015 dermatoscopic images across seven classes, from 6,705 melanocytic nevi to just 115 dermatofibromas — and why that imbalance matters.",
    cta: "Explore HAM10000 →",
  },
  {
    href: "/model",
    title: "Model & training",
    body: "The CNN architecture, training accuracy/loss curves, per-class precision, recall and F1, and a confusion matrix showing where the model still confuses similar lesions.",
    cta: "See the model →",
  },
  {
    href: "/grad-cam",
    title: "Grad-CAM explainability",
    body: "A model that says “melanoma, 82%” is not enough. Grad-CAM highlights the pixels that drove the prediction — so a clinician can check whether it looked at the right thing.",
    cta: "How Grad-CAM works →",
  },
];

export default function Home() {
  return (
    <div className="space-y-10">
      <section className="grid items-center gap-8 lg:grid-cols-[1.15fr_0.85fr]">
        <div className="animate-slide-up space-y-5">
          <p className="inline-flex items-center gap-2 rounded-full border border-teal-200 bg-teal-50 px-3 py-1 text-xs font-semibold text-teal-800">
            MSc thesis project · Ulster University · Distinction
          </p>
          <h1 className="text-4xl font-extrabold leading-tight tracking-tight text-slate-900 sm:text-5xl">
            Skin lesion classification, <span className="text-teal-600">explained by the model itself.</span>
          </h1>
          <p className="max-w-xl text-lg leading-relaxed text-slate-600">
            DermTrace presents my MSc research: a convolutional neural network trained on the
            HAM10000 dataset to classify seven types of skin lesion — with Grad-CAM heatmaps so
            every prediction can be inspected, not just trusted.
          </p>
          <div className="flex flex-wrap gap-3">
            <Link
              href="/analyse"
              className="rounded-xl bg-teal-600 px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-teal-700"
            >
              Analyse an image →
            </Link>
            <Link
              href="/model"
              className="rounded-xl border border-slate-300 bg-white px-5 py-3 text-sm font-semibold text-slate-700 transition hover:border-teal-300 hover:text-teal-800"
            >
              See how it was trained
            </Link>
          </div>
          <Disclaimer compact />
        </div>
        <div className="relative">
          <div className="overflow-hidden rounded-2xl border border-slate-200 shadow-lg">
            <SampleImageSvg sample={SAMPLE_IMAGES[0]} className="aspect-square w-full" />
          </div>
          <div className="absolute bottom-4 left-4 rounded-xl bg-white/95 px-4 py-3 shadow-lg backdrop-blur">
            <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Best measured result</p>
            <p className="text-sm font-bold text-slate-900">Hybrid model · 82.7% test accuracy</p>
            <p className="text-xs text-slate-500">Measured on 1,019 held-out images — see the Model page</p>
          </div>
          <p className="mt-2 text-xs text-slate-500">
            Procedural placeholder image, not a real lesion photograph.
          </p>
        </div>
      </section>

      <section aria-label="Thesis headline stats" className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {STATS.map((s) => (
          <div key={s.label} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <p className="text-3xl font-extrabold text-teal-700">{s.value}</p>
            <p className="mt-1 text-sm text-slate-600">{s.label}</p>
          </div>
        ))}
      </section>

      <section className="grid gap-4 md:grid-cols-2">
        {FEATURES.map((f) => (
          <Link
            key={f.href}
            href={f.href}
            className="group rounded-2xl border border-slate-200 bg-white p-6 shadow-sm transition hover:-translate-y-0.5 hover:border-teal-300 hover:shadow-md"
          >
            <h2 className="text-lg font-bold text-slate-900 group-hover:text-teal-700">{f.title}</h2>
            <p className="mt-2 text-sm leading-relaxed text-slate-600">{f.body}</p>
            <p className="mt-3 text-sm font-semibold text-teal-700">{f.cta}</p>
          </Link>
        ))}
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
        <h2 className="text-xl font-bold text-slate-900">About the thesis</h2>
        <div className="mt-3 space-y-3 text-sm leading-relaxed text-slate-600 sm:text-base">
          <p>
            Early detection is the single biggest factor in skin cancer outcomes, but specialist
            dermatology is scarce and visual diagnosis is hard — even trained clinicians disagree
            on borderline lesions. My MSc thesis (Computer Science, Data Science, Ulster
            University, awarded with Distinction) asked whether a deep learning model could help:
            a convolutional neural network trained on the HAM10000 dataset of 10,015
            dermatoscopic images, classifying each image into one of seven lesion types.
          </p>
          <p>
            The thesis reported <strong className="text-slate-900">89% validation accuracy</strong>.
            Rebuilding the work from scratch in PyTorch — after the original data was lost —
            measured <strong className="text-slate-900">82.7% test accuracy</strong> for the
            hybrid model (image plus patient information: age, sex, lesion site; layer4
            unfrozen) and{" "}
            <strong className="text-slate-900">81.0%</strong> for the best image-only model,
            ResNet-50, on 1,019 held-out test images (lesion-grouped split, so no lesion appears in both training and test). The 89% headline was not reproduced, and
            this site says so plainly: the measured numbers are the ones that count. Just as
            important, every prediction was paired with a Grad-CAM heatmap, so the model shows
            its working.
          </p>
          <p className="text-sm">
            This site is the interactive companion to that research — rebuilt as a Next.js +
            TypeScript app with a real Flask + PyTorch backend. The Analyse page can run the
            live trained models when the backend is running, or a clearly-labelled demo
            simulation when it is not. Neither is a diagnosis.
          </p>
        </div>
        <dl className="mt-5 grid gap-3 text-sm sm:grid-cols-3">
          {[
            ["Author", "Ehsan Elahi"],
            ["Degree", "MSc Computer Science (Data Science)"],
            ["Thesis stack", "Python · TensorFlow/Keras · NumPy · Pandas · Docker"],
          ].map(([term, value]) => (
            <div key={term} className="rounded-xl bg-slate-50 px-4 py-3">
              <dt className="text-xs font-semibold uppercase tracking-wide text-slate-500">{term}</dt>
              <dd className="mt-1 font-medium text-slate-900">{value}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  );
}
