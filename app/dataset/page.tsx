import type { Metadata } from "next";
import { Disclaimer } from "@/components/Disclaimer";
import { DonutChart } from "@/components/charts";
import { LESION_CLASSES, SPLIT, TOTAL_IMAGES, classShare } from "@/lib/classes";

const CHARACTER_STYLE: Record<string, string> = {
  Benign: "bg-emerald-100 text-emerald-800",
  Malignant: "bg-red-100 text-red-800",
  "Pre-malignant": "bg-amber-100 text-amber-800",
};

export const metadata: Metadata = {
  title: "The HAM10000 Dataset",
  description:
    "The HAM10000 dermatoscopic dataset in numbers: seven lesion classes, their real published distribution, and why the class imbalance matters. Research demo — not a medical diagnosis.",
};

export default function DatasetPage() {
  const maxCount = Math.max(...LESION_CLASSES.map((c) => c.count));
  return (
    <div className="space-y-6">
      <header className="space-y-3">
        <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">The HAM10000 dataset</h1>
        <p className="max-w-3xl leading-relaxed text-slate-600">
          HAM10000 (Human Against Machine with 10,000 training images) is a public dataset of
          dermatoscopic images collected in Austria and Australia, published by Tschandl,
          Rosendahl &amp; Kittler in 2018. It is the dataset the models here were trained and
          evaluated on. Every figure below is the real published distribution.
        </p>
        <Disclaimer compact />
      </header>

      <section className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-lg font-bold text-slate-900">Images per class</h2>
          <p className="mt-1 text-sm text-slate-500">
            Two-thirds of the dataset is a single class — melanocytic nevus. That imbalance shaped
            the whole training approach.
          </p>
          <ol className="mt-5 space-y-3">
            {[...LESION_CLASSES]
              .sort((a, b) => b.count - a.count)
              .map((c) => (
                <li key={c.code}>
                  <div className="mb-1 flex items-baseline justify-between gap-2 text-sm">
                    <span className="font-medium text-slate-700">
                      <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: c.color }} aria-hidden="true" />
                      {c.name} <span className="font-mono text-xs text-slate-400">({c.code})</span>
                    </span>
                    <span className="font-mono font-semibold text-slate-900 tabular-nums">
                      {c.count.toLocaleString()} · {classShare(c).toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-3 overflow-hidden rounded-full bg-slate-100" role="img" aria-label={`${c.name}: ${c.count} images, ${classShare(c).toFixed(1)} percent`}>
                    <div className="h-full rounded-full" style={{ width: `${(c.count / maxCount) * 100}%`, background: c.color }} />
                  </div>
                </li>
              ))}
          </ol>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-lg font-bold text-slate-900">Distribution at a glance</h2>
          <p className="mt-1 text-sm text-slate-500">
            The donut shows the same counts as shares of the full {TOTAL_IMAGES.toLocaleString()} images.
          </p>
          <div className="mt-5">
            <DonutChart />
          </div>
          <div className="mt-5 grid grid-cols-3 gap-3 text-center">
            <div className="rounded-xl bg-slate-50 px-3 py-3">
              <p className="text-xl font-extrabold text-teal-700">{SPLIT.trainCount.toLocaleString()}</p>
              <p className="text-xs text-slate-500">Training images (80.0%)</p>
            </div>
            <div className="rounded-xl bg-slate-50 px-3 py-3">
              <p className="text-xl font-extrabold text-teal-700">{SPLIT.validationCount.toLocaleString()}</p>
              <p className="text-xs text-slate-500">Validation images (10.0%)</p>
            </div>
            <div className="rounded-xl bg-slate-50 px-3 py-3">
              <p className="text-xl font-extrabold text-teal-700">{SPLIT.testCount.toLocaleString()}</p>
              <p className="text-xs text-slate-500">Test images (10.0%)</p>
            </div>
          </div>
        </div>
      </section>

      <section aria-label="Class reference cards">
        <h2 className="text-xl font-bold text-slate-900">The seven classes</h2>
        <p className="mt-1 text-sm text-slate-600">
          Plain-English descriptions — what each lesion is, and why it matters. These descriptions
          are educational, not diagnostic guidance.
        </p>
        <div className="mt-4 grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {LESION_CLASSES.map((c) => (
            <article key={c.code} className="flex flex-col rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-start justify-between gap-2">
                <span className="flex h-10 w-10 items-center justify-center rounded-xl font-mono text-sm font-bold text-white" style={{ background: c.color }}>
                  {c.code}
                </span>
                <span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${CHARACTER_STYLE[c.character]}`}>
                  {c.character}
                </span>
              </div>
              <h3 className="mt-3 text-base font-bold text-slate-900">{c.name}</h3>
              <p className="mt-1 flex-1 text-sm leading-relaxed text-slate-600">{c.description}</p>
              <p className="mt-3 border-t border-slate-100 pt-3 text-sm">
                <span className="font-mono font-bold text-slate-900 tabular-nums">{c.count.toLocaleString()}</span>
                <span className="text-slate-500"> images · {classShare(c).toFixed(1)}% of the dataset</span>
              </p>
            </article>
          ))}
          <article className="flex flex-col justify-center rounded-2xl border-2 border-dashed border-teal-300 bg-teal-50 p-5">
            <h3 className="text-base font-bold text-teal-900">Why the imbalance matters</h3>
            <p className="mt-2 text-sm leading-relaxed text-teal-800">
              A model trained naively on this data can score 67% just by always answering
              &ldquo;nevus&rdquo;. Training used class weighting and augmentation so rare but
              dangerous classes — melanoma, with only 1,113 images — were not drowned out. That is
              also why accuracy alone is a poor metric here: per-class recall matters more.
            </p>
          </article>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">Train / validation / test split</h2>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed text-slate-600">
          The dataset was split roughly 80/10/10, grouped by lesion so that no lesion
          appears in more than one part (an earlier image-level split leaked, because
          HAM10000 holds several images of the same lesion): {SPLIT.trainCount.toLocaleString()} images trained the models,{" "}
          {SPLIT.validationCount.toLocaleString()} validation images picked the best checkpoint,
          and {SPLIT.testCount.toLocaleString()} held-out test images measured the final
          accuracy. Grouping by lesion matters: without it, near-duplicate images of one
          lesion land in both training and test, and the measured accuracy flatters the model.
        </p>
        <div className="mt-4 flex h-6 overflow-hidden rounded-full" role="img" aria-label="80 percent training, 10 percent validation, 10 percent test">
          <div className="h-full bg-teal-600" style={{ width: "80%" }} />
          <div className="h-full bg-sky-400" style={{ width: "10%" }} />
          <div className="h-full bg-violet-400" style={{ width: "10%" }} />
        </div>
        <div className="mt-2 flex justify-between text-xs font-medium text-slate-500">
          <span>Train — 80% · {SPLIT.trainCount.toLocaleString()} images</span>
          <span>Validation — 10% · {SPLIT.validationCount.toLocaleString()} images</span>
          <span>Test — 10% · {SPLIT.testCount.toLocaleString()} images</span>
        </div>
      </section>
    </div>
  );
}
