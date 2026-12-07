import { ConfusionMatrix, LineChart } from "@/components/charts";
import { Disclaimer } from "@/components/Disclaimer";
import {
  HEADLINE,
  PER_CLASS_METRICS,
  TRAINING_HISTORY,
  improvementOverBaseline,
  macroF1,
} from "@/lib/training";

const ARCHITECTURE = [
  { name: "Input", detail: "224 × 224 × 3 RGB image" },
  { name: "Conv block ×3", detail: "Conv 3×3 · ReLU · MaxPool · BatchNorm" },
  { name: "Conv block ×2", detail: "Conv 3×3 · ReLU · MaxPool · Dropout 0.3" },
  { name: "Global average pooling", detail: "Feature maps → 256-d vector" },
  { name: "Dense", detail: "128 units · ReLU · Dropout 0.5" },
  { name: "Softmax output", detail: "7 units · one per lesion class" },
];

export default function ModelPage() {
  return (
    <div className="space-y-6">
      <header className="space-y-3">
        <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">Model &amp; training</h1>
        <p className="max-w-3xl leading-relaxed text-slate-600">
          The thesis model is a convolutional neural network built in TensorFlow/Keras, trained on
          HAM10000 with augmentation and class weighting. This dashboard shows its architecture,
          how training progressed, and where it still makes mistakes.
        </p>
        <Disclaimer compact />
      </header>

      <section aria-label="Headline results" className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {[
          { value: `${Math.round(HEADLINE.valAccuracy * 100)}%`, label: "Validation accuracy (epoch 15)" },
          { value: `+${improvementOverBaseline()} pts`, label: "Above baseline model (77%)" },
          { value: macroF1(PER_CLASS_METRICS).toFixed(2), label: "Macro-average F1" },
          { value: `${HEADLINE.epochs} epochs`, label: "Training run · Adam, lr 0.001" },
        ].map((s) => (
          <div key={s.label} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <p className="text-3xl font-extrabold text-teal-700">{s.value}</p>
            <p className="mt-1 text-sm text-slate-600">{s.label}</p>
          </div>
        ))}
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">CNN architecture</h2>
        <p className="mt-1 text-sm text-slate-500">
          A compact convolutional network: stacked convolution blocks learn edges, then textures,
          then lesion-level patterns, before a dense head classifies into seven classes.
        </p>
        <ol className="mt-5 flex flex-col gap-2 lg:flex-row lg:items-stretch">
          {ARCHITECTURE.map((layer, i) => (
            <li key={layer.name} className="flex flex-1 items-stretch gap-2">
              <div className="flex-1 rounded-xl border border-teal-200 bg-teal-50 px-4 py-3 text-center">
                <p className="text-sm font-bold text-teal-900">{layer.name}</p>
                <p className="mt-1 text-xs leading-relaxed text-teal-800">{layer.detail}</p>
              </div>
              {i < ARCHITECTURE.length - 1 && (
                <span aria-hidden="true" className="hidden self-center text-lg font-bold text-teal-400 lg:block">
                  →
                </span>
              )}
            </li>
          ))}
        </ol>
        <p className="mt-4 text-sm leading-relaxed text-slate-600">
          Training used the Adam optimiser, categorical cross-entropy loss, early stopping on
          validation loss, and augmentation (rotations, flips, brightness shifts) to stretch the
          8,012 training images further. Class weights compensated for the imbalance described on
          the dataset page.
        </p>
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-lg font-bold text-slate-900">Accuracy over training</h2>
          <p className="mt-1 text-sm text-slate-500">
            Training accuracy climbs steadily; validation accuracy follows and plateaus at 89% —
            the gap between the two stays small, so the model generalises rather than memorising.
          </p>
          <div className="mt-4">
            <LineChart
              yMax={1}
              yLabel="Accuracy"
              formatY={(v) => `${Math.round(v * 100)}%`}
              series={[
                { label: "Training accuracy", color: "#0d9488", values: TRAINING_HISTORY.map((e) => e.trainAccuracy) },
                { label: "Validation accuracy", color: "#2563eb", dashed: true, values: TRAINING_HISTORY.map((e) => e.valAccuracy) },
              ]}
            />
          </div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-lg font-bold text-slate-900">Loss over training</h2>
          <p className="mt-1 text-sm text-slate-500">
            Both losses fall together. Validation loss flattens around epoch 12 — the point where
            early stopping would have fired if training had continued.
          </p>
          <div className="mt-4">
            <LineChart
              yMax={2}
              yLabel="Loss"
              formatY={(v) => v.toFixed(1)}
              series={[
                { label: "Training loss", color: "#0d9488", values: TRAINING_HISTORY.map((e) => e.trainLoss) },
                { label: "Validation loss", color: "#dc2626", dashed: true, values: TRAINING_HISTORY.map((e) => e.valLoss) },
              ]}
            />
          </div>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">Per-class performance</h2>
        <p className="mt-1 text-sm text-slate-500">
          Precision: of the images the model called this class, how many really were it. Recall:
          of the images that really were this class, how many the model found. Support is the
          number of validation images.
        </p>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[560px] text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-500">
                <th scope="col" className="py-2 pr-2 font-semibold">Class</th>
                <th scope="col" className="py-2 pr-2 text-right font-semibold">Precision</th>
                <th scope="col" className="py-2 pr-2 text-right font-semibold">Recall</th>
                <th scope="col" className="py-2 pr-2 text-right font-semibold">F1</th>
                <th scope="col" className="py-2 text-right font-semibold">Support</th>
              </tr>
            </thead>
            <tbody>
              {PER_CLASS_METRICS.map((m) => (
                <tr key={m.code} className="border-b border-slate-100 last:border-0">
                  <th scope="row" className="py-2.5 pr-2 font-medium text-slate-900">
                    {m.name} <span className="font-mono text-xs text-slate-400">({m.code})</span>
                  </th>
                  <td className="py-2.5 pr-2 text-right font-mono tabular-nums">{m.precision.toFixed(2)}</td>
                  <td className="py-2.5 pr-2 text-right font-mono tabular-nums">{m.recall.toFixed(2)}</td>
                  <td className="py-2.5 pr-2 text-right font-mono font-semibold tabular-nums">{m.f1.toFixed(2)}</td>
                  <td className="py-2.5 text-right font-mono tabular-nums">{m.support.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-sm leading-relaxed text-slate-600">
          The pattern is the dataset in miniature: the common nevus class scores 0.94 F1, while
          actinic keratosis (0.68) and dermatofibroma (0.70) — the rarest classes — lag behind.
          Melanoma recall of 0.74 is the number that matters most clinically: roughly one in four
          melanomas was missed, which is why a model like this can only ever assist a clinician,
          never replace one.
        </p>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">Confusion matrix</h2>
        <p className="mt-1 text-sm text-slate-500">
          Where do the errors go? Mostly between lookalikes: melanoma confused with nevus,
          actinic keratosis with benign keratosis. The diagonal — correct predictions — dominates
          every row.
        </p>
        <div className="mt-4">
          <ConfusionMatrix />
        </div>
      </section>
    </div>
  );
}
