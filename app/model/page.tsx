import { ConfusionMatrix, LineChart } from "@/components/charts";
import { Disclaimer } from "@/components/Disclaimer";
import {
  BEST_MODEL,
  FAIRNESS,
  HYBRID_HISTORY,
  MAJORITY_BASELINE,
  MODEL_RESULTS,
  PER_CLASS_METRICS,
  THESIS_HEADLINE,
  UNCERTAINTY,
  improvementOverBaseline,
  macroF1,
} from "@/lib/training";

const REBUILD_SETUP = [
  { name: "Backbones", detail: "ImageNet-pretrained ResNet-18, ResNet-50, VGG16, InceptionV3" },
  { name: "Head", detail: "7-class output layer replacing the ImageNet head" },
  { name: "Schedule", detail: "2 warmup epochs (head only) + 6 fine-tune epochs, Adam" },
  { name: "Input", detail: "224×224 for ResNet/VGG, 299×299 for InceptionV3" },
  { name: "Imbalance", detail: "Class-weighted sampling + flip/rotation/colour augmentation" },
  { name: "Hybrid", detail: "Two hybrid runs — frozen backbone, then layer4 unfrozen — each + metadata MLP (age, sex, lesion site), 6 epochs" },
];

export default function ModelPage() {
  return (
    <div className="space-y-6">
      <header className="space-y-3">
        <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">Model &amp; training</h1>
        <p className="max-w-3xl leading-relaxed text-slate-600">
          The original thesis model was a CNN built in TensorFlow/Keras. After the thesis data
          was lost, the work was rebuilt from scratch in PyTorch on HAM10000 alone: four
          image-only models plus two hybrid runs that also use patient information (age, sex,
          lesion site) — first with the backbone frozen, then with layer4 unfrozen. Every
          number below is a real measurement from that rebuild, on the
          held-out test set of 1,002 images.
        </p>
        <Disclaimer compact />
      </header>

      <section aria-label="Headline results" className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {[
          { value: `${(BEST_MODEL.testAccuracy * 100).toFixed(1)}%`, label: "Hybrid test accuracy (n = 1,002)" },
          { value: "84.6%", label: "Best image-only model — ResNet-50 (test)" },
          { value: macroF1(PER_CLASS_METRICS).toFixed(2), label: "Hybrid macro-average F1" },
          { value: "13.6 h", label: "Total CPU training, all four base models" },
        ].map((s) => (
          <div key={s.label} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <p className="text-3xl font-extrabold text-teal-700">{s.value}</p>
            <p className="mt-1 text-sm text-slate-600">{s.label}</p>
          </div>
        ))}
      </section>

      <section className="rounded-2xl border border-amber-200 bg-amber-50 p-6 shadow-sm">
        <h2 className="text-lg font-bold text-amber-900">About the 89% thesis headline — honestly</h2>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed text-amber-900">
          The thesis reported <strong>{Math.round(THESIS_HEADLINE.valAccuracy * 100)}% validation accuracy</strong>.
          The rebuild did <strong>not</strong> reproduce that: the best measured result is{" "}
          <strong>85.9% test accuracy</strong> for the hybrid model (layer4 unfrozen; the
          frozen-backbone hybrid measured 84.9%) and 84.6% for the best
          image-only model. Likely reasons: a different framework (PyTorch instead of
          TensorFlow), a different training schedule, and the original DermNet/public-doctor
          images and symptom data, which were lost with the old computer and are not in this
          rebuild. The hybrid&apos;s improvement over the image-only models —{" "}
          <strong>+{improvementOverBaseline()} points</strong> above the{" "}
          {(MAJORITY_BASELINE * 100).toFixed(1)}% majority-class baseline — is measured, not
          claimed.
        </p>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">Measured results — all six models</h2>
        <p className="mt-1 text-sm text-slate-500">
          Test accuracy on the same held-out 1,002 images. The two hybrid models are the only
          ones that see patient information as well as the photo.
        </p>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[640px] text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-500">
                <th scope="col" className="py-2 pr-2 font-semibold">Model</th>
                <th scope="col" className="py-2 pr-2 text-right font-semibold">Test accuracy</th>
                <th scope="col" className="py-2 pr-2 text-right font-semibold">Best val accuracy</th>
                <th scope="col" className="py-2 pr-2 text-right font-semibold">Macro F1</th>
                <th scope="col" className="py-2 text-right font-semibold">Training time</th>
              </tr>
            </thead>
            <tbody>
              {MODEL_RESULTS.map((m) => (
                <tr key={m.name} className="border-b border-slate-100 last:border-0">
                  <th scope="row" className="py-2.5 pr-2 font-medium text-slate-900">
                    {m.name}
                    {m.name === BEST_MODEL.name && (
                      <span className="ml-2 rounded-full bg-teal-100 px-2 py-0.5 text-[11px] font-semibold text-teal-800">
                        Best
                      </span>
                    )}
                    <span className="block text-xs font-normal text-slate-500">{m.detail}</span>
                  </th>
                  <td className="py-2.5 pr-2 text-right font-mono font-semibold tabular-nums">
                    {(m.testAccuracy * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 pr-2 text-right font-mono tabular-nums">
                    {(m.bestValAccuracy * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 pr-2 text-right font-mono tabular-nums">{m.macroF1.toFixed(3)}</td>
                  <td className="py-2.5 text-right font-mono tabular-nums">
                    {m.trainMinutes >= 60
                      ? `${Math.floor(m.trainMinutes / 60)} h ${Math.round(m.trainMinutes % 60)} min`
                      : `${Math.round(m.trainMinutes)} min`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">Rebuild setup</h2>
        <p className="mt-1 text-sm text-slate-500">
          How the six models above were trained — transfer learning from ImageNet weights,
          not from scratch.
        </p>
        <ol className="mt-5 flex flex-col gap-2 lg:flex-row lg:items-stretch">
          {REBUILD_SETUP.map((layer, i) => (
            <li key={layer.name} className="flex flex-1 items-stretch gap-2">
              <div className="flex-1 rounded-xl border border-teal-200 bg-teal-50 px-4 py-3 text-center">
                <p className="text-sm font-bold text-teal-900">{layer.name}</p>
                <p className="mt-1 text-xs leading-relaxed text-teal-800">{layer.detail}</p>
              </div>
              {i < REBUILD_SETUP.length - 1 && (
                <span aria-hidden="true" className="hidden self-center text-lg font-bold text-teal-400 lg:block">
                  →
                </span>
              )}
            </li>
          ))}
        </ol>
        <p className="mt-4 text-sm leading-relaxed text-slate-600">
          The split was stratified with seed 42: 8,012 training, 1,001 validation and 1,002
          test images. Augmentation was random horizontal/vertical flips, rotation up to ±25°
          and colour jitter, with class-weighted random sampling so the rare classes were not
          drowned out by the 6,705 nevi.
        </p>
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-lg font-bold text-slate-900">Hybrid accuracy over training</h2>
          <p className="mt-1 text-sm text-slate-500">
            Real per-epoch accuracy for the finished hybrid run (layer4 unfrozen, 6 epochs).
            Validation accuracy peaked at the final epoch (86.8%). The dip at epoch 4 is
            normal training noise.
          </p>
          <div className="mt-4">
            <LineChart
              yMax={1}
              yLabel="Accuracy"
              formatY={(v) => `${Math.round(v * 100)}%`}
              xLabels={[1, 2, 3, 4, 5, 6]}
              xCaption="epoch (1–6)"
              series={[
                { label: "Training accuracy", color: "#0d9488", values: HYBRID_HISTORY.map((e) => e.trainAccuracy) },
                { label: "Validation accuracy", color: "#2563eb", dashed: true, values: HYBRID_HISTORY.map((e) => e.valAccuracy) },
              ]}
            />
          </div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-lg font-bold text-slate-900">Hybrid training loss</h2>
          <p className="mt-1 text-sm text-slate-500">
            Training loss for the same run, per epoch. It falls steadily from 0.34 to 0.13 —
            the model kept learning through all six epochs.
          </p>
          <div className="mt-4">
            <LineChart
              yMax={0.4}
              yLabel="Loss"
              formatY={(v) => v.toFixed(2)}
              xLabels={[1, 2, 3, 4, 5, 6]}
              xCaption="epoch (1–6)"
              series={[
                { label: "Training loss", color: "#0d9488", values: HYBRID_HISTORY.map((e) => e.trainLoss) },
              ]}
            />
          </div>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">Per-class performance — hybrid model</h2>
        <p className="mt-1 text-sm text-slate-500">
          Precision: of the images the model called this class, how many really were it. Recall:
          of the images that really were this class, how many the model found. Support is the
          number of test images.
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
          The pattern is the dataset in miniature: the common nevus class scores 0.93 F1, while
          actinic keratosis (0.63) — a rare, sun-damaged class — lags behind. Melanoma recall
          of 0.71 is the number that matters most clinically: roughly three in ten melanomas
          were missed, which is why a model like this can only ever assist a clinician, never
          replace one. Dermatofibroma&apos;s perfect precision (1.00) is on only 11 test images,
          so it says very little.
        </p>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">Confusion matrix — hybrid model</h2>
        <p className="mt-1 text-sm text-slate-500">
          Where do the errors go? Mostly between lookalikes: melanoma confused with nevus (17
          of 112 melanomas called nevus), and nevus confused with melanoma (44 of 671 nevi).
          The diagonal — correct predictions — dominates every row.
        </p>
        <div className="mt-4">
          <ConfusionMatrix />
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">Fairness — who does the model serve best?</h2>
        <p className="mt-1 text-sm text-slate-500">
          Test accuracy by sex and age group, on the same 1,002 test images. Both models score
          lowest on the youngest (under 30) and oldest (70+) patients — the groups with the
          fewest training images.
        </p>
        <div className="mt-4 grid gap-6 lg:grid-cols-2">
          {FAIRNESS.map((f) => (
            <div key={f.model}>
              <h3 className="text-sm font-bold text-slate-900">
                {f.model} — {(f.overallAccuracy * 100).toFixed(1)}% overall
              </h3>
              <div className="mt-2 space-y-1.5">
                {f.bySex.map((g) => (
                  <p key={g.group} className="flex justify-between text-sm text-slate-600">
                    <span>{g.group} (n = {g.n})</span>
                    <span className="font-mono tabular-nums">{(g.accuracy * 100).toFixed(1)}%</span>
                  </p>
                ))}
                {f.byAgeGroup.map((g) => (
                  <p key={g.group} className="flex justify-between text-sm text-slate-600">
                    <span>{g.group} (n = {g.n})</span>
                    <span className="font-mono tabular-nums">{(g.accuracy * 100).toFixed(1)}%</span>
                  </p>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">Uncertainty — does the model know when it does not know?</h2>
        <p className="mt-1 text-sm text-slate-500">
          Calibration (Expected Calibration Error, ECE — under 0.05 is well calibrated) and the
          &ldquo;ask a doctor&rdquo; rule: images below 0.7 confidence are referred to a
          clinician instead of answered. Both models are well calibrated, and referring the
          least-confident cases lifts accuracy on the rest to about 90%.
        </p>
        <div className="mt-4 grid gap-6 lg:grid-cols-2">
          {UNCERTAINTY.map((u) => (
            <div key={u.model}>
              <h3 className="text-sm font-bold text-slate-900">
                {u.model} — {(u.overallAccuracy * 100).toFixed(1)}% overall
              </h3>
              <div className="mt-2 space-y-1.5 text-sm text-slate-600">
                <p className="flex justify-between">
                  <span>Calibration error (ECE)</span>
                  <span className="font-mono tabular-nums">{u.expectedCalibrationError.toFixed(3)}</span>
                </p>
                <p className="flex justify-between">
                  <span>Brier score (lower is better)</span>
                  <span className="font-mono tabular-nums">{u.brierScore.toFixed(3)}</span>
                </p>
                <p className="flex justify-between">
                  <span>Referred below 0.7 confidence</span>
                  <span className="font-mono tabular-nums">
                    {(u.referralAt07.flaggedFraction * 100).toFixed(1)}%
                  </span>
                </p>
                <p className="flex justify-between">
                  <span>Accuracy on kept images</span>
                  <span className="font-mono tabular-nums">
                    {(u.referralAt07.accuracyOnKept * 100).toFixed(1)}%
                  </span>
                </p>
                <p className="flex justify-between">
                  <span>Accuracy on referred images</span>
                  <span className="font-mono tabular-nums">
                    {(u.referralAt07.accuracyOnFlagged * 100).toFixed(1)}%
                  </span>
                </p>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
