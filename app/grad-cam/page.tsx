import type { Metadata } from "next";
import Image from "next/image";
import Link from "next/link";
import { Disclaimer } from "@/components/Disclaimer";

export const metadata: Metadata = {
  title: "Grad-CAM Explainability",
  description:
    "How Grad-CAM heatmaps show where a DermTrace CNN looked when classifying a skin lesion, with real examples from the trained models. Research demo — not a medical diagnosis.",
};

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

/**
 * Real Grad-CAM figures from the trained models. Each image has three panels:
 * original photo | heatmap | overlay. The Phase 2 images are one per
 * class (ResNet-18 backbone); the ResNet-50 ones are test-set examples
 * the model got right and wrong.
 */
const REAL_EXAMPLES = [
  {
    src: "/gradcam/resnet50_mel_ISIC_0027190.png",
    title: "Melanoma — correct",
    note: "Real Grad-CAM, ResNet-50, grouped test set — ISIC_0027190",
  },
  {
    src: "/gradcam/resnet50_nv_ISIC_0027347.png",
    title: "Melanocytic nevus — correct",
    note: "Real Grad-CAM, ResNet-50, grouped test set — ISIC_0027347",
  },
  {
    src: "/gradcam/resnet50_bcc_ISIC_0034093.png",
    title: "Basal cell carcinoma — correct",
    note: "Real Grad-CAM, ResNet-50, grouped test set — ISIC_0034093",
  },
  {
    src: "/gradcam/resnet50_bkl_ISIC_0027419.png",
    title: "Benign keratosis — correct",
    note: "Real Grad-CAM, ResNet-50, grouped test set — ISIC_0027419",
  },
  {
    src: "/gradcam/resnet50_vasc_ISIC_0033158.png",
    title: "Vascular lesion — correct",
    note: "Real Grad-CAM, ResNet-50, grouped test set — ISIC_0033158",
  },
  {
    src: "/gradcam/resnet50_akiec_ISIC_0025948.png",
    title: "Actinic keratosis — wrong (called melanoma)",
    note: "Real Grad-CAM — the model looked, and still got it wrong — ISIC_0025948",
  },
  {
    src: "/gradcam/resnet50_df_ISIC_0027008.png",
    title: "Dermatofibroma — wrong (called actinic keratosis)",
    note: "Real Grad-CAM — the model looked, and still got it wrong — ISIC_0027008",
  },
  {
    src: "/gradcam/resnet18_gradcam_correct_0.png",
    title: "ResNet-18 — correct prediction",
    note: "Real Grad-CAM from the 1,019-image grouped test set",
  },
  {
    src: "/gradcam/resnet18_gradcam_correct_1.png",
    title: "ResNet-18 — correct prediction",
    note: "Real Grad-CAM from the 1,019-image grouped test set",
  },
];

export default function GradCamPage() {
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

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">Real Grad-CAM examples from the trained models</h2>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-600">
          These heatmaps are real: computed from the gradients of the trained ResNet-18 and
          ResNet-50 models on test-set images. Each figure has three panels — original photo,
          heatmap, overlay. The wrong-prediction examples are shown deliberately: a heatmap is
          not proof the answer was right.
        </p>
        <div className="mt-5 grid gap-4 md:grid-cols-2">
          {REAL_EXAMPLES.map((ex) => (
            <figure key={ex.src} className="overflow-hidden rounded-xl border border-slate-200">
              {/* next/image serves a resized, modern-format copy and lazy-loads
                  below the fold; the raw PNGs are ~370 KB each (1200×400), so
                  nine eager <img> tags cost ~3.3 MB before scrolling. The
                  width/height also reserve the 3:1 box, avoiding layout shift. */}
              <Image
                src={ex.src}
                alt={`${ex.title} — real Grad-CAM: original photo, heatmap and overlay`}
                width={1200}
                height={400}
                sizes="(max-width: 768px) 100vw, 544px"
                className="h-auto w-full"
              />
              <figcaption className="border-t border-slate-200 bg-slate-50 px-4 py-3">
                <p className="text-sm font-bold text-slate-900">{ex.title}</p>
                <p className="mt-0.5 text-xs text-slate-500">{ex.note}</p>
              </figcaption>
            </figure>
          ))}
        </div>
      </section>

      <section className="grid items-start gap-6 lg:grid-cols-2">
        <ol className="space-y-3">
          {STEPS.map((s) => (
            <li key={s.title} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <h3 className="font-bold text-slate-900">{s.title}</h3>
              <p className="mt-1 text-sm leading-relaxed text-slate-600">{s.body}</p>
            </li>
          ))}
        </ol>

        <div className="space-y-4">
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
                at the right place and still be wrong (see the wrong-prediction examples above).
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
        </div>
      </section>

      <section className="rounded-2xl border border-teal-200 bg-teal-50 p-6 shadow-sm">
        <h2 className="text-lg font-bold text-teal-900">Try it yourself</h2>
        <p className="mt-2 max-w-2xl text-sm leading-relaxed text-teal-800">
          The Analyse page runs the live models: upload an image and you get a real Grad-CAM
          heatmap for that photo, computed by the trained ResNet-50 model.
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
