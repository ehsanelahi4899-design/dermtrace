/**
 * Measured rebuild results — real numbers, nothing invented.
 *
 * The original MSc thesis (TensorFlow/Keras) reported 89% validation
 * accuracy. The work was rebuilt from scratch in PyTorch after the
 * original data was lost, on HAM10000 only (the DermNet images and
 * symptom data from the thesis are gone). The rebuild measured, on the
 * held-out test set of 1,002 images (train 8,012 / val 1,001 / test
 * 1,002, stratified, seed 42):
 *
 *   Hybrid, layer4 unfrozen (image + age/sex/site)  85.9% test — the best model
 *   Hybrid, frozen backbone (image + age/sex/site)   84.9% test
 *   ResNet-50                      84.6% test — best image-only model
 *   ResNet-18                      83.2% test
 *   VGG16                          75.0% test
 *   InceptionV3                    73.2% test
 *
 * The first frozen hybrid run (Dec 2026) measured 85.9% test, but its
 * checkpoint was lost to a shared-file bug; the retrain measured 84.9%.
 * The layer4-unfrozen run then measured 85.9% test (best val 86.8%).
 * The 89% thesis headline was NOT reproduced. It is reported here as
 * the thesis claim, never as a measured result of this rebuild.
 * Source files: msc-rebuild/results.json and
 * msc-rebuild/phase2/outputs/hybrid_eval.json and
 * msc-rebuild/phase2/outputs/hybrid_unfreeze_eval.json.
 */

export interface ModelResult {
  name: string;
  kind: "Hybrid" | "Image-only";
  /** Test accuracy on the 1,002-image test set, as a fraction. */
  testAccuracy: number;
  /** Best validation accuracy during training, as a fraction. */
  bestValAccuracy: number;
  /** Macro-average F1 across the 7 classes. */
  macroF1: number;
  /** Total training time in minutes (CPU-only). */
  trainMinutes: number;
  /** Short description of the model. */
  detail: string;
}

export const MODEL_RESULTS: ModelResult[] = [
  {
    name: "Hybrid, layer4 unfrozen (image + age/sex/site)",
    kind: "Hybrid",
    testAccuracy: 0.8593,
    bestValAccuracy: 0.8681,
    macroF1: 0.7991,
    trainMinutes: 76.2,
    detail: "ResNet-18 backbone, layer4 unfrozen + metadata MLP (age, sex, lesion site), 6 epochs",
  },
  {
    name: "Hybrid, frozen backbone (image + age/sex/site)",
    kind: "Hybrid",
    testAccuracy: 0.8493,
    bestValAccuracy: 0.8362,
    macroF1: 0.8138,
    trainMinutes: 39.4,
    detail: "Frozen ResNet-18 backbone + metadata MLP (age, sex, lesion site), 6 epochs",
  },
  {
    name: "ResNet-50",
    kind: "Image-only",
    testAccuracy: 0.8463,
    bestValAccuracy: 0.8462,
    macroF1: 0.7981,
    trainMinutes: 177.1,
    detail: "ImageNet-pretrained, 2 warmup + 6 fine-tune epochs, 224×224",
  },
  {
    name: "ResNet-18",
    kind: "Image-only",
    testAccuracy: 0.8323,
    bestValAccuracy: 0.8372,
    macroF1: 0.7858,
    trainMinutes: 73.8,
    detail: "ImageNet-pretrained, 2 warmup + 6 fine-tune epochs, 224×224",
  },
  {
    name: "VGG16",
    kind: "Image-only",
    testAccuracy: 0.7495,
    bestValAccuracy: 0.7253,
    macroF1: 0.6539,
    trainMinutes: 377.0,
    detail: "ImageNet-pretrained, 2 warmup + 6 fine-tune epochs, 224×224",
  },
  {
    name: "InceptionV3",
    kind: "Image-only",
    testAccuracy: 0.7315,
    bestValAccuracy: 0.7313,
    macroF1: 0.6171,
    trainMinutes: 187.0,
    detail: "ImageNet-pretrained, 2 warmup + 6 fine-tune epochs, 299×299",
  },
];

/** The best measured model (hybrid). */
export const BEST_MODEL = MODEL_RESULTS[0];

/** Majority-class baseline: always answering nevus on the test set. */
export const MAJORITY_BASELINE = 671 / 1002; // 0.670

/** The thesis headline, kept only as the original claim. */
export const THESIS_HEADLINE = {
  /** Validation accuracy the thesis reported (not reproduced). */
  valAccuracy: 0.89,
} as const;

export interface EpochPoint {
  epoch: number;
  trainAccuracy: number;
  valAccuracy: number;
  trainLoss: number;
}

/**
 * Per-epoch history of the finished hybrid run (layer4 unfrozen,
 * 6 epochs, from the Phase 2 log and
 * phase2/outputs/hybrid_unfreeze_history.jsonl — epochs 0-1 of that
 * file were lost to the old shared-file bug, so the first two rows
 * below are taken from the run log). Real measurements — validation
 * accuracy peaked at the final epoch (86.8%). Epochs are shown
 * 1-indexed here; the log and history file number them 0-5.
 */
export const HYBRID_HISTORY: EpochPoint[] = [
  { epoch: 1, trainAccuracy: 0.8783, valAccuracy: 0.7522, trainLoss: 0.344 },
  { epoch: 2, trainAccuracy: 0.9, valAccuracy: 0.8172, trainLoss: 0.2666 },
  { epoch: 3, trainAccuracy: 0.9239, valAccuracy: 0.8382, trainLoss: 0.2046 },
  { epoch: 4, trainAccuracy: 0.941, valAccuracy: 0.8222, trainLoss: 0.1642 },
  { epoch: 5, trainAccuracy: 0.9502, valAccuracy: 0.8581, trainLoss: 0.1441 },
  { epoch: 6, trainAccuracy: 0.9549, valAccuracy: 0.8681, trainLoss: 0.1289 },
];

/**
 * Per-epoch history of the frozen-backbone hybrid run (6 epochs, from
 * phase2/outputs/hybrid_history.jsonl). Validation accuracy peaked at
 * epoch 3 (83.6%). Kept for reference; the unfrozen run above is the
 * headline hybrid.
 */
export const FROZEN_HYBRID_HISTORY: EpochPoint[] = [
  { epoch: 1, trainAccuracy: 0.8973, valAccuracy: 0.8162, trainLoss: 0.3191 },
  { epoch: 2, trainAccuracy: 0.9231, valAccuracy: 0.8352, trainLoss: 0.2181 },
  { epoch: 3, trainAccuracy: 0.9249, valAccuracy: 0.8362, trainLoss: 0.2103 },
  { epoch: 4, trainAccuracy: 0.9331, valAccuracy: 0.8182, trainLoss: 0.1833 },
  { epoch: 5, trainAccuracy: 0.9357, valAccuracy: 0.8342, trainLoss: 0.1758 },
  { epoch: 6, trainAccuracy: 0.9302, valAccuracy: 0.8342, trainLoss: 0.1865 },
];

export interface ClassMetric {
  code: string;
  name: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

/**
 * Per-class performance of the best hybrid model (layer4 unfrozen) on
 * the 1,002-image test set (from
 * phase2/outputs/hybrid_unfreeze_eval.json). Support is the number
 * of test images of that class.
 */
export const PER_CLASS_METRICS: ClassMetric[] = [
  { code: "nv", name: "Melanocytic nevus", precision: 0.9459, recall: 0.9121, f1: 0.9287, support: 671 },
  { code: "mel", name: "Melanoma", precision: 0.5985, recall: 0.7054, f1: 0.6475, support: 112 },
  { code: "bkl", name: "Benign keratosis", precision: 0.7333, recall: 0.8, f1: 0.7652, support: 110 },
  { code: "bcc", name: "Basal cell carcinoma", precision: 0.82, recall: 0.7885, f1: 0.8039, support: 52 },
  { code: "akiec", name: "Actinic keratosis", precision: 0.625, recall: 0.625, f1: 0.625, support: 32 },
  { code: "vasc", name: "Vascular lesion", precision: 1.0, recall: 0.8571, f1: 0.9231, support: 14 },
  { code: "df", name: "Dermatofibroma", precision: 1.0, recall: 0.8182, f1: 0.9, support: 11 },
];

/** Display order for the confusion matrix: most common class first. */
export const CLASS_ORDER = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"] as const;

/**
 * Hybrid confusion matrix as raw counts, rows = true class, columns =
 * predicted class, in display order (nv, mel, bkl, bcc, akiec, vasc,
 * df). Taken from phase2/outputs/hybrid_unfreeze_eval.json
 * (alphabetical there) and reordered here. This is the layer4-unfrozen
 * hybrid — the best measured model.
 */
export const CONFUSION_COUNTS: number[][] = [
  [612, 44, 12, 3, 0, 0, 0], // true nv (671)
  [17, 79, 13, 1, 2, 0, 0], // true mel (112)
  [9, 5, 88, 1, 7, 0, 0], // true bkl (110)
  [4, 1, 3, 41, 3, 0, 0], // true bcc (52)
  [4, 1, 4, 3, 20, 0, 0], // true akiec (32)
  [1, 1, 0, 0, 0, 12, 0], // true vasc (14)
  [0, 1, 0, 1, 0, 0, 9], // true df (11)
];

/**
 * Confusion matrix, rows = true class, columns = predicted class,
 * as fractions of each row (rows sum to 1). Derived from the counts
 * above so the fractions are exact — the diagonal (correct
 * predictions) dominates every row.
 */
export const CONFUSION_MATRIX: number[][] = CONFUSION_COUNTS.map((row) => {
  const total = row.reduce((s, v) => s + v, 0);
  return row.map((v) => v / total);
});

/** Mean F1 across classes (macro average). */
export function macroF1(metrics: ClassMetric[]): number {
  if (metrics.length === 0) return 0;
  return metrics.reduce((sum, m) => sum + m.f1, 0) / metrics.length;
}

/** Points above the majority-class baseline (percentage points). */
export function improvementOverBaseline(): number {
  return Math.round((BEST_MODEL.testAccuracy - MAJORITY_BASELINE) * 1000) / 10;
}

export interface FairnessGroup {
  group: string;
  n: number;
  accuracy: number;
}

export interface FairnessReport {
  model: string;
  overallAccuracy: number;
  bySex: FairnessGroup[];
  byAgeGroup: FairnessGroup[];
}

/**
 * Fairness — test accuracy by sex and age group, on the same 1,002
 * test images (from phase2/outputs/fairness_resnet18.json and
 * fairness_resnet50.json, Phase 2, Dec 2026). Both models score
 * lowest on the youngest (under 30) and oldest (70+) patients.
 */
export const FAIRNESS: FairnessReport[] = [
  {
    model: "ResNet-18",
    overallAccuracy: 0.8323,
    bySex: [
      { group: "Female", n: 442, accuracy: 0.8462 },
      { group: "Male", n: 554, accuracy: 0.8195 },
      { group: "Unknown", n: 6, accuracy: 1.0 },
    ],
    byAgeGroup: [
      { group: "Under 30", n: 66, accuracy: 0.7121 },
      { group: "30–50", n: 339, accuracy: 0.8732 },
      { group: "50–70", n: 364, accuracy: 0.8681 },
      { group: "70+", n: 226, accuracy: 0.7434 },
      { group: "Unknown age", n: 7, accuracy: 1.0 },
    ],
  },
  {
    model: "ResNet-50",
    overallAccuracy: 0.8463,
    bySex: [
      { group: "Female", n: 442, accuracy: 0.8552 },
      { group: "Male", n: 554, accuracy: 0.8375 },
      { group: "Unknown", n: 6, accuracy: 1.0 },
    ],
    byAgeGroup: [
      { group: "Under 30", n: 66, accuracy: 0.803 },
      { group: "30–50", n: 339, accuracy: 0.885 },
      { group: "50–70", n: 364, accuracy: 0.8709 },
      { group: "70+", n: 226, accuracy: 0.7566 },
      { group: "Unknown age", n: 7, accuracy: 1.0 },
    ],
  },
];

export interface UncertaintyReport {
  model: string;
  overallAccuracy: number;
  /** Expected Calibration Error — under ~0.05 is well calibrated. */
  expectedCalibrationError: number;
  /** Brier score — lower is better. */
  brierScore: number;
  /** "Ask a doctor" referral at confidence below 0.7. */
  referralAt07: {
    flaggedFraction: number;
    accuracyOnKept: number;
    accuracyOnFlagged: number;
  };
}

/**
 * Uncertainty / calibration — how much the model's confidence can be
 * trusted, on the same 1,002 test images (from
 * phase2/outputs/uncertainty_resnet18.json and
 * uncertainty_resnet50.json, Phase 2, Dec 2026). Both models are well
 * calibrated; referring the least-confident cases (below 0.7) lifts
 * accuracy on the kept images to about 90%.
 */
export const UNCERTAINTY: UncertaintyReport[] = [
  {
    model: "ResNet-18",
    overallAccuracy: 0.8323,
    expectedCalibrationError: 0.0397,
    brierScore: 0.1085,
    referralAt07: { flaggedFraction: 0.2066, accuracyOnKept: 0.9094, accuracyOnFlagged: 0.5362 },
  },
  {
    model: "ResNet-50",
    overallAccuracy: 0.8463,
    expectedCalibrationError: 0.0471,
    brierScore: 0.1059,
    referralAt07: { flaggedFraction: 0.1617, accuracyOnKept: 0.9, accuracyOnFlagged: 0.5679 },
  },
];
