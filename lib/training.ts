/**
 * Measured rebuild results — real numbers, nothing invented.
 *
 * The original MSc project (TensorFlow/Keras) reported 89% validation
 * accuracy. The work was rebuilt from scratch in PyTorch after the
 * original data was lost, on HAM10000 only (the DermNet images and
 * symptom data from the original project are gone).
 *
 * The first rebuild split was stratified by image and leaked: 371 of
 * 977 distinct test lesions (38%) also appeared in training, because
 * HAM10000 contains several images of the same lesion. That split was
 * discarded and everything was re-measured on a clean lesion-grouped
 * split (StratifiedGroupKFold by lesion_id, seed 42, zero lesion
 * overlap): train 7,989 / val 1,007 / test 1,019 images. On that
 * held-out test set the rebuild measured:
 *
 *   Hybrid, layer4 unfrozen (image + age/sex/site)  82.7% test — the best model
 *   Hybrid, frozen backbone (image + age/sex/site)   81.8% test
 *   ResNet-50                      81.0% test — best image-only model
 *   ResNet-18                      78.3% test
 *   InceptionV3                    72.6% test
 *   VGG16                          67.0% test
 *
 * The 89% original headline was NOT reproduced. It is reported here
 * as the original claim, never as a measured result of this rebuild.
 * Source files: msc-rebuild/results_grouped/*_results.json and
 * msc-rebuild/phase2/outputs_grouped/hybrid_eval.json and
 * hybrid_unfreeze_eval.json.
 */

export interface ModelResult {
  name: string;
  kind: "Hybrid" | "Image-only";
  /** Test accuracy on the 1,019-image grouped test set, as a fraction. */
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
    testAccuracy: 0.8273,
    bestValAccuracy: 0.8153,
    macroF1: 0.707,
    trainMinutes: 72.2,
    detail: "ResNet-18 backbone, layer4 unfrozen + metadata MLP (age, sex, lesion site), 6 epochs",
  },
  {
    name: "Hybrid, frozen backbone (image + age/sex/site)",
    kind: "Hybrid",
    testAccuracy: 0.8175,
    bestValAccuracy: 0.8123,
    macroF1: 0.7123,
    trainMinutes: 39.7,
    detail: "Frozen ResNet-18 backbone + metadata MLP (age, sex, lesion site), 6 epochs",
  },
  {
    name: "ResNet-50",
    kind: "Image-only",
    testAccuracy: 0.8096,
    bestValAccuracy: 0.8153,
    macroF1: 0.7196,
    trainMinutes: 173.2,
    detail: "ImageNet-pretrained, 2 warmup + 6 fine-tune epochs, 224×224",
  },
  {
    name: "ResNet-18",
    kind: "Image-only",
    testAccuracy: 0.7831,
    bestValAccuracy: 0.7915,
    macroF1: 0.6942,
    trainMinutes: 78.8,
    detail: "ImageNet-pretrained, 2 warmup + 6 fine-tune epochs, 224×224",
  },
  {
    name: "InceptionV3",
    kind: "Image-only",
    testAccuracy: 0.7262,
    bestValAccuracy: 0.7398,
    macroF1: 0.576,
    trainMinutes: 191.9,
    detail: "ImageNet-pretrained, 2 warmup + 6 fine-tune epochs, 299×299",
  },
  {
    name: "VGG16",
    kind: "Image-only",
    testAccuracy: 0.6703,
    bestValAccuracy: 0.6882,
    macroF1: 0.4712,
    trainMinutes: 409.5,
    detail: "ImageNet-pretrained, 2 warmup + 6 fine-tune epochs, 224×224",
  },
];

/** The best measured model (hybrid). */
export const BEST_MODEL = MODEL_RESULTS[0];

/** Majority-class baseline: always answering nevus on the test set. */
export const MAJORITY_BASELINE = 688 / 1019; // 0.675

/** The original headline, kept only as the original claim. */
export const THESIS_HEADLINE = {
  /** Validation accuracy the original MSc project reported (not reproduced). */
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
 * 6 epochs, from phase2/outputs_grouped/hybrid_unfreeze_history.jsonl).
 * Real measurements — validation accuracy peaked at epoch 4 (81.5%),
 * which is the checkpoint that was kept. Epochs are shown 1-indexed
 * here; the history file numbers them 0-5.
 */
export const HYBRID_HISTORY: EpochPoint[] = [
  { epoch: 1, trainAccuracy: 0.9005, valAccuracy: 0.7537, trainLoss: 0.2846 },
  { epoch: 2, trainAccuracy: 0.9186, valAccuracy: 0.7617, trainLoss: 0.225 },
  { epoch: 3, trainAccuracy: 0.935, valAccuracy: 0.7805, trainLoss: 0.1747 },
  { epoch: 4, trainAccuracy: 0.9444, valAccuracy: 0.8153, trainLoss: 0.1488 },
  { epoch: 5, trainAccuracy: 0.9539, valAccuracy: 0.7776, trainLoss: 0.1297 },
  { epoch: 6, trainAccuracy: 0.9604, valAccuracy: 0.8073, trainLoss: 0.1087 },
];

/**
 * Per-epoch history of the frozen-backbone hybrid run (6 epochs, from
 * phase2/outputs_grouped/hybrid_history.jsonl). Validation accuracy
 * peaked at the final epoch (81.2%). Kept for reference; the unfrozen
 * run above is the headline hybrid.
 */
export const FROZEN_HYBRID_HISTORY: EpochPoint[] = [
  { epoch: 1, trainAccuracy: 0.904, valAccuracy: 0.7984, trainLoss: 0.2971 },
  { epoch: 2, trainAccuracy: 0.9307, valAccuracy: 0.8054, trainLoss: 0.1876 },
  { epoch: 3, trainAccuracy: 0.9368, valAccuracy: 0.8093, trainLoss: 0.1783 },
  { epoch: 4, trainAccuracy: 0.9367, valAccuracy: 0.7845, trainLoss: 0.1656 },
  { epoch: 5, trainAccuracy: 0.9389, valAccuracy: 0.8034, trainLoss: 0.166 },
  { epoch: 6, trainAccuracy: 0.9372, valAccuracy: 0.8123, trainLoss: 0.1652 },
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
 * the 1,019-image grouped test set (from
 * phase2/outputs_grouped/hybrid_unfreeze_eval.json). Support is the
 * number of test images of that class.
 */
export const PER_CLASS_METRICS: ClassMetric[] = [
  { code: "nv", name: "Melanocytic nevus", precision: 0.9212, recall: 0.9172, f1: 0.9192, support: 688 },
  { code: "mel", name: "Melanoma", precision: 0.5135, recall: 0.6496, f1: 0.5736, support: 117 },
  { code: "bkl", name: "Benign keratosis", precision: 0.7532, recall: 0.5686, f1: 0.648, support: 102 },
  { code: "bcc", name: "Basal cell carcinoma", precision: 0.76, recall: 0.7308, f1: 0.7451, support: 52 },
  { code: "akiec", name: "Actinic keratosis", precision: 0.6, recall: 0.6, f1: 0.6, support: 35 },
  { code: "vasc", name: "Vascular lesion", precision: 0.7778, recall: 1.0, f1: 0.875, support: 14 },
  { code: "df", name: "Dermatofibroma", precision: 0.8333, recall: 0.4545, f1: 0.5882, support: 11 },
];

/** Display order for the confusion matrix: most common class first. */
export const CLASS_ORDER = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"] as const;

/**
 * Hybrid confusion matrix as raw counts, rows = true class, columns =
 * predicted class, in display order (nv, mel, bkl, bcc, akiec, vasc,
 * df). Taken from phase2/outputs_grouped/hybrid_unfreeze_eval.json
 * (alphabetical there) and reordered here. This is the layer4-unfrozen
 * hybrid — the best measured model.
 */
export const CONFUSION_COUNTS: number[][] = [
  [631, 42, 7, 6, 0, 2, 0], // true nv (688)
  [32, 76, 2, 0, 6, 1, 0], // true mel (117)
  [14, 21, 58, 4, 4, 1, 0], // true bkl (102)
  [5, 3, 3, 38, 2, 0, 1], // true bcc (52)
  [1, 4, 7, 2, 21, 0, 0], // true akiec (35)
  [0, 0, 0, 0, 0, 14, 0], // true vasc (14)
  [2, 2, 0, 0, 2, 0, 5], // true df (11)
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
 * Fairness — test accuracy by sex and age group, on the same 1,019
 * grouped test images (from phase2/outputs_grouped/fairness_resnet18.json
 * and fairness_resnet50.json, Dec 2026). Both models score lowest on
 * the oldest (70+) patients.
 */
export const FAIRNESS: FairnessReport[] = [
  {
    model: "ResNet-18",
    overallAccuracy: 0.7831,
    bySex: [
      { group: "Female", n: 454, accuracy: 0.8062 },
      { group: "Male", n: 557, accuracy: 0.7612 },
      { group: "Unknown", n: 8, accuracy: 1.0 },
    ],
    byAgeGroup: [
      { group: "Under 30", n: 78, accuracy: 0.7564 },
      { group: "30–50", n: 361, accuracy: 0.8089 },
      { group: "50–70", n: 386, accuracy: 0.7798 },
      { group: "70+", n: 188, accuracy: 0.7447 },
      { group: "Unknown age", n: 6, accuracy: 1.0 },
    ],
  },
  {
    model: "ResNet-50",
    overallAccuracy: 0.8096,
    bySex: [
      { group: "Female", n: 454, accuracy: 0.8216 },
      { group: "Male", n: 557, accuracy: 0.7971 },
      { group: "Unknown", n: 8, accuracy: 1.0 },
    ],
    byAgeGroup: [
      { group: "Under 30", n: 78, accuracy: 0.859 },
      { group: "30–50", n: 361, accuracy: 0.8532 },
      { group: "50–70", n: 386, accuracy: 0.8212 },
      { group: "70+", n: 188, accuracy: 0.6755 },
      { group: "Unknown age", n: 6, accuracy: 1.0 },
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
 * trusted, on the same 1,019 grouped test images (from
 * phase2/outputs_grouped/uncertainty_resnet18.json and
 * uncertainty_resnet50.json, Dec 2026). Referring the least-confident
 * cases (below 0.7) lifts accuracy on the kept images to about 87%.
 */
export const UNCERTAINTY: UncertaintyReport[] = [
  {
    model: "ResNet-18",
    overallAccuracy: 0.7831,
    expectedCalibrationError: 0.0703,
    brierScore: 0.1361,
    referralAt07: { flaggedFraction: 0.2355, accuracyOnKept: 0.8665, accuracyOnFlagged: 0.5125 },
  },
  {
    model: "ResNet-50",
    overallAccuracy: 0.8096,
    expectedCalibrationError: 0.0584,
    brierScore: 0.1256,
    referralAt07: { flaggedFraction: 0.1943, accuracyOnKept: 0.8745, accuracyOnFlagged: 0.5404 },
  },
];
