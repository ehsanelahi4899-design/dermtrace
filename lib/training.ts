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
 *   Hybrid (image + age/sex/site)  85.9% test — the best model
 *   ResNet-50                      84.6% test — best image-only model
 *   ResNet-18                      83.2% test
 *   VGG16                          75.0% test
 *   InceptionV3                    73.2% test
 *
 * The 89% thesis headline was NOT reproduced. It is reported here as
 * the thesis claim, never as a measured result of this rebuild.
 * Source files: msc-rebuild/results.json and
 * msc-rebuild/phase2/outputs/hybrid_eval.json.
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
    name: "Hybrid (image + age/sex/site)",
    kind: "Hybrid",
    testAccuracy: 0.8593,
    bestValAccuracy: 0.8561,
    macroF1: 0.8077,
    trainMinutes: 38.9,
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
 * Per-epoch history of the finished hybrid run (frozen backbone,
 * 6 epochs, from phase2/outputs/hybrid_history.jsonl). Real
 * measurements — validation accuracy peaked at epoch 5 (85.6%).
 */
export const HYBRID_HISTORY: EpochPoint[] = [
  { epoch: 1, trainAccuracy: 0.905, valAccuracy: 0.8392, trainLoss: 0.3091 },
  { epoch: 2, trainAccuracy: 0.9226, valAccuracy: 0.7512, trainLoss: 0.2066 },
  { epoch: 3, trainAccuracy: 0.9259, valAccuracy: 0.8312, trainLoss: 0.1972 },
  { epoch: 4, trainAccuracy: 0.9324, valAccuracy: 0.8362, trainLoss: 0.1833 },
  { epoch: 5, trainAccuracy: 0.9302, valAccuracy: 0.8561, trainLoss: 0.1868 },
  { epoch: 6, trainAccuracy: 0.9331, valAccuracy: 0.8322, trainLoss: 0.1738 },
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
 * Per-class performance of the hybrid model on the 1,002-image test
 * set (from phase2/outputs/hybrid_eval.json). Support is the number
 * of test images of that class.
 */
export const PER_CLASS_METRICS: ClassMetric[] = [
  { code: "nv", name: "Melanocytic nevus", precision: 0.9556, recall: 0.8972, f1: 0.9254, support: 671 },
  { code: "mel", name: "Melanoma", precision: 0.5634, recall: 0.7143, f1: 0.6299, support: 112 },
  { code: "bkl", name: "Benign keratosis", precision: 0.7672, recall: 0.8091, f1: 0.7876, support: 110 },
  { code: "bcc", name: "Basal cell carcinoma", precision: 0.8654, recall: 0.8654, f1: 0.8654, support: 52 },
  { code: "akiec", name: "Actinic keratosis", precision: 0.6176, recall: 0.6562, f1: 0.6364, support: 32 },
  { code: "vasc", name: "Vascular lesion", precision: 1.0, recall: 0.9286, f1: 0.963, support: 14 },
  { code: "df", name: "Dermatofibroma", precision: 0.7333, recall: 1.0, f1: 0.8462, support: 11 },
];

/** Display order for the confusion matrix: most common class first. */
export const CLASS_ORDER = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"] as const;

/**
 * Hybrid confusion matrix as raw counts, rows = true class, columns =
 * predicted class, in display order (nv, mel, bkl, bcc, akiec, vasc,
 * df). Taken from phase2/outputs/hybrid_eval.json (alphabetical there)
 * and reordered here.
 */
export const CONFUSION_COUNTS: number[][] = [
  [602, 51, 13, 3, 0, 0, 2], // true nv (671)
  [17, 80, 9, 1, 4, 1, 0], // true mel (112)
  [7, 7, 89, 1, 6, 0, 0], // true bkl (110)
  [2, 0, 2, 45, 3, 0, 0], // true bcc (52)
  [2, 3, 3, 2, 21, 0, 1], // true akiec (32)
  [0, 1, 0, 0, 0, 13, 0], // true vasc (14)
  [0, 0, 0, 0, 0, 0, 11], // true df (11)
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
