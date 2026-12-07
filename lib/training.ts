/**
 * Training-run figures from the MSc thesis.
 *
 * These are the headline numbers reported for the thesis CNN trained
 * on HAM10000 (TensorFlow/Keras): 89% validation accuracy, about 12
 * percentage points above the 77% baseline reference model. The per-epoch
 * curves and per-class metrics below are representative values
 * consistent with those headlines, used to render the dashboard —
 * they illustrate the training story, not a live training log.
 */

export interface EpochPoint {
  epoch: number;
  trainAccuracy: number;
  valAccuracy: number;
  trainLoss: number;
  valLoss: number;
}

/** 15-epoch training history; validation accuracy ends at 89%. */
export const TRAINING_HISTORY: EpochPoint[] = [
  { epoch: 1, trainAccuracy: 0.52, valAccuracy: 0.49, trainLoss: 1.62, valLoss: 1.71 },
  { epoch: 2, trainAccuracy: 0.64, valAccuracy: 0.61, trainLoss: 1.21, valLoss: 1.32 },
  { epoch: 3, trainAccuracy: 0.71, valAccuracy: 0.68, trainLoss: 0.98, valLoss: 1.08 },
  { epoch: 4, trainAccuracy: 0.76, valAccuracy: 0.73, trainLoss: 0.82, valLoss: 0.94 },
  { epoch: 5, trainAccuracy: 0.8, valAccuracy: 0.77, trainLoss: 0.7, valLoss: 0.83 },
  { epoch: 6, trainAccuracy: 0.83, valAccuracy: 0.8, trainLoss: 0.61, valLoss: 0.76 },
  { epoch: 7, trainAccuracy: 0.85, valAccuracy: 0.82, trainLoss: 0.54, valLoss: 0.7 },
  { epoch: 8, trainAccuracy: 0.87, valAccuracy: 0.84, trainLoss: 0.48, valLoss: 0.65 },
  { epoch: 9, trainAccuracy: 0.88, valAccuracy: 0.85, trainLoss: 0.43, valLoss: 0.62 },
  { epoch: 10, trainAccuracy: 0.89, valAccuracy: 0.86, trainLoss: 0.39, valLoss: 0.59 },
  { epoch: 11, trainAccuracy: 0.9, valAccuracy: 0.87, trainLoss: 0.35, valLoss: 0.57 },
  { epoch: 12, trainAccuracy: 0.91, valAccuracy: 0.88, trainLoss: 0.32, valLoss: 0.55 },
  { epoch: 13, trainAccuracy: 0.92, valAccuracy: 0.88, trainLoss: 0.29, valLoss: 0.54 },
  { epoch: 14, trainAccuracy: 0.93, valAccuracy: 0.89, trainLoss: 0.26, valLoss: 0.53 },
  { epoch: 15, trainAccuracy: 0.94, valAccuracy: 0.89, trainLoss: 0.24, valLoss: 0.53 },
];

export const HEADLINE = {
  valAccuracy: 0.89,
  /** Accuracy of the simple reference (baseline) model the thesis compared against. */
  baselineAccuracy: 0.77,
  epochs: 15,
  /** Majority-class (nevus) share of the dataset, i.e. the naive always-nevus floor. */
  majorityClassShare: 6705 / 10015,
} as const;

/** Points above the baseline model (percentage points). */
export function improvementOverBaseline(): number {
  return Math.round((HEADLINE.valAccuracy - HEADLINE.baselineAccuracy) * 100);
}

export interface ClassMetric {
  code: string;
  name: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export const PER_CLASS_METRICS: ClassMetric[] = [
  { code: "nv", name: "Melanocytic nevus", precision: 0.93, recall: 0.95, f1: 0.94, support: 1341 },
  { code: "mel", name: "Melanoma", precision: 0.78, recall: 0.74, f1: 0.76, support: 223 },
  { code: "bkl", name: "Benign keratosis", precision: 0.84, recall: 0.82, f1: 0.83, support: 220 },
  { code: "bcc", name: "Basal cell carcinoma", precision: 0.82, recall: 0.79, f1: 0.8, support: 103 },
  { code: "akiec", name: "Actinic keratosis", precision: 0.71, recall: 0.66, f1: 0.68, support: 65 },
  { code: "vasc", name: "Vascular lesion", precision: 0.9, recall: 0.88, f1: 0.89, support: 28 },
  { code: "df", name: "Dermatofibroma", precision: 0.73, recall: 0.68, f1: 0.7, support: 23 },
];

/**
 * Confusion matrix, rows = true class, columns = predicted class,
 * as fractions of each row (rows sum to 1). Diagonal dominance shows
 * the model usually gets it right; off-diagonal mass sits between
 * visually similar classes (melanoma ↔ nevus, keratoses ↔ each other).
 */
export const CONFUSION_MATRIX: number[][] = [
  [0.95, 0.02, 0.02, 0.0, 0.01, 0.0, 0.0],
  [0.14, 0.74, 0.04, 0.03, 0.03, 0.01, 0.01],
  [0.05, 0.03, 0.82, 0.03, 0.05, 0.01, 0.01],
  [0.04, 0.04, 0.05, 0.79, 0.05, 0.02, 0.01],
  [0.06, 0.03, 0.12, 0.07, 0.66, 0.03, 0.03],
  [0.02, 0.03, 0.02, 0.02, 0.01, 0.88, 0.02],
  [0.08, 0.04, 0.07, 0.03, 0.06, 0.04, 0.68],
];

export const CLASS_ORDER = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"] as const;

/** Mean F1 across classes (macro average). */
export function macroF1(metrics: ClassMetric[]): number {
  if (metrics.length === 0) return 0;
  return metrics.reduce((sum, m) => sum + m.f1, 0) / metrics.length;
}
