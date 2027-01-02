/**
 * Demo inference — a clearly-labelled SIMULATION of the trained model's
 * behaviour, for portfolio purposes only.
 *
 * The real models are convolutional neural networks trained in
 * PyTorch on the HAM10000 dataset. They are NOT bundled
 * here: shipping a real medical model in a portfolio demo would be
 * irresponsible, and a browser demo cannot reproduce the training
 * pipeline. Instead, `demoInference` deterministically derives a
 * plausible-looking probability distribution from the input image's
 * pixels, so the same image always gives the same result and the UI
 * (pipeline steps, probability bars, Grad-CAM overlay) can be shown
 * end to end.
 *
 * NOT a diagnosis. NOT a trained model. The UI says so everywhere
 * this result is shown.
 */

import { LESION_CLASSES } from "./classes";

export interface ClassProbability {
  code: string;
  name: string;
  /** Probability in [0, 1]; all entries sum to 1. */
  probability: number;
  color: string;
}

export interface ProbabilitySummary {
  /** Highest-scoring class. */
  top: ClassProbability;
  /** Second-highest class, or null when there is only one entry. */
  runnerUp: ClassProbability | null;
  /** Lead of the top class over the runner-up, in percentage points. */
  marginPoints: number;
  /** Combined share of the three highest classes, in percent. */
  topThreeShare: number;
  /**
   * How decisive the distribution looks from its own scores:
   * "close" under a 10-point lead, "clear" from 25 points up.
   * This describes the scores only — never whether they are right.
   */
  closeness: "close" | "moderate" | "clear";
}

/**
 * Summarise a probability distribution beyond the headline number:
 * how far the top class leads the runner-up, how much of the total
 * the top three classes hold, and whether that lead is a close call
 * or a clear one. Works for both live and demo results, since both
 * use ClassProbability. Returns null for an empty distribution.
 */
export function summariseProbabilities(
  probabilities: ClassProbability[],
): ProbabilitySummary | null {
  if (probabilities.length === 0) return null;
  const sorted = [...probabilities].sort(
    (a, b) => b.probability - a.probability,
  );
  const top = sorted[0];
  const runnerUp = sorted[1] ?? null;
  const marginPoints = (top.probability - (runnerUp?.probability ?? 0)) * 100;
  const topThreeShare =
    sorted.slice(0, 3).reduce((sum, p) => sum + p.probability, 0) * 100;
  return {
    top,
    runnerUp,
    marginPoints,
    topThreeShare,
    closeness:
      marginPoints < 10 ? "close" : marginPoints >= 25 ? "clear" : "moderate",
  };
}

export interface DemoResult {
  /** Probabilities sorted highest first. */
  probabilities: ClassProbability[];
  /** The top-scoring class. */
  predicted: ClassProbability;
  /** Focus point for the Grad-CAM-style overlay, as fractions of image width/height. */
  focus: { x: number; y: number };
  /** Second focus point, for a less uniform heatmap. */
  focus2: { x: number; y: number };
  /** Seed used, so the result is reproducible and explainable. */
  seed: number;
}

/** FNV-1a hash of a string — small, deterministic, no dependencies. */
export function hashString(input: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

/** Mulberry32 — a tiny seeded PRNG. Same seed ⇒ same sequence, always. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Normalise raw scores into a probability distribution.
 * Negative scores are clamped to 0; if everything is 0 the result is
 * uniform. The output always sums to 1 (within floating-point error).
 */
export function normalizeProbabilities(scores: number[]): number[] {
  const nonNegative = scores.map((s) => Math.max(0, s));
  const total = nonNegative.reduce((sum, s) => sum + s, 0);
  if (total === 0) {
    return scores.map(() => 1 / scores.length);
  }
  return nonNegative.map((s) => s / total);
}

/** Softmax over raw logits. */
export function softmax(logits: number[]): number[] {
  const max = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - max));
  const total = exps.reduce((sum, e) => sum + e, 0);
  return exps.map((e) => e / total);
}

/**
 * Build a deterministic demo prediction from a seed string.
 *
 * The seed should summarise the input image (e.g. a hash of sampled
 * pixel values, or a sample-image id). Two calls with the same seed
 * return identical results; different seeds give different (but
 * plausible) distributions. The top class is deliberately given a
 * confident-but-not-certain score (0.55–0.92), mirroring how the
 * trained model behaved on clear examples.
 */
export function demoInference(seedInput: string): DemoResult {
  const seed = hashString(seedInput);
  const rand = mulberry32(seed);

  // Pick a "winning" class, weighted slightly towards the common classes,
  // then give it a realistic confidence and spread the rest.
  const topIndex = Math.floor(rand() * LESION_CLASSES.length);
  const topConfidence = 0.55 + rand() * 0.37; // 0.55 – 0.92
  const remaining = 1 - topConfidence;

  const weights = LESION_CLASSES.map((_, i) => (i === topIndex ? 0 : 0.15 + rand()));
  const weightTotal = weights.reduce((sum, w) => sum + w, 0);
  const probabilities: ClassProbability[] = LESION_CLASSES.map((c, i) => ({
    code: c.code,
    name: c.name,
    probability: i === topIndex ? topConfidence : (remaining * weights[i]) / weightTotal,
    color: c.color,
  })).sort((a, b) => b.probability - a.probability);

  const focus = { x: 0.3 + rand() * 0.4, y: 0.3 + rand() * 0.4 };
  const focus2 = {
    x: Math.min(0.9, Math.max(0.1, focus.x + (rand() - 0.5) * 0.5)),
    y: Math.min(0.9, Math.max(0.1, focus.y + (rand() - 0.5) * 0.5)),
  };

  return { probabilities, predicted: probabilities[0], focus, focus2, seed };
}

/**
 * Sample an image's pixels down to a short seed string.
 * Reads at most a 16×16 grid so the hash stays cheap, and includes the
 * image dimensions so two different crops hash differently.
 */
export function seedFromImageData(
  data: Uint8ClampedArray,
  width: number,
  height: number,
): string {
  const stepX = Math.max(1, Math.floor(width / 16));
  const stepY = Math.max(1, Math.floor(height / 16));
  const samples: number[] = [];
  for (let y = 0; y < height; y += stepY) {
    for (let x = 0; x < width; x += stepX) {
      const idx = (y * width + x) * 4;
      // Bucket each channel to 16 levels: near-identical images hash alike.
      samples.push(
        (data[idx] >> 4) * 256 + (data[idx + 1] >> 4) * 16 + (data[idx + 2] >> 4),
      );
    }
  }
  return `img:${width}x${height}:${hashString(samples.join(","))}`;
}
