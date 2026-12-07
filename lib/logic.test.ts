import { describe, expect, it } from "vitest";
import {
  demoInference,
  hashString,
  mulberry32,
  normalizeProbabilities,
  softmax,
} from "./inference";
import { LESION_CLASSES, TOTAL_IMAGES, SPLIT, classShare } from "./classes";
import { TRAINING_HISTORY, PER_CLASS_METRICS, CONFUSION_MATRIX, macroF1, improvementOverBaseline } from "./training";

describe("normalizeProbabilities", () => {
  it("sums to 1", () => {
    const out = normalizeProbabilities([2, 3, 5]);
    expect(out.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
    expect(out).toEqual([0.2, 0.3, 0.5]);
  });

  it("clamps negative scores to zero", () => {
    const out = normalizeProbabilities([-4, 1, 1]);
    expect(out[0]).toBe(0);
    expect(out.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
  });

  it("returns a uniform distribution when every score is zero", () => {
    expect(normalizeProbabilities([0, 0, 0, 0])).toEqual([0.25, 0.25, 0.25, 0.25]);
  });
});

describe("softmax", () => {
  it("sums to 1 and preserves ordering", () => {
    const out = softmax([1, 2, 3]);
    expect(out.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
    expect(out[2]).toBeGreaterThan(out[1]);
    expect(out[1]).toBeGreaterThan(out[0]);
  });
});

describe("hashString / mulberry32", () => {
  it("is deterministic", () => {
    expect(hashString("sample-a")).toBe(hashString("sample-a"));
    expect(hashString("sample-a")).not.toBe(hashString("sample-b"));
    const r1 = mulberry32(42);
    const r2 = mulberry32(42);
    expect([r1(), r1(), r1()]).toEqual([r2(), r2(), r2()]);
  });
});

describe("demoInference", () => {
  it("is deterministic for the same seed", () => {
    expect(demoInference("sample-a")).toEqual(demoInference("sample-a"));
  });

  it("differs for different seeds", () => {
    const a = demoInference("sample-a").probabilities;
    const b = demoInference("sample-b").probabilities;
    expect(a).not.toEqual(b);
  });

  it("returns 7 probabilities that sum to 1, sorted descending", () => {
    const result = demoInference("sample-a");
    expect(result.probabilities).toHaveLength(7);
    const sum = result.probabilities.reduce((s, p) => s + p.probability, 0);
    expect(sum).toBeCloseTo(1, 10);
    for (let i = 1; i < result.probabilities.length; i++) {
      expect(result.probabilities[i - 1].probability).toBeGreaterThanOrEqual(
        result.probabilities[i].probability,
      );
    }
    expect(result.predicted).toBe(result.probabilities[0]);
    expect(result.predicted.probability).toBeGreaterThanOrEqual(0.55);
    expect(result.predicted.probability).toBeLessThanOrEqual(0.92);
  });

  it("covers every HAM10000 class", () => {
    const codes = demoInference("sample-a").probabilities.map((p) => p.code).sort();
    expect(codes).toEqual(LESION_CLASSES.map((c) => c.code).sort());
  });

  it("keeps the Grad-CAM focus inside the image", () => {
    const { focus, focus2 } = demoInference("sample-a");
    for (const point of [focus, focus2]) {
      expect(point.x).toBeGreaterThanOrEqual(0);
      expect(point.x).toBeLessThanOrEqual(1);
      expect(point.y).toBeGreaterThanOrEqual(0);
      expect(point.y).toBeLessThanOrEqual(1);
    }
  });
});

describe("dataset stats", () => {
  it("totals 10,015 images", () => {
    expect(TOTAL_IMAGES).toBe(10015);
    expect(LESION_CLASSES.reduce((s, c) => s + c.count, 0)).toBe(10015);
  });

  it("class shares sum to 100%", () => {
    const total = LESION_CLASSES.reduce((s, c) => s + classShare(c), 0);
    expect(total).toBeCloseTo(100, 10);
    expect(classShare(LESION_CLASSES[0])).toBeCloseTo(66.95, 2);
  });

  it("80/20 split accounts for every image", () => {
    expect(SPLIT.trainCount + SPLIT.validationCount).toBe(TOTAL_IMAGES);
    expect(SPLIT.trainCount).toBe(8012);
    expect(SPLIT.validationCount).toBe(2003);
  });
});

describe("training data", () => {
  it("ends at 89% validation accuracy", () => {
    const last = TRAINING_HISTORY[TRAINING_HISTORY.length - 1];
    expect(last.valAccuracy).toBe(0.89);
    expect(last.epoch).toBe(15);
  });

  it("is 12 points above the 77% baseline", () => {
    expect(improvementOverBaseline()).toBe(12);
  });

  it("validation accuracy never decreases by more than a point between epochs", () => {
    for (let i = 1; i < TRAINING_HISTORY.length; i++) {
      expect(TRAINING_HISTORY[i].valAccuracy).toBeGreaterThanOrEqual(
        TRAINING_HISTORY[i - 1].valAccuracy - 0.01,
      );
    }
  });

  it("confusion matrix rows sum to 1", () => {
    for (const row of CONFUSION_MATRIX) {
      expect(row.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 10);
    }
    expect(CONFUSION_MATRIX).toHaveLength(7);
  });

  it("macro F1 is the mean of per-class F1", () => {
    expect(macroF1(PER_CLASS_METRICS)).toBeCloseTo(0.8, 2);
    expect(macroF1([])).toBe(0);
  });
});
