import { describe, expect, it } from "vitest";
import {
  demoInference,
  hashString,
  mulberry32,
  normalizeProbabilities,
  softmax,
} from "./inference";
import { LESION_CLASSES, TOTAL_IMAGES, SPLIT, classShare } from "./classes";
import {
  BEST_MODEL,
  CONFUSION_COUNTS,
  CONFUSION_MATRIX,
  HYBRID_HISTORY,
  MAJORITY_BASELINE,
  MODEL_RESULTS,
  PER_CLASS_METRICS,
  THESIS_HEADLINE,
  improvementOverBaseline,
  macroF1,
} from "./training";
import { LESION_SITES, liveProbabilities, type LiveResult } from "./live";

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

  it("80/10/10 split accounts for every image", () => {
    expect(SPLIT.trainCount).toBe(8012);
    expect(SPLIT.validationCount).toBe(1001);
    expect(SPLIT.testCount).toBe(1002);
    expect(SPLIT.trainCount + SPLIT.validationCount + SPLIT.testCount).toBe(TOTAL_IMAGES);
  });
});

describe("measured rebuild results", () => {
  it("lists six models with the unfrozen hybrid best", () => {
    expect(MODEL_RESULTS).toHaveLength(6);
    expect(BEST_MODEL.name).toContain("Hybrid");
    expect(BEST_MODEL.testAccuracy).toBeCloseTo(0.8593, 4);
    expect(MODEL_RESULTS[1].name).toContain("frozen");
    expect(MODEL_RESULTS[1].testAccuracy).toBeCloseTo(0.8493, 4);
    expect(MODEL_RESULTS[2].name).toBe("ResNet-50");
    expect(MODEL_RESULTS[2].testAccuracy).toBeCloseTo(0.8463, 4);
  });

  it("never claims the 89% thesis headline as a measured result", () => {
    // 89% is kept only as the thesis claim, separate from measurements.
    expect(THESIS_HEADLINE.valAccuracy).toBe(0.89);
    for (const m of MODEL_RESULTS) {
      expect(m.testAccuracy).toBeLessThan(0.89);
    }
    expect(BEST_MODEL.testAccuracy).toBeGreaterThan(0.84);
  });

  it("hybrid beats the majority-class baseline by about 19 points", () => {
    expect(MAJORITY_BASELINE).toBeCloseTo(671 / 1002, 4);
    expect(improvementOverBaseline()).toBe(19);
  });

  it("hybrid history is 6 real epochs, best val 86.81% at epoch 6", () => {
    expect(HYBRID_HISTORY).toHaveLength(6);
    expect(HYBRID_HISTORY.map((e) => e.epoch)).toEqual([1, 2, 3, 4, 5, 6]);
    const best = HYBRID_HISTORY.reduce((a, b) => (b.valAccuracy > a.valAccuracy ? b : a));
    expect(best.epoch).toBe(6);
    expect(best.valAccuracy).toBeCloseTo(0.8681, 4);
  });

  it("confusion matrix rows sum to 1 and counts match supports", () => {
    expect(CONFUSION_MATRIX).toHaveLength(7);
    for (const row of CONFUSION_MATRIX) {
      expect(row.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 10);
    }
    const supports = PER_CLASS_METRICS.map((m) => m.support);
    // Rows are in display order (nv, mel, bkl, bcc, akiec, vasc, df).
    const displaySupports = [671, 112, 110, 52, 32, 14, 11];
    expect(supports).toEqual(displaySupports);
    CONFUSION_COUNTS.forEach((row, i) => {
      expect(row.reduce((s, v) => s + v, 0)).toBe(displaySupports[i]);
    });
  });

  it("macro F1 is the mean of per-class F1", () => {
    // The listed per-class F1s are rounded to 4 decimals; their mean
    // is 0.7991, matching the eval file's 0.7991 from unrounded values.
    expect(macroF1(PER_CLASS_METRICS)).toBeCloseTo(0.7991, 4);
    expect(macroF1([])).toBe(0);
  });
});

describe("live API helpers", () => {
  it("knows the hybrid encoder's lesion sites", () => {
    expect(LESION_SITES).toHaveLength(15);
    expect(LESION_SITES).toContain("abdomen");
    expect(LESION_SITES).toContain("back");
    expect(LESION_SITES).toContain("face");
  });

  it("converts API percents to 0–1 probabilities", () => {
    const fake: LiveResult = {
      main: { model: "ResNet-50", label: "Melanocytic nevus", code: "nv", confidence: 97.4 },
      probabilities: [
        { name: "Melanocytic nevus", code: "nv", pct: 97.4 },
        { name: "Melanoma", code: "mel", pct: 2.6 },
      ],
      comparison: [],
      original_uri: "",
      overlay_uri: "",
      hybrid: null,
      hybrid_note: null,
      disclaimer: "",
    };
    const out = liveProbabilities(fake);
    expect(out[0].probability).toBeCloseTo(0.974, 3);
    expect(out[0].code).toBe("nv");
    expect(out[1].probability).toBeCloseTo(0.026, 3);
  });
});
