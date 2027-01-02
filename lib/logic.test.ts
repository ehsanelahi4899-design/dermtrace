import { describe, expect, it } from "vitest";
import {
  demoInference,
  hashString,
  mulberry32,
  normalizeProbabilities,
  softmax,
  summariseProbabilities,
  type ClassProbability,
} from "./inference";
import {
  LESION_CLASSES,
  TOTAL_IMAGES,
  SPLIT,
  classShare,
  classesForCharacter,
  summariseClasses,
} from "./classes";
import {
  BEST_MODEL,
  CONFUSION_COUNTS,
  CONFUSION_MATRIX,
  HYBRID_HISTORY,
  MAJORITY_BASELINE,
  MODEL_RESULTS,
  PER_CLASS_METRICS,
  improvementOverBaseline,
  macroF1,
} from "./training";
import {
  LESION_SITES,
  checkPatientInfo,
  liveProbabilities,
  modelAgreement,
  predictLive,
  type LiveResult,
} from "./live";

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

describe("summariseProbabilities", () => {
  const entry = (code: string, probability: number): ClassProbability => ({
    code,
    name: code,
    probability,
    color: "#000000",
  });

  it("flags a close call and totals the top three", () => {
    const summary = summariseProbabilities([
      entry("nv", 0.4),
      entry("mel", 0.35),
      entry("bkl", 0.15),
      entry("bcc", 0.1),
    ]);
    expect(summary?.top.code).toBe("nv");
    expect(summary?.runnerUp?.code).toBe("mel");
    expect(summary?.marginPoints).toBeCloseTo(5, 10);
    expect(summary?.topThreeShare).toBeCloseTo(90, 10);
    expect(summary?.closeness).toBe("close");
  });

  it("sorts a copy, so unsorted input is left untouched", () => {
    const input = [entry("mel", 0.1), entry("nv", 0.7), entry("bkl", 0.2)];
    const summary = summariseProbabilities(input);
    expect(summary?.top.code).toBe("nv");
    expect(summary?.closeness).toBe("clear");
    expect(input.map((p) => p.code)).toEqual(["mel", "nv", "bkl"]);
    expect(summariseProbabilities([])).toBeNull();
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
    expect(SPLIT.trainCount).toBe(7989);
    expect(SPLIT.validationCount).toBe(1007);
    expect(SPLIT.testCount).toBe(1019);
    expect(SPLIT.trainCount + SPLIT.validationCount + SPLIT.testCount).toBe(TOTAL_IMAGES);
  });
});

describe("measured results", () => {
  it("lists six models with the unfrozen hybrid best", () => {
    expect(MODEL_RESULTS).toHaveLength(6);
    expect(BEST_MODEL.name).toContain("Hybrid");
    expect(BEST_MODEL.testAccuracy).toBeCloseTo(0.8273, 4);
    expect(MODEL_RESULTS[1].name).toContain("frozen");
    expect(MODEL_RESULTS[1].testAccuracy).toBeCloseTo(0.8175, 4);
    expect(MODEL_RESULTS[2].name).toBe("ResNet-50");
    expect(MODEL_RESULTS[2].testAccuracy).toBeCloseTo(0.8096, 4);
  });

  it("headline is the measured grouped hybrid result", () => {
    expect(BEST_MODEL.testAccuracy).toBeCloseTo(0.8273, 4);
    for (const m of MODEL_RESULTS) {
      expect(m.testAccuracy).toBeLessThanOrEqual(BEST_MODEL.testAccuracy);
    }
  });

  it("hybrid beats the majority-class baseline by about 15 points", () => {
    expect(MAJORITY_BASELINE).toBeCloseTo(688 / 1019, 4);
    expect(improvementOverBaseline()).toBe(15.2);
  });

  it("hybrid history is 6 real epochs, best val 81.53% at epoch 4", () => {
    expect(HYBRID_HISTORY).toHaveLength(6);
    expect(HYBRID_HISTORY.map((e) => e.epoch)).toEqual([1, 2, 3, 4, 5, 6]);
    const best = HYBRID_HISTORY.reduce((a, b) => (b.valAccuracy > a.valAccuracy ? b : a));
    expect(best.epoch).toBe(4);
    expect(best.valAccuracy).toBeCloseTo(0.8153, 4);
  });

  it("confusion matrix rows sum to 1 and counts match supports", () => {
    expect(CONFUSION_MATRIX).toHaveLength(7);
    for (const row of CONFUSION_MATRIX) {
      expect(row.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 10);
    }
    const supports = PER_CLASS_METRICS.map((m) => m.support);
    // Rows are in display order (nv, mel, bkl, bcc, akiec, vasc, df).
    const displaySupports = [688, 117, 102, 52, 35, 14, 11];
    expect(supports).toEqual(displaySupports);
    CONFUSION_COUNTS.forEach((row, i) => {
      expect(row.reduce((s, v) => s + v, 0)).toBe(displaySupports[i]);
    });
  });

  it("macro F1 is the mean of per-class F1", () => {
    // The listed per-class F1s are rounded to 4 decimals; their mean
    // matches the eval file's 0.707 from unrounded values.
    expect(macroF1(PER_CLASS_METRICS)).toBeCloseTo(0.707, 3);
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

  it("patient info: empty fields are fine and need no message", () => {
    expect(checkPatientInfo("", "", "")).toEqual({ patient: null, message: null });
    expect(checkPatientInfo("  ", "", "")).toEqual({ patient: null, message: null });
  });

  it("patient info: complete valid fields give the hybrid patient", () => {
    const check = checkPatientInfo("55", "female", "back");
    expect(check.patient).toEqual({ age: 55, sex: "female", site: "back" });
    expect(check.message).toContain("hybrid result will be included");
  });

  it("patient info: partial fields say what is still missing", () => {
    const check = checkPatientInfo("55", "", "");
    expect(check.patient).toBeNull();
    expect(check.message).toContain("add sex and lesion site");

    const noAge = checkPatientInfo("", "male", "face");
    expect(noAge.patient).toBeNull();
    expect(noAge.message).toContain("add age");
  });

  it("patient info: an out-of-range age is flagged, not dropped silently", () => {
    for (const badAge of ["0", "121", "-3", "abc"]) {
      const check = checkPatientInfo(badAge, "male", "face");
      expect(check.patient).toBeNull();
      expect(check.message).toContain("age needs to be between 1 and 120");
    }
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

  it("summarises how many models agree with the main prediction", () => {
    const fake: LiveResult = {
      main: { model: "ResNet-50", label: "Melanocytic nevus", code: "nv", confidence: 80 },
      probabilities: [],
      comparison: [
        { model: "ResNet-50", label: "Melanocytic nevus", code: "nv", confidence: 80, test_accuracy: 81 },
        { model: "ResNet-18", label: "Melanocytic nevus", code: "nv", confidence: 70, test_accuracy: 78.3 },
        { model: "VGG16", label: "Melanoma", code: "mel", confidence: 55, test_accuracy: 67 },
        { model: "InceptionV3", label: "Melanocytic nevus", code: "nv", confidence: 65, test_accuracy: 72.6 },
      ],
      original_uri: "",
      overlay_uri: "",
      hybrid: {
        model: "Hybrid",
        label: "Melanoma",
        code: "mel",
        confidence: 60,
        test_accuracy: null,
        note: "",
      },
      hybrid_note: null,
      disclaimer: "",
    };
    expect(modelAgreement(fake)).toEqual({
      agreeing: 3,
      total: 4,
      dissenting: [{ model: "VGG16", label: "Melanoma" }],
      hybridAgrees: false,
    });
  });

  it("model agreement handles no comparison and no hybrid result", () => {
    const fake: LiveResult = {
      main: { model: "ResNet-50", label: "Melanoma", code: "mel", confidence: 60 },
      probabilities: [],
      comparison: [],
      original_uri: "",
      overlay_uri: "",
      hybrid: null,
      hybrid_note: null,
      disclaimer: "",
    };
    expect(modelAgreement(fake)).toEqual({
      agreeing: 0,
      total: 0,
      dissenting: [],
      hybridAgrees: null,
    });
  });

  it("predictLive reports the HTTP status when the backend returns HTML, not JSON", async () => {
    const originalFetch = globalThis.fetch;
    const photo = new File(["x"], "lesion.jpg", { type: "image/jpeg" });
    try {
      // A crashed backend answers with an HTML error page; this used
      // to surface as a raw "Unexpected token" JSON syntax error.
      globalThis.fetch = async () =>
        new Response("<html><body>Internal Server Error</body></html>", {
          status: 500,
          headers: { "content-type": "text/html" },
        });
      await expect(predictLive(photo, null)).rejects.toThrow(
        "Backend error (HTTP 500).",
      );

      globalThis.fetch = async () =>
        new Response("<html><body>OK</body></html>", {
          status: 200,
          headers: { "content-type": "text/html" },
        });
      await expect(predictLive(photo, null)).rejects.toThrow(
        "unexpected response",
      );

      // A JSON error body still passes its own message through.
      globalThis.fetch = async () =>
        new Response(JSON.stringify({ error: "No photo uploaded." }), {
          status: 400,
          headers: { "content-type": "application/json" },
        });
      await expect(predictLive(photo, null)).rejects.toThrow(
        "No photo uploaded.",
      );
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("predictLive times out instead of hanging on a stuck backend", async () => {
    const originalFetch = globalThis.fetch;
    const photo = new File(["x"], "lesion.jpg", { type: "image/jpeg" });
    try {
      // A backend that accepts the request but never answers used to
      // leave the page on "Contacting live model…" forever.
      globalThis.fetch = (_url, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () =>
            reject(new DOMException("Aborted", "AbortError")),
          );
        });
      await expect(predictLive(photo, null, 10)).rejects.toThrow(
        "took too long to respond",
      );
    } finally {
      globalThis.fetch = originalFetch;
    }
  });
});

describe("classesForCharacter", () => {
  it("returns every class for All", () => {
    expect(classesForCharacter("All")).toHaveLength(7);
  });

  it("filters by clinical character", () => {
    expect(classesForCharacter("Benign").map((c) => c.code)).toEqual([
      "nv",
      "bkl",
      "vasc",
      "df",
    ]);
    expect(classesForCharacter("Malignant").map((c) => c.code)).toEqual([
      "mel",
      "bcc",
    ]);
    expect(classesForCharacter("Pre-malignant").map((c) => c.code)).toEqual([
      "akiec",
    ]);
  });

  it("summarises the filtered image total and share", () => {
    const malignant = summariseClasses(classesForCharacter("Malignant"));
    expect(malignant.images).toBe(1113 + 514);
    expect(malignant.share).toBeCloseTo((1627 / TOTAL_IMAGES) * 100, 10);
    expect(summariseClasses(classesForCharacter("All")).images).toBe(
      TOTAL_IMAGES,
    );
  });
});
