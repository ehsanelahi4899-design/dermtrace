/**
 * Live-model client — calls the real Flask backend (backend/app.py).
 *
 * The backend runs the trained PyTorch models: four image-only models
 * (ResNet-50, ResNet-18, VGG16, InceptionV3) plus the hybrid
 * image+patient-data model. It is a separate process — start it first:
 *
 *   cd backend && python app.py        # → http://127.0.0.1:5000
 *
 * The base URL comes from NEXT_PUBLIC_API_URL (default
 * http://127.0.0.1:5000). If the backend is not running, fetch throws
 * and the Analyse page shows the "not connected" message with the
 * command to start it — it never invents a live result.
 */

import type { ClassProbability } from "./inference";
import { LESION_CLASSES } from "./classes";

/** Lesion sites the hybrid model's metadata encoder knows, in the
 *  order the encoder was fitted on (from phase2/common.py). A site
 *  outside this list is encoded as "unknown" by the backend. */
export const LESION_SITES = [
  "abdomen",
  "acral",
  "back",
  "chest",
  "ear",
  "face",
  "foot",
  "genital",
  "hand",
  "lower extremity",
  "neck",
  "scalp",
  "trunk",
  "unknown",
  "upper extremity",
] as const;

export type LesionSite = (typeof LESION_SITES)[number];

export interface PatientInfo {
  /** Age in years. */
  age: number;
  sex: "female" | "male";
  site: LesionSite;
}

export interface LiveComparison {
  model: string;
  label: string;
  code: string;
  /** Confidence in percent (0–100). */
  confidence: number;
  /** Measured test accuracy in percent (n = 1,019), from the grouped test set. */
  test_accuracy: number;
}

export interface LiveHybrid {
  model: string;
  label: string;
  code: string;
  /** Confidence in percent (0–100). */
  confidence: number;
  /** Measured test accuracy in percent (n = 1,019). */
  test_accuracy: number | null;
  note: string;
}

export interface LiveResult {
  /** Top prediction from ResNet-50 (the main model). */
  main: { model: string; label: string; code: string; confidence: number };
  /** All 7 class probabilities for ResNet-50, highest first, in percent. */
  probabilities: { name: string; code: string; pct: number }[];
  /** One entry per image-only model, each with its measured test accuracy. */
  comparison: LiveComparison[];
  /** Uploaded photo as a data URI. */
  original_uri: string;
  /** Grad-CAM heatmap overlay (ResNet-50) as a data URI. */
  overlay_uri: string;
  /** Hybrid prediction, or null when patient info was missing/unavailable. */
  hybrid: LiveHybrid | null;
  hybrid_note: string | null;
  disclaimer: string;
}

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:5000";

export interface PatientInfoCheck {
  /** Complete, valid patient info for the hybrid model, or null. */
  patient: PatientInfo | null;
  /**
   * Guidance for the form: null while nothing is entered (the fields
   * are optional), otherwise what is still needed — or confirmation
   * that the hybrid result will be included.
   */
  message: string | null;
}

/**
 * Check the optional patient-info fields. The hybrid model needs all
 * three; a partial or invalid entry used to be dropped silently, so
 * the user could not tell why no hybrid result came back.
 */
export function checkPatientInfo(
  ageInput: string,
  sex: string,
  site: string,
): PatientInfoCheck {
  const ageText = ageInput.trim();
  if (ageText === "" && sex === "" && site === "") {
    return { patient: null, message: null };
  }

  const age = Number(ageText);
  const ageValid =
    ageText !== "" && Number.isFinite(age) && age > 0 && age <= 120;
  const sexValid = sex === "female" || sex === "male";
  const siteValid = (LESION_SITES as readonly string[]).includes(site);

  if (ageValid && sexValid && siteValid) {
    return {
      patient: { age, sex, site: site as LesionSite },
      message: "Patient information complete — the hybrid result will be included.",
    };
  }

  const problems: string[] = [];
  if (ageText !== "" && !ageValid) {
    problems.push("age needs to be between 1 and 120");
  }
  const missing: string[] = [];
  if (ageText === "") missing.push("age");
  if (!sexValid) missing.push("sex");
  if (!siteValid) missing.push("lesion site");
  if (missing.length > 0) {
    problems.push(`add ${missing.join(" and ")}`);
  }
  const detail = problems.join(", and ");
  return {
    patient: null,
    message: `To also get the hybrid result, ${detail}.`,
  };
}

/** Error thrown when the live backend cannot be reached at all. */
export class BackendUnreachableError extends Error {
  constructor() {
    super(
      "Live backend not connected — start it with: cd backend && python app.py (then open http://127.0.0.1:5000).",
    );
    this.name = "BackendUnreachableError";
  }
}

/**
 * Send one photo (and optional patient info) to the live backend.
 * Returns the real predictions. Throws BackendUnreachableError when
 * the backend is down, or Error with the API's message on a 400.
 *
 * The request times out after `timeoutMs` (90s by default — five
 * models on CPU can be slow, but not that slow). Without a timeout a
 * hung backend left the Analyse page on "Contacting live model…"
 * forever, with the run button disabled and no way to retry.
 */
export async function predictLive(
  photo: File,
  patient: PatientInfo | null,
  timeoutMs = 90_000,
): Promise<LiveResult> {
  const form = new FormData();
  form.append("photo", photo);
  if (patient) {
    form.append("age", String(patient.age));
    form.append("sex", patient.sex);
    form.append("site", patient.site);
  }
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  let res: Response;
  let data: (LiveResult & { error?: string }) | null = null;
  try {
    res = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
    // A crashed backend (or a proxy in front of it) can answer with an
    // HTML error page instead of JSON. Parsing that unguarded threw a
    // raw "Unexpected token" syntax error at the user, so parse
    // defensively and report the HTTP status instead.
    try {
      data = (await res.json()) as LiveResult & { error?: string };
    } catch {
      if (timedOut) throw new Error("timed out reading the response");
      data = null;
    }
  } catch {
    if (timedOut) {
      throw new Error(
        "The live backend took too long to respond — check it is still running, then try again.",
      );
    }
    throw new BackendUnreachableError();
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    throw new Error(data?.error ?? `Backend error (HTTP ${res.status}).`);
  }
  if (!data) {
    throw new Error(
      "The live backend returned an unexpected response — please try again.",
    );
  }
  return data;
}

export interface ModelAgreement {
  /** Image-only models whose top prediction matches the main model. */
  agreeing: number;
  /** Image-only models compared (the main model included). */
  total: number;
  /** Models that predicted a different class, with what they chose. */
  dissenting: { model: string; label: string }[];
  /** Whether the hybrid model matches the main model, or null when
   *  there is no hybrid result for this photo. */
  hybridAgrees: boolean | null;
}

/**
 * Summarise how consistently the models answered this photo: how many
 * of the image-only models agree with the main (ResNet-50) prediction,
 * which ones chose a different class, and whether the hybrid model
 * agrees. Agreement shows consistency between models — it is not
 * evidence that the shared answer is correct.
 */
export function modelAgreement(result: LiveResult): ModelAgreement {
  const dissenting = result.comparison
    .filter((c) => c.code !== result.main.code)
    .map((c) => ({ model: c.model, label: c.label }));
  return {
    agreeing: result.comparison.length - dissenting.length,
    total: result.comparison.length,
    dissenting,
    hybridAgrees: result.hybrid
      ? result.hybrid.code === result.main.code
      : null,
  };
}

/** Convert the API's percent probabilities into the app's 0–1 format. */
export function liveProbabilities(result: LiveResult): ClassProbability[] {
  const colorFor = (code: string) =>
    LESION_CLASSES.find((c) => c.code === code)?.color ?? "#64748b";
  return result.probabilities.map((p) => ({
    code: p.code,
    name: p.name,
    probability: p.pct / 100,
    color: colorFor(p.code),
  }));
}
