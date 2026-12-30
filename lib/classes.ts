/**
 * HAM10000 dataset facts and the seven lesion classes.
 *
 * The counts below are the real published HAM10000 statistics
 * (Tschandl, Rosendahl & Kittler, 2018): 10,015 dermatoscopic images
 * across seven diagnostic categories. They are reference data for the
 * portfolio demo — no images from the dataset are bundled here.
 */

export interface LesionClass {
  /** Short code used in the HAM10000 metadata (e.g. "nv"). */
  code: string;
  /** Full diagnostic name. */
  name: string;
  /** Short code + name, e.g. "nv — Melanocytic nevus". */
  label: string;
  /** Number of images in HAM10000. */
  count: number;
  /** Plain-English description for non-clinicians. */
  description: string;
  /** Typical clinical character (benign / malignant / pre-malignant). */
  character: "Benign" | "Malignant" | "Pre-malignant";
  /** Chart colour (hex). */
  color: string;
}

export const LESION_CLASSES: LesionClass[] = [
  {
    code: "nv",
    name: "Melanocytic nevus",
    label: "nv — Melanocytic nevus",
    count: 6705,
    description:
      "A common mole: a cluster of pigment-producing cells. Most moles are harmless, but any mole that changes shape, colour or size should be checked by a clinician.",
    character: "Benign",
    color: "#0d9488",
  },
  {
    code: "mel",
    name: "Melanoma",
    label: "mel — Melanoma",
    count: 1113,
    description:
      "A serious form of skin cancer that starts in pigment-producing cells. It can spread if not caught early, which is why early detection research matters so much.",
    character: "Malignant",
    color: "#dc2626",
  },
  {
    code: "bkl",
    name: "Benign keratosis",
    label: "bkl — Benign keratosis",
    count: 1099,
    description:
      "A common non-cancerous skin growth (including seborrheic keratosis and solar lentigo). Often waxy or scaly-looking, and frequently mistaken for melanoma.",
    character: "Benign",
    color: "#2563eb",
  },
  {
    code: "bcc",
    name: "Basal cell carcinoma",
    label: "bcc — Basal cell carcinoma",
    count: 514,
    description:
      "The most common type of skin cancer. It grows slowly and rarely spreads, but it does need treatment — it often looks like a pearly bump or a sore that won't heal.",
    character: "Malignant",
    color: "#d97706",
  },
  {
    code: "akiec",
    name: "Actinic keratosis",
    label: "akiec — Actinic keratosis",
    count: 327,
    description:
      "A rough, scaly patch caused by years of sun exposure. It is pre-cancerous: a small proportion can develop into squamous cell carcinoma if left untreated.",
    character: "Pre-malignant",
    color: "#7c3aed",
  },
  {
    code: "vasc",
    name: "Vascular lesion",
    label: "vasc — Vascular lesion",
    count: 142,
    description:
      "A lesion made of blood vessels (including angiomas and angiokeratomas). Usually red or purple, and usually harmless — but they can resemble melanoma to the untrained eye.",
    character: "Benign",
    color: "#db2777",
  },
  {
    code: "df",
    name: "Dermatofibroma",
    label: "df — Dermatofibroma",
    count: 115,
    description:
      "A small, firm, harmless bump in the skin, often on the legs. It is benign and usually needs no treatment, though it can be confused with other lesions.",
    character: "Benign",
    color: "#059669",
  },
];

export const TOTAL_IMAGES = LESION_CLASSES.reduce((sum, c) => sum + c.count, 0); // 10,015

/** Share of the dataset belonging to each class, in percent. */
export function classShare(lesionClass: LesionClass): number {
  return (lesionClass.count / TOTAL_IMAGES) * 100;
}

/** Lesion-grouped train / validation / test split used in training (seed 42). */
export const SPLIT = {
  trainCount: 7989,
  validationCount: 1007,
  testCount: 1019,
  get trainFraction(): number {
    return this.trainCount / TOTAL_IMAGES;
  },
  get validationFraction(): number {
    return this.validationCount / TOTAL_IMAGES;
  },
  get testFraction(): number {
    return this.testCount / TOTAL_IMAGES;
  },
} as const;

/** Classes sorted by dataset size, largest first. */
export function classesBySize(): LesionClass[] {
  return [...LESION_CLASSES].sort((a, b) => b.count - a.count);
}

/** Filter choices for the class reference cards. */
export type ClassCharacterFilter = "All" | LesionClass["character"];

/**
 * Classes matching a character filter ("All" returns every class).
 * Lets the dataset explorer show just the benign, malignant or
 * pre-malignant classes instead of all seven at once.
 */
export function classesForCharacter(
  filter: ClassCharacterFilter,
): LesionClass[] {
  if (filter === "All") return [...LESION_CLASSES];
  return LESION_CLASSES.filter((c) => c.character === filter);
}

/** Image total and dataset share for a set of classes. */
export function summariseClasses(classes: LesionClass[]): {
  images: number;
  share: number;
} {
  const images = classes.reduce((sum, c) => sum + c.count, 0);
  return { images, share: (images / TOTAL_IMAGES) * 100 };
}
