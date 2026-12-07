import { mulberry32 } from "./inference";

/**
 * Built-in sample images.
 *
 * These are PROCEDURAL placeholders — abstract skin-toned shapes drawn
 * with SVG — not photographs of real lesions. No medical imagery is
 * downloaded or bundled. Each sample is labelled neutrally ("Sample A")
 * and exists so the demo can be tried without uploading anything.
 */

export interface SampleImageDef {
  id: string;
  label: string;
  /** Skin-tone base colour. */
  skin: string;
  /** Lesion fill colour. */
  lesion: string;
  /** Lesion accent / speckle colour. */
  accent: string;
  /** Seed driving the blob shape. */
  seed: number;
  /** Rough lesion size as a fraction of the frame. */
  size: number;
}

export const SAMPLE_IMAGES: SampleImageDef[] = [
  { id: "sample-a", label: "Sample A", skin: "#e8b98d", lesion: "#6b3a1f", accent: "#3d2110", seed: 11, size: 0.34 },
  { id: "sample-b", label: "Sample B", skin: "#d9a06f", lesion: "#8a4b2a", accent: "#5c2f16", seed: 23, size: 0.42 },
  { id: "sample-c", label: "Sample C", skin: "#f0c39a", lesion: "#4a2c14", accent: "#7a4a22", seed: 37, size: 0.3 },
  { id: "sample-d", label: "Sample D", skin: "#c98d5f", lesion: "#a34a3a", accent: "#6e2f24", seed: 41, size: 0.38 },
  { id: "sample-e", label: "Sample E", skin: "#eec39c", lesion: "#7c5a33", accent: "#4f3a1e", seed: 53, size: 0.45 },
  { id: "sample-f", label: "Sample F", skin: "#dfa878", lesion: "#5b2d1a", accent: "#2e1608", seed: 67, size: 0.32 },
];

/** Irregular closed blob path for the lesion, in a 100×100 viewBox. */
export function lesionBlobPath(sample: SampleImageDef): string {
  const rand = mulberry32(sample.seed);
  const points = 14;
  return Array.from({ length: points }, (_, i) => {
    const r = sample.size * 100 * (0.75 + rand() * 0.5);
    const angle = (i / points) * Math.PI * 2;
    const x = 50 + r * Math.cos(angle);
    const y = 50 + r * Math.sin(angle) * 0.9;
    return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
}

export interface Speckle {
  x: number;
  y: number;
  r: number;
  opacity: number;
}

/** Pigment speckles inside the lesion. */
export function lesionSpeckles(sample: SampleImageDef): Speckle[] {
  const rand = mulberry32(sample.seed + 1000);
  return Array.from({ length: 26 }, () => {
    const angle = rand() * Math.PI * 2;
    const dist = rand() * sample.size * 85;
    return {
      x: 50 + dist * Math.cos(angle),
      y: 50 + dist * Math.sin(angle),
      r: 0.8 + rand() * 2.2,
      opacity: 0.25 + rand() * 0.5,
    };
  });
}

/** Full standalone SVG markup for a sample, so it can be rasterised on a canvas. */
export function sampleSvgString(sample: SampleImageDef): string {
  const speckles = lesionSpeckles(sample)
    .map(
      (s) =>
        `<circle cx="${s.x.toFixed(1)}" cy="${s.y.toFixed(1)}" r="${s.r.toFixed(1)}" fill="${sample.accent}" opacity="${s.opacity.toFixed(2)}"/>`,
    )
    .join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="480" height="480" viewBox="0 0 100 100"><defs><radialGradient id="skin" cx="42%" cy="38%" r="80%"><stop offset="0%" stop-color="${sample.skin}"/><stop offset="100%" stop-color="${sample.skin}" stop-opacity="0.82"/></radialGradient><radialGradient id="lesion" cx="45%" cy="42%" r="70%"><stop offset="0%" stop-color="${sample.accent}"/><stop offset="65%" stop-color="${sample.lesion}"/><stop offset="100%" stop-color="${sample.lesion}" stop-opacity="0.85"/></radialGradient></defs><rect width="100" height="100" fill="url(#skin)"/><path d="${lesionBlobPath(sample)} Z" fill="url(#lesion)" stroke="${sample.accent}" stroke-width="1.2" stroke-opacity="0.6"/>${speckles}</svg>`;
}

/** Data URL for a sample image, usable as an <img> src or canvas source. */
export function sampleSvgDataUrl(sample: SampleImageDef): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(sampleSvgString(sample))}`;
}
