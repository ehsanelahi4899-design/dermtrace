import { mulberry32 } from "@/lib/inference";
import { lesionBlobPath, lesionSpeckles, type SampleImageDef } from "@/lib/samples";

/**
 * Procedural placeholder "skin image": an abstract skin-toned field
 * with an irregular pigmented blob. Drawn entirely with SVG — no
 * medical photography is used anywhere in this demo.
 */
export function SampleImageSvg({
  sample,
  className,
  title,
}: {
  sample: SampleImageDef;
  className?: string;
  title?: string;
}) {
  const textureRand = mulberry32(sample.seed + 5000);
  const texture = Array.from({ length: 8 }, (_, i) => ({
    id: i,
    cx: 15 + textureRand() * 70,
    cy: 12 + textureRand() * 76,
    rx: 6 + textureRand() * 10,
    ry: 2 + textureRand() * 4,
  }));

  return (
    <svg
      viewBox="0 0 100 100"
      preserveAspectRatio="xMidYMid slice"
      className={className}
      role="img"
      aria-label={title ?? `${sample.label} — procedural placeholder image, not a real lesion photograph`}
    >
      <defs>
        <radialGradient id={`skin-${sample.id}`} cx="42%" cy="38%" r="80%">
          <stop offset="0%" stopColor={sample.skin} />
          <stop offset="100%" stopColor={sample.skin} stopOpacity="0.82" />
        </radialGradient>
        <radialGradient id={`lesion-${sample.id}`} cx="45%" cy="42%" r="70%">
          <stop offset="0%" stopColor={sample.accent} />
          <stop offset="65%" stopColor={sample.lesion} />
          <stop offset="100%" stopColor={sample.lesion} stopOpacity="0.85" />
        </radialGradient>
      </defs>
      <rect width="100" height="100" fill={`url(#skin-${sample.id})`} />
      {texture.map((t) => (
        <ellipse key={t.id} cx={t.cx} cy={t.cy} rx={t.rx} ry={t.ry} fill="#ffffff" opacity={0.05} />
      ))}
      <path
        d={`${lesionBlobPath(sample)} Z`}
        fill={`url(#lesion-${sample.id})`}
        stroke={sample.accent}
        strokeWidth="1.2"
        strokeOpacity="0.6"
      />
      {lesionSpeckles(sample).map((s, i) => (
        <circle key={i} cx={s.x} cy={s.y} r={s.r} fill={sample.accent} opacity={s.opacity} />
      ))}
    </svg>
  );
}
