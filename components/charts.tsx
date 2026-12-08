import { LESION_CLASSES, classShare } from "@/lib/classes";
import { CLASS_ORDER, CONFUSION_MATRIX } from "@/lib/training";

/** Donut chart of the HAM10000 class distribution (SVG). */
export function DonutChart() {
  const radius = 80;
  const circumference = 2 * Math.PI * radius;
  // Pre-compute each segment's start offset (pure: no mutation during render).
  const segments = LESION_CLASSES.reduce<{ offset: number; frac: number }[]>(
    (acc, c) => {
      const frac = c.count / 10015;
      const prev = acc.length > 0 ? acc[acc.length - 1] : null;
      const offset = prev ? prev.offset + prev.frac * circumference : 0;
      return [...acc, { offset, frac }];
    },
    [],
  );
  return (
    <div className="flex flex-col items-center gap-4 sm:flex-row">
      <svg viewBox="0 0 200 200" className="h-52 w-52 shrink-0" role="img" aria-label="Donut chart of HAM10000 images by class">
        <circle cx="100" cy="100" r={radius} fill="none" stroke="#f1f5f9" strokeWidth="28" />
        {LESION_CLASSES.map((c, i) => {
          const frac = segments[i].frac;
          const dash = frac * circumference;
          return (
            <circle
              key={c.code}
              cx="100"
              cy="100"
              r={radius}
              fill="none"
              stroke={c.color}
              strokeWidth="28"
              strokeDasharray={`${dash} ${circumference - dash}`}
              strokeDashoffset={-segments[i].offset}
              transform="rotate(-90 100 100)"
            />
          );
        })}
        <text x="100" y="96" textAnchor="middle" className="fill-slate-900 text-2xl font-bold">
          10,015
        </text>
        <text x="100" y="116" textAnchor="middle" className="fill-slate-500 text-xs">
          images
        </text>
      </svg>
      <ul className="w-full space-y-1.5 text-sm">
        {LESION_CLASSES.map((c) => (
          <li key={c.code} className="flex items-center gap-2">
            <span className="h-3 w-3 shrink-0 rounded-sm" style={{ background: c.color }} aria-hidden="true" />
            <span className="flex-1 text-slate-700">{c.name}</span>
            <span className="font-mono font-semibold text-slate-900 tabular-nums">{c.count.toLocaleString()}</span>
            <span className="w-12 text-right text-slate-500 tabular-nums">{classShare(c).toFixed(1)}%</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export interface Series {
  label: string;
  color: string;
  dashed?: boolean;
  values: number[];
}

/** Hand-rolled SVG line chart. `yMax` is the top of the y-axis. */
export function LineChart({
  series,
  yMax,
  yLabel,
  formatY,
  xLabels = [1, 5, 10, 15],
  xCaption = "epoch (1–15)",
}: {
  series: Series[];
  yMax: number;
  yLabel: string;
  formatY: (v: number) => string;
  /** Epoch numbers labelled on the x-axis. */
  xLabels?: number[];
  /** X-axis caption, e.g. "epoch (1–6)". */
  xCaption?: string;
}) {
  const width = 640;
  const height = 260;
  const padL = 44;
  const padR = 12;
  const padT = 12;
  const padB = 28;
  const n = series[0].values.length;
  const x = (i: number) => padL + (i / (n - 1)) * (width - padL - padR);
  const y = (v: number) => padT + (1 - v / yMax) * (height - padT - padB);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * yMax);

  return (
    <figure>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full" role="img" aria-label={`${yLabel} over training epochs`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={padL} x2={width - padR} y1={y(t)} y2={y(t)} stroke="#e2e8f0" strokeWidth="1" />
            <text x={padL - 8} y={y(t) + 4} textAnchor="end" className="fill-slate-500 text-[11px]">
              {formatY(t)}
            </text>
          </g>
        ))}
        {series.map((s) => (
          <polyline
            key={s.label}
            points={s.values.map((v, i) => `${x(i)},${y(v)}`).join(" ")}
            fill="none"
            stroke={s.color}
            strokeWidth="2.5"
            strokeDasharray={s.dashed ? "6 4" : undefined}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        ))}
        {series.map((s) =>
          s.values.map((v, i) => (
            <circle key={`${s.label}-${i}`} cx={x(i)} cy={y(v)} r="3" fill={s.color} stroke="#fff" strokeWidth="1" />
          )),
        )}
        {xLabels.map((epoch) => (
          <text key={epoch} x={x(epoch - 1)} y={height - 8} textAnchor="middle" className="fill-slate-500 text-[11px]">
            {epoch}
          </text>
        ))}
        <text x={(width - padL) / 2 + padL} y={height} textAnchor="middle" className="fill-slate-400 text-[11px]" />
      </svg>
      <figcaption className="mt-1 flex flex-wrap items-center gap-4 text-xs text-slate-600">
        <span>
          <span className="font-semibold text-slate-800">X-axis:</span> {xCaption}
        </span>
        {series.map((s) => (
          <span key={s.label} className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-5 rounded" style={{ background: s.color }} aria-hidden="true" />
            {s.label}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

/** 7×7 confusion-matrix heatmap grid. Rows = true class, columns = predicted. */
export function ConfusionMatrix() {
  const names = [...CLASS_ORDER];
  const labelFor = (code: string) => LESION_CLASSES.find((c) => c.code === code)?.name ?? code;
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[560px] border-collapse text-center text-xs sm:text-sm">
        <caption className="pb-2 text-left text-xs text-slate-500">
          Rows: true class · Columns: predicted class · Values are fractions of each row (rows sum to 1.0). Darker teal = more images.
        </caption>
        <thead>
          <tr>
            <th scope="col" className="p-1.5 text-left font-semibold text-slate-600">True ↓ / Pred →</th>
            {names.map((code) => (
              <th key={code} scope="col" className="p-1.5 font-semibold text-slate-600" title={labelFor(code)}>
                {code}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {CONFUSION_MATRIX.map((row, i) => (
            <tr key={names[i]}>
              <th scope="row" className="p-1.5 text-left font-semibold text-slate-600" title={labelFor(names[i])}>
                {names[i]}
              </th>
              {row.map((v, j) => (
                <td
                  key={j}
                  className="rounded-md p-2 font-mono tabular-nums"
                  style={{
                    background: `rgba(13, 148, 136, ${v.toFixed(2)})`,
                    color: v > 0.45 ? "#ffffff" : "#0f172a",
                  }}
                  title={`True ${labelFor(names[i])}, predicted ${labelFor(names[j])}: ${(v * 100).toFixed(0)}%`}
                >
                  {v.toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
