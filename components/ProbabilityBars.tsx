"use client";

import {
  summariseProbabilities,
  type ClassProbability,
} from "@/lib/inference";

/** Horizontal probability distribution across the 7 classes. */
export function ProbabilityBars({
  probabilities,
  animate = true,
}: {
  probabilities: ClassProbability[];
  animate?: boolean;
}) {
  const max = probabilities[0]?.probability ?? 1;
  const summary = summariseProbabilities(probabilities);
  return (
    <>
    <ol className="space-y-2.5" aria-label="Predicted probability for each lesion class">
      {probabilities.map((p, i) => (
        <li key={p.code} className="group">
          <div className="mb-1 flex items-baseline justify-between gap-2 text-sm">
            <span className="font-medium text-slate-700">
              <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: p.color }} aria-hidden="true" />
              {i + 1}. {p.name}
              {i === 0 && (
                <span className="ml-2 rounded-full bg-teal-100 px-2 py-0.5 text-[11px] font-semibold text-teal-800">
                  Predicted
                </span>
              )}
            </span>
            <span className="font-mono font-semibold text-slate-900 tabular-nums">
              {(p.probability * 100).toFixed(1)}%
            </span>
          </div>
          <div
            className="h-2.5 overflow-hidden rounded-full bg-slate-100"
            role="progressbar"
            aria-valuenow={Math.round(p.probability * 100)}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label={`${p.name} probability`}
          >
            <div
              className="h-full rounded-full"
              style={{
                width: `${(p.probability / max) * 100}%`,
                background: p.color,
                transition: animate ? "width 700ms ease-out" : undefined,
              }}
            />
          </div>
        </li>
      ))}
    </ol>
    {summary?.runnerUp && (
      <p className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-sm leading-relaxed text-slate-700">
        <strong className="text-slate-900">
          {summary.closeness === "close"
            ? "A close call: "
            : summary.closeness === "clear"
              ? "A clear lead: "
              : "A moderate lead: "}
        </strong>
        {summary.top.name} leads the runner-up, {summary.runnerUp.name}, by{" "}
        <span className="font-mono font-semibold tabular-nums">
          {summary.marginPoints.toFixed(1)} points
        </span>
        , and the top three classes hold{" "}
        <span className="font-mono font-semibold tabular-nums">
          {summary.topThreeShare.toFixed(1)}%
        </span>{" "}
        between them. That describes these scores only — it is not proof the
        top answer is correct.
      </p>
    )}
    </>
  );
}
