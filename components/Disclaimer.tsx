export const DISCLAIMER =
  "Demo / research only — not a medical diagnosis.";

export function Disclaimer({ compact = false }: { compact?: boolean }) {
  return (
    <div
      role="note"
      className={
        compact
          ? "rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-medium text-amber-900"
          : "rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm font-medium text-amber-900"
      }
    >
      <span aria-hidden="true">⚠ </span>
      {DISCLAIMER} The models were trained on clinic close-up photos and the
      best one is right about 86% of the time. If you are worried about a skin
      lesion, see a clinician.
    </div>
  );
}
