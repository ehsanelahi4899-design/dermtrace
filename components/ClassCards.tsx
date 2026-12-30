"use client";

import { useState } from "react";
import {
  LESION_CLASSES,
  classShare,
  classesForCharacter,
  summariseClasses,
  type ClassCharacterFilter,
} from "@/lib/classes";

const CHARACTER_STYLE: Record<string, string> = {
  Benign: "bg-emerald-100 text-emerald-800",
  Malignant: "bg-red-100 text-red-800",
  "Pre-malignant": "bg-amber-100 text-amber-800",
};

const FILTERS: ClassCharacterFilter[] = [
  "All",
  "Benign",
  "Malignant",
  "Pre-malignant",
];

/**
 * The seven class reference cards, filterable by clinical character
 * so a visitor can look at just the malignant classes (the ones the
 * model must not miss) without scanning all seven cards.
 */
export function ClassCards() {
  const [filter, setFilter] = useState<ClassCharacterFilter>("All");
  const shown = classesForCharacter(filter);
  const { images, share } = summariseClasses(shown);

  return (
    <>
      <div className="mt-4 flex flex-wrap items-center gap-2" role="group" aria-label="Filter classes by character">
        {FILTERS.map((f) => (
          <button
            key={f}
            type="button"
            aria-pressed={filter === f}
            onClick={() => setFilter(f)}
            className={
              filter === f
                ? "rounded-full bg-teal-700 px-3.5 py-1.5 text-sm font-semibold text-white"
                : "rounded-full border border-slate-300 bg-white px-3.5 py-1.5 text-sm font-medium text-slate-700 hover:border-teal-600 hover:text-teal-700"
            }
          >
            {f} ({classesForCharacter(f).length})
          </button>
        ))}
        <p className="text-sm text-slate-500" aria-live="polite">
          Showing {shown.length} of {LESION_CLASSES.length} classes ·{" "}
          {images.toLocaleString()} images ({share.toFixed(1)}% of the dataset)
        </p>
      </div>
      <div className="mt-4 grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        {shown.map((c) => (
          <article key={c.code} className="flex flex-col rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-start justify-between gap-2">
              <span className="flex h-10 w-10 items-center justify-center rounded-xl font-mono text-sm font-bold text-white" style={{ background: c.color }}>
                {c.code}
              </span>
              <span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${CHARACTER_STYLE[c.character]}`}>
                {c.character}
              </span>
            </div>
            <h3 className="mt-3 text-base font-bold text-slate-900">{c.name}</h3>
            <p className="mt-1 flex-1 text-sm leading-relaxed text-slate-600">{c.description}</p>
            <p className="mt-3 border-t border-slate-100 pt-3 text-sm">
              <span className="font-mono font-bold text-slate-900 tabular-nums">{c.count.toLocaleString()}</span>
              <span className="text-slate-500"> images · {classShare(c).toFixed(1)}% of the dataset</span>
            </p>
          </article>
        ))}
        <article className="flex flex-col justify-center rounded-2xl border-2 border-dashed border-teal-300 bg-teal-50 p-5">
          <h3 className="text-base font-bold text-teal-900">Why the imbalance matters</h3>
          <p className="mt-2 text-sm leading-relaxed text-teal-800">
            A model trained naively on this data can score 67% just by always answering
            &ldquo;nevus&rdquo;. Training used class weighting and augmentation so rare but
            dangerous classes — melanoma, with only 1,113 images — were not drowned out. That is
            also why accuracy alone is a poor metric here: per-class recall matters more.
          </p>
        </article>
      </div>
    </>
  );
}
