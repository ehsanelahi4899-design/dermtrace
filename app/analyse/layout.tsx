import type { Metadata } from "next";
import type { ReactNode } from "react";

// The analyser page itself is a client component, so its search/social
// metadata lives here in the segment layout instead.
export const metadata: Metadata = {
  title: "Analyse an Image",
  description:
    "Upload a skin-lesion photo or pick a sample and see the DermTrace predicted class, full probability distribution and Grad-CAM heatmap. Research demo — not a medical diagnosis.",
};

export default function AnalyseLayout({ children }: { children: ReactNode }) {
  return children;
}
