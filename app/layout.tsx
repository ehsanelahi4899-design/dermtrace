import type { Metadata } from "next";
import Link from "next/link";
import { Geist } from "next/font/google";
import "./globals.css";
import { Disclaimer } from "@/components/Disclaimer";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: {
    default: "DermTrace — Skin Lesion Classifier | MSc Project Demo",
    template: "%s | DermTrace",
  },
  description:
    "Skin lesion classification on the HAM10000 dataset with PyTorch CNNs and Grad-CAM explainability, by Ehsan Elahi (MSc Data Science, Ulster University London, Distinction). Research demo — not a medical diagnosis.",
  keywords: [
    "skin lesion classification",
    "HAM10000",
    "deep learning",
    "PyTorch",
    "CNN",
    "Grad-CAM",
    "dermoscopy",
    "MSc Data Science",
  ],
  authors: [{ name: "Ehsan Elahi" }],
  creator: "Ehsan Elahi",
  openGraph: {
    title: "DermTrace — Skin Lesion Classifier | MSc Project Demo",
    description:
      "Skin lesion classification on the HAM10000 dataset with PyTorch CNNs and Grad-CAM explainability. Research demo — not a medical diagnosis.",
    type: "website",
    siteName: "DermTrace",
    locale: "en_GB",
  },
  twitter: {
    card: "summary",
    title: "DermTrace — Skin Lesion Classifier | MSc Project Demo",
    description:
      "Skin lesion classification on the HAM10000 dataset with PyTorch CNNs and Grad-CAM explainability. Research demo — not a medical diagnosis.",
  },
};

// Structured data so search engines can identify what DermTrace is, who made
// it and — importantly — that it is a research demo, not a medical device.
const jsonLd = {
  "@context": "https://schema.org",
  "@type": "WebApplication",
  name: "DermTrace",
  description:
    "Interactive MSc research demo: skin lesion classification on the HAM10000 dataset with PyTorch CNNs and Grad-CAM explainability. Research demo only — not a medical diagnosis.",
  applicationCategory: "EducationalApplication",
  operatingSystem: "Any",
  inLanguage: "en-GB",
  isAccessibleForFree: true,
  author: {
    "@type": "Person",
    name: "Ehsan Elahi",
  },
};

const NAV = [
  { href: "/analyse", label: "Analyse" },
  { href: "/dataset", label: "Dataset" },
  { href: "/model", label: "Model & Training" },
  { href: "/grad-cam", label: "Grad-CAM" },
];

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col bg-slate-50 text-slate-900">
        {/* Keyboard and screen-reader users can jump straight to the page
            content instead of tabbing through the header navigation on
            every page; the link only appears when it receives focus. */}
        <a
          href="#main-content"
          className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-teal-700 focus:px-4 focus:py-2 focus:text-sm focus:font-semibold focus:text-white"
        >
          Skip to main content
        </a>
        <script
          type="application/ld+json"
          dangerouslySetInnerHTML={{
            __html: JSON.stringify(jsonLd).replace(/</g, "\\u003c"),
          }}
        />
        <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
          <div className="mx-auto flex w-full max-w-6xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3 sm:px-6">
            <Link href="/" className="flex items-center gap-2.5" aria-label="DermTrace home">
              <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-600 text-lg font-bold text-white" aria-hidden="true">
                ◉
              </span>
              <span className="text-lg font-bold tracking-tight">
                Derm<span className="text-teal-600">Trace</span>
              </span>
            </Link>
            <nav className="flex flex-wrap items-center gap-1 text-sm font-medium" aria-label="Main navigation">
              {NAV.map((item) => (
                <Link
                  key={item.href}
                  href={item.href}
                  className="rounded-lg px-3 py-2 text-slate-700 transition hover:bg-teal-50 hover:text-teal-800"
                >
                  {item.label}
                </Link>
              ))}
            </nav>
            <div className="flex-1" />
            <span className="hidden items-center gap-2 rounded-full bg-teal-50 px-3 py-1.5 text-xs font-semibold text-teal-800 md:flex">
              <span className="h-2 w-2 rounded-full bg-emerald-500" aria-hidden="true" />
              Ehsan Elahi · MSc Data Science, Ulster University
            </span>
          </div>
        </header>
        <main id="main-content" tabIndex={-1} className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 outline-none sm:px-6">{children}</main>
        <footer className="border-t border-slate-200 bg-white">
          <div className="mx-auto w-full max-w-6xl space-y-3 px-4 py-6 sm:px-6">
            <Disclaimer compact />
            <p className="text-xs leading-relaxed text-slate-500">
              DermTrace is by Ehsan Elahi (MSc Data Science, Ulster University London,
              Distinction, 2025) — skin lesion classification with deep learning on the
              HAM10000 dataset. The models are PyTorch CNNs served by a Flask backend; this
              web app is TypeScript/Next.js. It is not a medical
              device and must not be used for diagnosis. If you are worried about a skin lesion, see
              a clinician.
            </p>
          </div>
        </footer>
      </body>
    </html>
  );
}
