"use client";

import { useEffect, useRef } from "react";
import type { DemoResult } from "@/lib/inference";

/**
 * Grad-CAM-style heatmap, generated client-side on a canvas.
 *
 * The thesis model used Grad-CAM: gradients of the predicted class are
 * pooled to weight the final convolutional feature maps, producing a
 * coarse heatmap of "where the model looked". Here the heat is a smooth
 * radial-gradient blob centred on the demo result's focus points and
 * blended over the image — a visual stand-in that demonstrates the
 * technique, not a real gradient computation.
 */
export function GradCamOverlay({
  imageSrc,
  result,
  opacity,
  showHeat,
  alt,
}: {
  imageSrc: string;
  result: DemoResult | null;
  opacity: number; // 0–1
  showHeat: boolean;
  alt: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const img = new Image();
    img.onload = () => {
      const size = 480;
      canvas.width = size;
      canvas.height = size;
      ctx.clearRect(0, 0, size, size);
      // Cover-fit the image into the square canvas.
      const scale = Math.max(size / img.width, size / img.height);
      const w = img.width * scale;
      const h = img.height * scale;
      ctx.drawImage(img, (size - w) / 2, (size - h) / 2, w, h);

      if (showHeat && result) {
        ctx.save();
        ctx.globalAlpha = opacity;
        ctx.globalCompositeOperation = "screen";
        for (const [point, radius, strength] of [
          [result.focus, 0.42, 0.95],
          [result.focus2, 0.3, 0.7],
        ] as const) {
          const gx = point.x * size;
          const gy = point.y * size;
          const r = radius * size;
          const grad = ctx.createRadialGradient(gx, gy, 0, gx, gy, r);
          grad.addColorStop(0, `rgba(239, 68, 68, ${strength})`);
          grad.addColorStop(0.35, `rgba(249, 115, 22, ${strength * 0.85})`);
          grad.addColorStop(0.65, `rgba(250, 204, 21, ${strength * 0.45})`);
          grad.addColorStop(1, "rgba(250, 204, 21, 0)");
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(gx, gy, r, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }
    };
    img.src = imageSrc;
  }, [imageSrc, result, opacity, showHeat]);

  return (
    <canvas
      ref={canvasRef}
      width={480}
      height={480}
      className="aspect-square w-full rounded-xl"
      role="img"
      aria-label={showHeat ? `${alt} with Grad-CAM-style heatmap overlay` : alt}
    />
  );
}
