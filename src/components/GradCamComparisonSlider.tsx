import { SlidersHorizontal } from 'lucide-react';
import { type PointerEvent, useRef, useState } from 'react';
import { clampComparisonPercent, GRADCAM_BOUNDARY_NOTE } from '../utils/validation';

interface GradCamComparisonSliderProps {
  originalSrc: string;
  overlaySrc: string;
  filename: string;
  layerName?: string | null;
}

export function GradCamComparisonSlider({
  originalSrc,
  overlaySrc,
  filename,
  layerName,
}: GradCamComparisonSliderProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [splitPercent, setSplitPercent] = useState(50);
  const [dragging, setDragging] = useState(false);

  const updateFromClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const rawPercent = ((clientX - rect.left) / rect.width) * 100;
    setSplitPercent(clampComparisonPercent(rawPercent));
  };

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    setDragging(true);
    e.currentTarget.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    updateFromClientX(e.clientX);
  };

  const handlePointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    setDragging(false);
    e.currentTarget.releasePointerCapture(e.pointerId);
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-charcoal-600">
        <span className="inline-flex items-center gap-1.5 font-medium text-charcoal-900">
          <SlidersHorizontal className="h-3.5 w-3.5 text-burgundy-700" aria-hidden="true" />
          <span>Interactive Comparison: Original Scan vs. Grad-CAM Overlay</span>
        </span>
        <span className="font-mono tabular-nums text-charcoal-500">
          {splitPercent}% Original · {100 - splitPercent}% Overlay
        </span>
      </div>

      <div
        ref={containerRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        className="relative mx-auto h-80 w-full max-w-2xl cursor-ew-resize select-none overflow-hidden rounded-2xl border border-ivory-200 bg-charcoal-900"
      >
        <img
          src={overlaySrc}
          alt={`Grad-CAM overlay for ${filename}`}
          draggable={false}
          className="h-full w-full object-contain"
        />

        <div
          className="pointer-events-none absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
        >
          <img
            src={originalSrc}
            alt={`Original ultrasound ${filename}`}
            draggable={false}
            className="h-full w-full object-contain"
          />
        </div>

        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-y-0 w-0.5 bg-white/90 shadow"
          style={{ left: `${splitPercent}%` }}
        >
          <div className="absolute top-1/2 left-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-ivory-300 bg-white text-burgundy-700 shadow">
            <SlidersHorizontal className="h-3.5 w-3.5" />
          </div>
        </div>

        <span className="pointer-events-none absolute bottom-3 left-3 rounded-lg bg-charcoal-900/80 px-2.5 py-1 text-[11px] font-medium text-white backdrop-blur-xs">
          Original
        </span>
        <span className="pointer-events-none absolute bottom-3 right-3 rounded-lg bg-charcoal-900/80 px-2.5 py-1 text-[11px] font-medium text-white backdrop-blur-xs">
          Grad-CAM Overlay
        </span>
      </div>

      <div className="mx-auto flex max-w-2xl items-center gap-3">
        <label
          htmlFor="gradcam-comparison-range"
          className="text-xs font-medium text-charcoal-600 whitespace-nowrap"
        >
          Slide View
        </label>
        <input
          id="gradcam-comparison-range"
          type="range"
          min={0}
          max={100}
          value={splitPercent}
          onChange={(e) => setSplitPercent(clampComparisonPercent(Number(e.target.value)))}
          className="h-1.5 flex-1 accent-burgundy-700"
        />
        {layerName && (
          <span className="hidden sm:inline font-mono text-[11px] text-charcoal-500">
            {layerName}
          </span>
        )}
      </div>

      <p className="mx-auto max-w-2xl text-xs leading-relaxed text-charcoal-500">
        {GRADCAM_BOUNDARY_NOTE}
      </p>
    </div>
  );
}
