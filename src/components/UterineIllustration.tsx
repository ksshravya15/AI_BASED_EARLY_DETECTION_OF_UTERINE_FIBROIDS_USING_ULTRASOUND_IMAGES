import { motion } from 'motion/react';
import { useState } from 'react';

const FOCUS_LAYERS = [
  {
    id: 'anatomy',
    label: 'Uterine Contour',
    caption: 'Fine anatomical boundary reference evaluated during Stage 1 suitability verification.',
  },
  {
    id: 'hybrid',
    label: 'U-Net + Swin Focus',
    caption:
      'Combines U-Net local convolutional skip features with Swin window-attention global context.',
  },
  {
    id: 'gradcam',
    label: 'Grad-CAM Saliency',
    caption:
      'Visualizes TensorFlow GradientTape saliency gradients computed on the U-Net convolutional branch.',
  },
] as const;

export function UterineIllustration() {
  const [activeLayer, setActiveLayer] = useState<(typeof FOCUS_LAYERS)[number]['id']>('anatomy');
  const current = FOCUS_LAYERS.find((l) => l.id === activeLayer) || FOCUS_LAYERS[0];

  return (
    <div className="care-card p-5 sm:p-6 bg-white">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-4 border-b border-ivory-200">
        <div>
          <p className="text-xs font-semibold text-charcoal-900">
            Uterine Diagnostic Screening Reference
          </p>
          <p className="text-[11px] text-charcoal-500">
            Interactive anatomical &amp; model attention layers
          </p>
        </div>
        <span className="text-xs font-medium text-burgundy-700">
          Hybrid U-Net + Swin
        </span>
      </div>

      {/* Fine-Line Uterine Medical Illustration */}
      <div className="my-4 rounded-2xl bg-ivory-50 border border-ivory-200/80 p-4 sm:p-6 relative overflow-hidden">
        <svg
          viewBox="0 0 420 270"
          className="w-full h-auto max-h-[245px] mx-auto"
          role="img"
          aria-label="Medical line-art illustration of uterine anatomy for FibroLens AI fibroid screening"
        >
          {/* Subtle acoustic ultrasound arcs */}
          <g fill="none" stroke="#E5D5D8" strokeWidth="1" strokeDasharray="3 4">
            <path d="M 95 45 Q 210 15 325 45" />
            <path d="M 70 80 Q 210 40 350 80" />
            <path d="M 55 120 Q 210 75 365 120" />
          </g>

          {/* Outer uterine & fallopian tube fine-line silhouette */}
          <path
            d="M 145 78 C 110 66, 75 74, 58 98 C 48 112, 56 128, 70 124
               C 84 120, 96 104, 128 106
               C 140 132, 154 166, 174 196
               C 182 208, 186 226, 186 244
               L 234 244
               C 234 226, 238 208, 246 196
               C 266 166, 280 132, 292 106
               C 324 104, 336 120, 350 124
               C 364 128, 372 112, 362 98
               C 345 74, 310 66, 275 78
               C 254 64, 232 58, 210 58
               C 188 58, 166 64, 145 78 Z"
            fill="#FDF5F7"
            stroke="#B86A79"
            strokeWidth="1.75"
            strokeLinejoin="round"
          />

          {/* Subtle ovarian contours */}
          <ellipse
            cx="72"
            cy="144"
            rx="18"
            ry="12"
            fill="#F5F3FA"
            stroke="#9E8FB8"
            strokeWidth="1.2"
          />
          <ellipse
            cx="348"
            cy="144"
            rx="18"
            ry="12"
            fill="#F5F3FA"
            stroke="#9E8FB8"
            strokeWidth="1.2"
          />

          {/* Inner endometrial cavity contour */}
          <path
            d="M 176 96 C 194 90, 226 90, 244 96 C 234 126, 224 156, 218 192 L 202 192 C 196 156, 186 126, 176 96 Z"
            fill="#FCE8EE"
            stroke="#6D1D38"
            strokeOpacity="0.45"
            strokeWidth="1.25"
          />

          {/* Layer 2: U-Net + Swin Spatial & Window Attention Focus */}
          {activeLayer === 'hybrid' && (
            <motion.g
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.25 }}
            >
              <rect
                x="170"
                y="92"
                width="102"
                height="66"
                rx="8"
                fill="none"
                stroke="#7D6D9E"
                strokeWidth="1.25"
                strokeDasharray="3 3"
              />
              <circle
                cx="248"
                cy="126"
                r="22"
                fill="#E3ECE6"
                fillOpacity="0.65"
                stroke="#4E6D5B"
                strokeWidth="1.6"
                strokeDasharray="4 3"
              />
              <circle cx="248" cy="126" r="4" fill="#4E6D5B" />
            </motion.g>
          )}

          {/* Layer 3: Grad-CAM Saliency */}
          {activeLayer === 'gradcam' && (
            <motion.g
              initial={{ opacity: 0, scale: 0.94 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.25 }}
            >
              <circle cx="248" cy="126" r="28" fill="#F8D4DF" fillOpacity="0.68" />
              <circle cx="248" cy="126" r="16" fill="#CE8693" fillOpacity="0.58" />
              <circle cx="248" cy="126" r="7" fill="#6D1D38" fillOpacity="0.78" />
            </motion.g>
          )}

          {/* Anatomical diagram caption */}
          <text
            x="210"
            y="262"
            textAnchor="middle"
            fontSize="10"
            fill="#6D6973"
            fontFamily="JetBrains Mono, monospace"
          >
            UTERINE SCREENING REFERENCE · FIBROID VS. NON-FIBROID
          </text>
        </svg>
      </div>

      {/* Interactive Layer Switcher Tabs */}
      <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Anatomical layer view">
        {FOCUS_LAYERS.map((layer) => (
          <button
            key={layer.id}
            type="button"
            role="tab"
            aria-selected={activeLayer === layer.id}
            onClick={() => setActiveLayer(layer.id)}
            className={`px-3 py-1.5 rounded-xl text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              activeLayer === layer.id
                ? 'bg-blush-100 text-burgundy-800 border border-blush-200'
                : 'bg-ivory-50 text-charcoal-600 border border-ivory-200 hover:bg-ivory-100'
            }`}
          >
            {layer.label}
          </button>
        ))}
      </div>
      <p className="mt-2.5 text-xs text-charcoal-500 leading-relaxed">{current.caption}</p>
    </div>
  );
}
