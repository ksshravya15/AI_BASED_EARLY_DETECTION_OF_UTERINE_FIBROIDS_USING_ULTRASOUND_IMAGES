export function ArchitectureDiagram() {
  return (
    <div className="care-card p-5 sm:p-6">
      <div className="mb-4">
        <h3 className="font-serif text-lg font-semibold text-charcoal-900">
          End-to-End Architecture &amp; AI Pipeline
        </h3>
        <p className="text-xs text-charcoal-500">
          React Frontend → Node.js Express API &amp; SQLite → Python TensorFlow/Keras AI Service
        </p>
      </div>

      <div className="overflow-x-auto">
        <svg
          viewBox="0 0 960 315"
          className="w-full min-w-[740px] h-auto"
          role="img"
          aria-label="Architecture diagram showing React frontend, Express API and SQLite gateway, Suitability Checker gate, Hybrid U-Net and Swin classifier, and GradientTape Grad-CAM output"
        >
          <defs>
            <marker
              id="arrow-charcoal"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 8 5 L 0 9 z" fill="#222026" />
            </marker>
            <marker
              id="arrow-sage"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 8 5 L 0 9 z" fill="#4E6D5B" />
            </marker>
            <marker
              id="arrow-burgundy"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 8 5 L 0 9 z" fill="#6D1D38" />
            </marker>
          </defs>

          {/* Express Upload Gateway */}
          <rect x="14" y="96" width="142" height="86" rx="14" fill="#FAF7F5" stroke="#DDD0C8" strokeWidth="1.5" />
          <text x="85" y="127" textAnchor="middle" fill="#222026" fontSize="11.5" fontWeight="700">
            Express Upload API
          </text>
          <text x="85" y="146" textAnchor="middle" fill="#534F59" fontSize="10">
            JPG / JPEG / PNG
          </text>
          <text x="85" y="164" textAnchor="middle" fill="#6D6973" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
            + SQLite Persistence
          </text>

          <line x1="156" y1="139" x2="188" y2="139" stroke="#222026" strokeWidth="1.75" markerEnd="url(#arrow-charcoal)" />

          {/* Suitability */}
          <rect x="192" y="86" width="180" height="106" rx="14" fill="#F5F3FA" stroke="#D6CCE9" strokeWidth="1.5" />
          <text x="282" y="114" textAnchor="middle" fill="#222026" fontSize="11.5" fontWeight="700">
            Stage 1: Suitability Gate
          </text>
          <text x="282" y="135" textAnchor="middle" fill="#655586" fontSize="10" fontFamily="JetBrains Mono, monospace">
            Ultrasound_Suitability
          </text>
          <text x="282" y="150" textAnchor="middle" fill="#655586" fontSize="10" fontFamily="JetBrains Mono, monospace">
            _Checker.keras
          </text>
          <text x="282" y="172" textAnchor="middle" fill="#534F59" fontSize="10">
            Screening Verification
          </text>

          {/* Rejection */}
          <line x1="282" y1="192" x2="282" y2="232" stroke="#6D1D38" strokeWidth="1.75" markerEnd="url(#arrow-burgundy)" />
          <rect x="180" y="236" width="204" height="58" rx="14" fill="#FDF5F7" stroke="#F8D4DF" strokeWidth="1.5" />
          <text x="282" y="260" textAnchor="middle" fill="#58152C" fontSize="11" fontWeight="700">
            Unsuitable Image Halted
          </text>
          <text x="282" y="278" textAnchor="middle" fill="#6D1D38" fontSize="9.5">
            Hybrid classifier &amp; Grad-CAM skipped
          </text>

          {/* Suitable -> Hybrid */}
          <line x1="372" y1="139" x2="412" y2="139" stroke="#4E6D5B" strokeWidth="1.75" markerEnd="url(#arrow-sage)" />
          <text x="392" y="129" textAnchor="middle" fill="#3D5748" fontSize="9.5" fontWeight="600">
            Suitable
          </text>

          {/* Hybrid Box */}
          <rect x="416" y="24" width="256" height="218" rx="16" fill="#FCE8EE" stroke="#F1B6C8" strokeWidth="1.5" />
          <text x="544" y="48" textAnchor="middle" fill="#222026" fontSize="12" fontWeight="700">
            Stage 2: Hybrid Classifier
          </text>
          <text x="544" y="65" textAnchor="middle" fill="#58152C" fontSize="10" fontFamily="JetBrains Mono, monospace">
            Hybrid_UNet_Swin_Final.keras
          </text>

          <rect x="432" y="82" width="106" height="76" rx="10" fill="#FFFFFF" stroke="#F1B6C8" strokeWidth="1.2" />
          <text x="485" y="106" textAnchor="middle" fill="#222026" fontSize="11" fontWeight="600">
            U-Net Branch
          </text>
          <text x="485" y="123" textAnchor="middle" fill="#534F59" fontSize="9.5">
            Conv Feature Maps
          </text>
          <text x="485" y="138" textAnchor="middle" fill="#6D1D38" fontSize="9" fontFamily="JetBrains Mono, monospace">
            Grad-CAM Target
          </text>

          <rect x="550" y="82" width="106" height="76" rx="10" fill="#FFFFFF" stroke="#C5D9CC" strokeWidth="1.2" />
          <text x="603" y="106" textAnchor="middle" fill="#222026" fontSize="11" fontWeight="600">
            Swin Attention
          </text>
          <text x="603" y="123" textAnchor="middle" fill="#534F59" fontSize="9.5">
            Window Attention
          </text>
          <text x="603" y="138" textAnchor="middle" fill="#3D5748" fontSize="9">
            Global Context
          </text>

          <rect x="452" y="176" width="184" height="48" rx="10" fill="#6D1D38" />
          <text x="544" y="198" textAnchor="middle" fill="#FFFFFF" fontSize="11" fontWeight="700">
            Feature Fusion + Sigmoid
          </text>
          <text x="544" y="213" textAnchor="middle" fill="#FCE8EE" fontSize="9.5">
            Fibroid / Non-Fibroid Score
          </text>

          <line x1="672" y1="139" x2="704" y2="139" stroke="#222026" strokeWidth="1.75" markerEnd="url(#arrow-charcoal)" />

          {/* Results + Grad-CAM */}
          <rect x="708" y="48" width="236" height="182" rx="14" fill="#FAF7F5" stroke="#EAE0DA" strokeWidth="1.5" />
          <text x="826" y="76" textAnchor="middle" fill="#222026" fontSize="12" fontWeight="700">
            Stage 3: Output &amp; XAI
          </text>
          <rect x="726" y="92" width="94" height="34" rx="8" fill="#FCE8EE" stroke="#F8D4DF" />
          <text x="773" y="113" textAnchor="middle" fill="#58152C" fontSize="11" fontWeight="600">
            Fibroid
          </text>
          <rect x="832" y="92" width="94" height="34" rx="8" fill="#F2F6F3" stroke="#C5D9CC" />
          <text x="879" y="113" textAnchor="middle" fill="#3D5748" fontSize="11" fontWeight="600">
            Non-Fibroid
          </text>
          <rect x="726" y="140" width="200" height="70" rx="10" fill="#FFFFFF" stroke="#EAE0DA" />
          <text x="826" y="162" textAnchor="middle" fill="#222026" fontSize="11" fontWeight="600">
            GradientTape Grad-CAM
          </text>
          <text x="826" y="179" textAnchor="middle" fill="#534F59" fontSize="9.5">
            Original · Heatmap · Overlay
          </text>
          <text x="826" y="195" textAnchor="middle" fill="#6D6973" fontSize="9">
            Interactive Comparison Slider
          </text>
        </svg>
      </div>
    </div>
  );
}
