# Deployment Models Directory

Place your two trained TensorFlow/Keras model files from Google Drive (`FIBROID_PROJECT./DEPLOYMENT_MODELS/`) into this directory:

1. `Ultrasound_Suitability_Checker.keras`
2. `Hybrid_UNet_Swin_Final.keras`

Expected directory layout:

```
backend/
└── deployment_models/
    ├── README.md
    ├── Ultrasound_Suitability_Checker.keras
    └── Hybrid_UNet_Swin_Final.keras
```

## Verify Model Shapes, Custom Objects & Preprocessing Before Serving

Run the model inspection script from `backend/` after copying both `.keras` files:

```bash
python inspect_models.py
```

This inspects the saved `.keras` archives (`config.json`, input shapes, output shapes, embedded `Rescaling`/`Normalization` layers, and any custom layer names) so you can confirm that `SUITABILITY_PREPROCESS_MODE`, `HYBRID_PREPROCESS_MODE`, and `custom_layers.py` match your Google Colab training notebook.
