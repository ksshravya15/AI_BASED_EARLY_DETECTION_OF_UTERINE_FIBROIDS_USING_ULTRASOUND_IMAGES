# FibroLens AI

A local research prototype for uterine ultrasound suitability screening and fibroid classification.

## Simple local stack

- **Frontend:** React + TypeScript + Vite (`http://localhost:3000`)
- **Backend:** Python + FastAPI (`http://127.0.0.1:8000`)
- **AI:** Your two TensorFlow/Keras `.keras` models, loaded by FastAPI at startup
- **Storage:** SQLite (analysis history is stored locally in `backend/fibrolens_backend.db`)

There is no Node/Express API server to start. Vite forwards `/api` requests directly to FastAPI.

## Files already included

Your uploaded files have been copied into the correct folders:

```text
backend/
  deployment_models/
    Ultrasound_Suitability_Checker.keras
    Hybrid_UNet_Swin_Final.keras
  evaluation_results/
    hybrid_confusion_matrix.png
    hybrid_roc_curve.png
    suitability_confusion_matrix_05.png
    suitability_roc_curve.png
```

The suitability model screens the upload first. Only images that pass that gate are sent to the Hybrid U-Net + Swin classifier. Grad-CAM is attempted for the hybrid model when a suitable convolutional layer can be accessed.

## Windows quick start (recommended)

1. Install **Python 3.11 (64-bit)** and **Node.js 22 LTS**. TensorFlow 2.18 is pinned in `backend/requirements.txt`; use Python 3.11 rather than Python 3.13.
2. Extract this project folder somewhere writable.
3. Double-click `setup_windows.bat` and let the installs finish. The TensorFlow install is large and may take several minutes.
4. Double-click `start_windows.bat`.
5. Keep both terminal windows open. The app opens at `http://localhost:3000`.

If the browser does not open automatically, visit `http://localhost:3000` yourself.

On macOS/Linux, you can run `./setup_mac_linux.sh` from the extracted project folder to create the virtual environment and install both sets of dependencies.

## Manual start (Windows, macOS, or Linux)

### 1. Backend — terminal 1

From the project root:

**Windows PowerShell:**

```powershell
py -3.11 -m venv backend/.venv
backend/.venv/Scripts/Activate.ps1
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

**macOS / Linux:**

```bash
python3.11 -m venv backend/.venv
source backend/.venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

On startup, the backend attempts to load both trained models. Check `http://127.0.0.1:8000/api/health` to confirm `models_loaded: true`. The API documentation is at `http://127.0.0.1:8000/docs`.

### 2. Frontend — terminal 2

Open a second terminal in the project root:

```bash
npm install
npm run dev
```

Open `http://localhost:3000`.

## Useful checks

- Backend health and model status: `http://127.0.0.1:8000/api/health`
- Backend interactive API docs: `http://127.0.0.1:8000/docs`
- Evaluation payload: `http://127.0.0.1:8000/api/model/performance`
- Frontend: `http://localhost:3000`

## Model loading and troubleshooting

- Both trained `.keras` files are included in `backend/deployment_models/`. The `.gitignore` is configured to keep these model files in Git as well.
- The saved archives declare RGB input shapes of **128×128×3** for the suitability model and **256×256×3** for the hybrid classifier. The hybrid archive contains a custom `WindowAttention` layer. The backend registers it and the related Swin/U-Net custom layers in `backend/custom_layers.py`.
- If `/api/health` reports a model loading error, read the backend terminal output. The exact exception is also returned in the health payload. Do not interpret the evaluation dashboard as proof that live inference is working; the health endpoint is the source of truth for loaded model status.
- If TensorFlow installation fails, verify that Python is 3.11 64-bit and that the virtual environment is active. Do not install TensorFlow into Python 3.13 for this pinned setup.
- If port 8000 or 3000 is already in use, close the other application using that port before restarting.

## Verify that the trained models really load

After running `setup_windows.bat`, open a terminal in the extracted project folder and run:

```powershell
backend/.venv/Scripts/python.exe backend/verify_models.py
```

The check deserializes both original `.keras` files using the registered custom layer, then runs a zero-image forward pass through each model. It prints the actual input/output shapes and exits with an error code if loading or inference fails. The API health endpoint is also available at `http://127.0.0.1:8000/api/health`.

### Hybrid model custom-layer compatibility

The supplied `Hybrid_UNet_Swin_Final.keras` archive serializes its `WindowAttention` layer with `dim`, `num_heads`, and `window_size`, and its saved weights contain nested `attention`, `norm`, and `mlp` layers. `backend/custom_layers.py` now recreates that structure using Keras `MultiHeadAttention`, `LayerNormalization`, and the two-Dense MLP, with matching sublayer names so Keras can restore the trained weights. This replaces the earlier incompatible QKV/relative-position-bias implementation.

## Evaluation results included

The dashboard loads your four supplied PNG plots from the backend. The hybrid confusion matrix is `[[68, 18], [4, 34]]` (124 samples), with the supplied ROC AUC of **0.9263** and reported accuracy of **82.26%**. The suitability checker confusion matrix and ROC plot are also included; its displayed held-out test accuracy is 100% as recorded in the existing evaluation metadata. The supplied suitability plots are the source visual evidence.

These are reported evaluation results, not a guarantee of generalization to new scanners, image sources, or patient populations.

## Important research disclaimer

FibroLens AI is an academic research prototype, not a clinically validated diagnostic system. Outputs and Grad-CAM visualizations are for research and educational purposes only and must not replace interpretation by a qualified healthcare professional.


### If you previously pushed this project to GitHub

The trained model files were previously excluded by `.gitignore`. This package removes that exclusion. After extracting this package into a new folder, run `git add -f backend/deployment_models/*.keras` if Git still does not stage them, then commit and push.
