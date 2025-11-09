# AI-Based Crop Recommendation

Small Streamlit app to recommend crops based on soil and weather inputs.

Prerequisites
- Python 3.8+ (recommended)
- git (optional)

Setup (PowerShell)

1. Activate the virtual environment (if you have one):

```powershell
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the app

```powershell
streamlit run app.py
```

If the model file `models/crop_model.pkl` is missing, train first:

```powershell
python train_model.py
```

Troubleshooting
- Use `pip install --upgrade pip` if installations fail.
- If SciPy / scikit-learn build fails on Windows, ensure you have a compatible wheel (use Python 3.8-3.11) or install from pre-built binaries.

Contact
- Developed by Darshan