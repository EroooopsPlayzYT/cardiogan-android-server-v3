from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import sys
import os

# Ensure the CardioPPG code is in the python path
CARDIO_PPG_DIR = os.path.join(os.path.dirname(__file__), "CardioPPG", "Signal_generate", "TimeVQVAE")
if CARDIO_PPG_DIR not in sys.path:
    sys.path.append(CARDIO_PPG_DIR)

app = FastAPI(title="CardioPPG Real AI Converter")

class PPGData(BaseModel):
    ppg_signal: list[float]

@app.on_event("startup")
def load_model():
    print("Initializing environment...")
    # Verify model weights exist
    weights_dir = os.path.join(CARDIO_PPG_DIR, "saved_models")
    if not os.path.exists(weights_dir) or len(os.listdir(weights_dir)) < 3:
        print("CRITICAL: Model weights not found in", weights_dir)
        print("Auto-downloading from OneDrive/Baidu is blocked by CAPTCHAs.")
        print("Please manually download:")
        print("1. stage1-custom-2025-3-11-14-55-8.ckpt")
        print("2. stage2-custom-2025-3-16-23-26-27.ckpt")
        print("3. aligned_ppg.pth")
        print("Place them in:", weights_dir)
        sys.exit(1)

@app.post("/predict")
def predict_ecg(data: PPGData):
    try:
        from simple_gen import evaluate
        from utils import load_yaml_param_settings
    except ImportError as e:
        raise HTTPException(status_code=500, detail=f"CardioPPG library not found or import failed: {e}")

    # Convert incoming list to a numpy array expected by the model
    # CardioPPG expects shape (batch, channels, length) which simple_gen handles.
    # simple_gen expects ppg.shape to be (batch, length).
    # We will simulate a batch of 1
    ppg_array = np.array([data.ppg_signal], dtype=np.float32)
    
    # Load configuration
    config_path = os.path.join(CARDIO_PPG_DIR, "configs", "config_ppgecg_stage1_2.yaml")
    if not os.path.exists(config_path):
        raise HTTPException(status_code=500, detail=f"Config file not found at {config_path}")
        
    config = load_yaml_param_settings(config_path)
    
    try:
        # Run the real evaluation model on GPU 0 (or CPU if configured in yaml)
        # Note: this will take significant memory
        print("Running CardioPPG Inference...")
        ecg_gen = evaluate(
            config=config, 
            dataset_name="custom", 
            gpu_device_idx=0, 
            use_neural_mapper=False, 
            feature_extractor_type="rocket", 
            use_custom_dataset=True, 
            sampling_batch_size=1,
            ppg=ppg_array
        )
        
        # ecg_gen should be a numpy array of shape (1, length)
        ecg_list = ecg_gen[0].tolist()
        return {"ecg_signal": ecg_list}
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("Starting REAL CardioPPG Backend Server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
