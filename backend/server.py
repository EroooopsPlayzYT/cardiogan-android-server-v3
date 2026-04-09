from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
import os

app = FastAPI(title="CardioGAN Real AI Converter")

class PPGData(BaseModel):
    ppg_signal: list[float]

# Global variable to hold the model
generator = None

@app.on_event("startup")
def load_model():
    global generator
    print("Loading REAL CardioGAN model...")
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(backend_dir, "cardiogan_weights")
    
    # Check if the downloaded folder exists and has the correct contents
    # The zip contains a folder called "cardiogan_ppg2ecg_generator" usually
    extracted_folder = os.path.join(model_dir, "cardiogan_ppg2ecg_generator")
    if not os.path.exists(extracted_folder):
        # Fallback if it extracted directly to model_dir
        extracted_folder = model_dir
        
    if not os.path.exists(os.path.join(extracted_folder, "saved_model.pb")):
        print("CRITICAL: Model weights not found. Did download_models.py run?")
        import sys
        sys.exit(1)
        
    try:
        generator = tf.keras.models.load_model(extracted_folder)
        print("CardioGAN loaded successfully!")
    except Exception as e:
        print(f"Failed to load model: {e}")
        import sys
        sys.exit(1)

@app.post("/predict")
def predict_ecg(data: PPGData):
    global generator
    if generator is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")
        
    # CardioGAN expects inputs to be scaled typically between -1 and 1
    # and expects a specific shape (batch_size, length, 1)
    # The original paper uses 4-second windows at 125Hz (length 500)
    # If the user sends a different length, we should pad or truncate it for testing
    
    signal = np.array(data.ppg_signal, dtype=np.float32)
    
    # Normalizing signal
    if np.max(signal) != np.min(signal):
        signal = 2 * ((signal - np.min(signal)) / (np.max(signal) - np.min(signal))) - 1
        
    # Pad or truncate to length 500 (CardioGAN standard input length)
    TARGET_LEN = 500
    if len(signal) > TARGET_LEN:
        signal = signal[:TARGET_LEN]
    elif len(signal) < TARGET_LEN:
        signal = np.pad(signal, (0, TARGET_LEN - len(signal)), 'constant')
        
    # Reshape for model (1, 500, 1)
    model_input = np.reshape(signal, (1, TARGET_LEN, 1))
    
    try:
        # Run inference
        prediction = generator(model_input, training=False)
        ecg_output = prediction.numpy().flatten()
        return {"ecg_signal": ecg_output.tolist()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("Starting REAL CardioGAN Backend Server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
