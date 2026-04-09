import os
import subprocess
import urllib.request
import zipfile

def download_models():
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(backend_dir, "cardiogan_weights")
    
    if os.path.exists(model_dir) and len(os.listdir(model_dir)) > 0:
        print("Real CardioGAN models already downloaded!")
        return

    os.makedirs(model_dir, exist_ok=True)
    zip_path = os.path.join(backend_dir, "cardiogan_weights.zip")
    url = "https://github.com/pritamqu/ppg2ecg-cardiogan/releases/download/model_weights/cardiogan_ppg2ecg_generator.zip"
    
    print(f"Downloading REAL CardioGAN weights from {url}...")
    urllib.request.urlretrieve(url, zip_path)
    
    print("Extracting weights...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(model_dir)
        
    os.remove(zip_path)
    print("Download and extraction complete. No mocks!")

if __name__ == "__main__":
    download_models()
