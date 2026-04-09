import os
import sys
import subprocess

def download_models():
    # Setup directories
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    cardio_dir = os.path.join(backend_dir, "CardioPPG")
    weights_dir = os.path.join(cardio_dir, "Signal_generate", "TimeVQVAE", "saved_models")
    data_dir = os.path.join(cardio_dir, "Signal_generate", "TimeVQVAE", "data")
    
    if not os.path.exists(cardio_dir):
        print("Cloning CardioPPG repository...")
        subprocess.run(["git", "clone", "https://github.com/Yukui-1999/CardioPPG.git", cardio_dir], check=True)
    
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    
    print("Checking for model weights...")
    required_files = [
        "stage1-custom-2025-3-11-14-55-8.ckpt",
        "stage2-custom-2025-3-16-23-26-27.ckpt",
        "aligned_ppg.pth"
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(os.path.join(weights_dir, f))]
    
    if not missing_files:
        print("All model weights are present!")
        return

    print(f"Missing files: {missing_files}")
    print("\nAttempting to download from OneDrive...")
    
    try:
        import onedrivedownloader
    except ImportError:
        print("Installing onedrivedownloader...")
        subprocess.run([sys.executable, "-m", "pip", "install", "onedrivedownloader"], check=True)
        import onedrivedownloader
        
    folder_url = "https://1drv.ms/f/c/8cfe2ce6d8663506/EnI7mm7jMEdGnwNpy8yBL_QB0lvOhwdRvBoRwv5MsQUD0w?e=ccbave"
    
    try:
        # Note: onedrivedownloader usually works best with direct file links. 
        # Attempting folder download.
        print(f"Downloading from {folder_url} into {weights_dir}")
        onedrivedownloader.download(folder_url, filename=weights_dir, unzip=True)
        print("Download attempt finished.")
    except Exception as e:
        print(f"\n[ERROR] Auto-download failed: {e}")
        print("OneDrive actively blocks automated folder downloads to prevent bot abuse.")
        print("Because NO MOCKS are allowed, you must place the real PyTorch weights in:")
        print(f" -> {weights_dir}")
        print(f"Link: {folder_url}")

if __name__ == "__main__":
    download_models()
