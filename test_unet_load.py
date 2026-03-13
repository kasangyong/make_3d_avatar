import torch
import os
import sys

# MuseTalk imports
sys.path.append(os.path.join(os.getcwd(), "MuseTalk"))
from musetalk.models.unet import UNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
unet_path = r"C:\Users\SSAFY\Desktop\make_avatar\MuseTalk\models\musetalkV15\unet.pth"
config_path = r"C:\Users\SSAFY\Desktop\make_avatar\MuseTalk\models\musetalkV15\musetalk.json"

print(f"Device: {device}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Unet path exists: {os.path.exists(unet_path)}")

try:
    print("Initializing UNet...")
    unet = UNet(unet_config=config_path, model_path=unet_path, device=device)
    print("Successfully loaded UNet!")
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Error: {e}")
