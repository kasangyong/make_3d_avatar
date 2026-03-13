import torch
import os

path = r"C:\Users\SSAFY\Desktop\make_avatar\MuseTalk\models\musetalkV15\unet.pth"
print(f"Path: {path}")
print(f"Size: {os.path.getsize(path)} bytes")

try:
    # Try loading just the header/metadata to check for corruption
    print("Attempting to load unet.pth (weights_only=True)...")
    data = torch.load(path, map_location='cpu', weights_only=True)
    print("Successfully loaded metadata!")
    print(f"Keys: {list(data.keys())[:5]}")
except Exception as e:
    print(f"Load error: {e}")
    import traceback
    traceback.print_exc()
