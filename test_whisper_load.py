import os
from transformers import AutoFeatureExtractor

model_path = r"C:\Users\SSAFY\Desktop\make_avatar\MuseTalk\models\whisper"
print(f"Testing load from: {model_path}")
print(f"Exists: {os.path.exists(model_path)}")

try:
    extractor = AutoFeatureExtractor.from_pretrained(model_path, local_files_only=True)
    print("Successfully loaded!")
except Exception as e:
    print(f"Error: {e}")
