import torch
import sys
import os

print(f"Python: {sys.version}")
print(f"PyTorch Version: {torch.__version__}")
print(f"PyTorch File: {torch.__file__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Current Device: {torch.cuda.current_device()}")
    print(f"Device Name: {torch.cuda.get_device_name(0)}")

# Check for multiple torch paths
import importlib.util
spec = importlib.util.find_spec("torch")
if spec:
    print(f"Torch Spec Origin: {spec.origin}")
    print(f"Torch Submodule Search Paths: {spec.submodule_search_locations}")

# Test simple load
try:
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        torch.save({'test': 1}, tmp.name)
        data = torch.load(tmp.name, map_location='cpu')
        print(f"Simple CPU load: Success! {data}")
        if torch.cuda.is_available():
            data_gpu = torch.load(tmp.name, map_location='cuda:0')
            print(f"Simple GPU load: Success! {data_gpu}")
    os.unlink(tmp.name)
except Exception as e:
    print(f"Simple load error: {e}")
    import traceback
    traceback.print_exc()
