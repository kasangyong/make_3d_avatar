import sounddevice as sd
try:
    print(sd.query_devices())
    print(f"Default Input Device: {sd.default.device[0]}")
except Exception as e:
    print(f"Error querying devices: {e}")
