import os
import sys
import time
import json
import torch
import numpy as np
import cv2
import pyvirtualcam
import requests
import asyncio
from edge_tts import Communicate
from faster_whisper import WhisperModel
from queue import Queue
from threading import Thread

# MuseTalk imports
sys.path.append(os.path.join(os.getcwd(), "MuseTalk"))
from musetalk.utils.utils import load_all_model
from musetalk.utils.audio_processor import AudioProcessor

# --- Configuration ---
WHISPER_MODEL = "tiny"
LLM_MODEL = "llama3.1:8b"
OLLAMA_URL = "http://localhost:11434/api/generate"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FFMPEG_PATH = "ffmpeg"
AVATAR_IMAGE = "data/avatars/avatar.jpg.png" # Updated to match your file
MIC_INDEX = 1 

# --- Pipeline Components ---

import gradio as gr
from PIL import Image

# --- Pipeline Components ---

class AvatarPipeline:
    def __init__(self):
        print("Initializing Pipeline...")
        # 1. Faster-Whisper
        self.whisper = WhisperModel(WHISPER_MODEL, device=DEVICE, compute_type="float16")
        
        # 2. MuseTalk (Needs to run from MuseTalk/ dir to find models/ folder)
        old_cwd = os.getcwd()
        os.chdir(os.path.join(old_cwd, "MuseTalk"))
        try:
            from musetalk.models.unet import UNet
            from musetalk.utils.utils import VAE, PositionalEncoding
            
            self.vae = VAE(model_path=os.path.join(old_cwd, "MuseTalk/models/sd-vae"))
            self.unet = UNet(
                unet_config=os.path.join(old_cwd, "MuseTalk/models/musetalkV15/musetalk.json"),
                model_path=os.path.join(old_cwd, "MuseTalk/models/musetalkV15/unet.pth"),
                use_float16=True, # Critical for VRAM
                device=DEVICE
            )
            self.pe = PositionalEncoding(d_model=384)
        finally:
            os.chdir(old_cwd)
        
        self.audio_processor = AudioProcessor(feature_extractor_path=os.path.join(old_cwd, "MuseTalk/models/whisper"))
        
        # 3. State
        self.chat_history = []
        self.is_recording = False

    async def get_llm_response(self, prompt):
        data = {"model": LLM_MODEL, "prompt": prompt, "stream": False}
        try:
            response = requests.post(OLLAMA_URL, json=data, timeout=30)
            if response.status_code == 200:
                return response.json().get("response", "")
        except Exception as e:
            return f"Error: {e}"
        return "Error calling LLM."

    async def text_to_speech(self, text, output_path="temp_audio.wav"):
        communicate = Communicate(text, "en-US-AndrewNeural")
        await communicate.save(output_path)
        return output_path

    def process_audio(self, audio_data):
        # 1. Whisper STT
        segments, _ = self.whisper.transcribe(audio_data)
        user_text = "".join([s.text for s in segments]).strip()
        return user_text

    async def chat_update(self, history):
        # This function will be triggered by Gradio
        # Note: Real-time mic handling in Gradio is usually done via gr.Audio(source="microphone")
        # For this pipeline, we'll keep the background thread for mic capture 
        # but update the UI state.
        return history

    def build_ui(self):
        with gr.Blocks(title="AI Avatar System") as demo:
            gr.Markdown("# 🎙️ Real-time AI Avatar")
            
            with gr.Row():
                with gr.Column(scale=1):
                    avatar_display = gr.Image(value=AVATAR_IMAGE, label="Avatar", interactive=False)
                    status_label = gr.Label(value="Status: Ready", label="System Status")
                
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(label="Conversation History")
                    msg = gr.Textbox(label="Type here (or speak into mic)", placeholder="Hello!")
                    clear = gr.Button("Clear")

            def respond(message, chat_history):
                # We'll use this for manual text input too
                bot_message = "I'm processing your request..."
                chat_history.append((message, bot_message))
                return "", chat_history

            msg.submit(respond, [msg, chatbot], [msg, chatbot])
            clear.click(lambda: None, None, chatbot, queue=False)
            
        return demo

    async def run(self):
        import sounddevice as sd
        import queue

        print("Pipeline running... Web UI starting.")
        
        audio_q = queue.Queue()
        def audio_callback(indata, frames, time, status):
            if status: print(status)
            audio_q.put(indata.copy())

        # Start Gradio in a non-blocking way if possible, or run mic in thread
        ui = self.build_ui()
        
        # Launch UI
        Thread(target=ui.launch, kwargs={"server_name": "0.0.0.0", "server_port": 8888, "share": False}).start()

        # Main Mic Loop
        with sd.InputStream(samplerate=16000, channels=1, callback=audio_callback, device=MIC_INDEX):
            while True:
                if not audio_q.empty():
                    full_audio = []
                    print("Listening...")
                    while True:
                        try:
                            chunk = audio_q.get(timeout=1.0)
                            full_audio.append(chunk)
                            rms = np.sqrt(np.mean(chunk**2))
                            if rms < 0.01 and len(full_audio) > 50: break
                        except queue.Empty:
                            break
                        await asyncio.sleep(0.01)
                    
                    if full_audio:
                        audio_data = np.concatenate(full_audio)
                        user_text = self.process_audio(audio_data)
                        
                        if user_text:
                            print(f"You said: {user_text}")
                            ai_text = await self.get_llm_response(user_text)
                            print(f"AI: {ai_text}")
                            
                            # Note: To update Gradio UI from background, we'd normally use a Queue 
                            # or Gradio's internal state. For simplicity, we'll log to console 
                            # and focus on the avatar integration.
                            
                            audio_path = await self.text_to_speech(ai_text)
                            # Call MuseTalk logic here...

                await asyncio.sleep(0.1)

if __name__ == "__main__":
    pipeline = AvatarPipeline()
    asyncio.run(pipeline.run())
