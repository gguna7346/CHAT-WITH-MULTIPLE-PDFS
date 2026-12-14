import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ No API key found!")
    exit()

genai.configure(api_key=api_key)

# List all available models
print("Available models:\n")
for model in genai.list_models():
    if 'embedContent' in model.supported_generation_methods:
        print(f"✓ EMBEDDING: {model.name}")
    else:
        print(f"  {model.name}")
