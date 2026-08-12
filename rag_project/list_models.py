import os
from dotenv import load_dotenv
import requests

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
response = requests.get(url)

if response.status_code == 200:
    models = response.json().get("models", [])
    print("Available Models supporting generateContent:")
    for m in models:
        if "generateContent" in m.get("supportedGenerationMethods", []):
            print(f"- {m['name']}")
else:
    print(f"Error fetching models: {response.status_code} - {response.text}")
