import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
try:
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")
    msg = llm.invoke("Say hello")
    print("Direct Test Response:", msg.content)
    print("gemini-3.5-flash works successfully!")
except Exception as e:
    print("Error:", e)
