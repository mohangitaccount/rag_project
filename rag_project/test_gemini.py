import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
try:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    msg = llm.invoke("Hello, are you working?")
    print("Gemini Test Response:", msg.content)
    print("Gemini 2.5 Flash works successfully!")
except Exception as e:
    print("Error:", e)
