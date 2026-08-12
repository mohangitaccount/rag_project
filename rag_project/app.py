import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG Chatbot")
st.markdown("### Google Gemini | LangChain | ChromaDB")

# -------------------------------
# Sidebar
# -------------------------------

with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose PDF", type=["pdf"])
    
    st.header("Settings")
    answer_mode = st.selectbox(
        "Answer Mode:",
        ["PDF Only", "General AI", "Smart / Both"]
    )

    if st.button("Clear Chat"):
        st.session_state.messages = []

# -------------------------------
# Chat History
# -------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -------------------------------
# Backend Setup
# -------------------------------

# Make sure GOOGLE_API_KEY is available
google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    st.error("Please set GOOGLE_API_KEY in your .env file.")
    st.stop()

# Initialize Gemini (gemini-3.5-flash is standard and supported)
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0.3
)

# Process PDF if uploaded and needed by the mode
retriever = None
if uploaded_file and answer_mode != "General AI":
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        pdf_path = tmp.name

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        docs,
        embeddings
    )
    retriever = vectordb.as_retriever()

def extract_text(response_obj):
    if isinstance(response_obj, str):
        return response_obj
    elif isinstance(response_obj, list):
        return "".join([block.get("text", "") for block in response_obj if isinstance(block, dict) and block.get("type") == "text"])
    return str(response_obj)

# -------------------------------
# User Question
# -------------------------------

question = st.chat_input("Ask your question...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = ""

            if answer_mode == "General AI":
                # Mode: General AI
                ai_msg = llm.invoke(question)
                response = extract_text(ai_msg.content)

            elif answer_mode == "PDF Only":
                # Mode: PDF Only
                if not retriever:
                    response = "Please upload a PDF first to use PDF Only mode."
                else:
                    prompt_template = """Use the following pieces of context to answer the user's question.
If the answer is not present in the context, output EXACTLY this sentence: "I could not find this information in the uploaded document."
Do not use your general knowledge.

Context: {context}

Question: {question}

Answer:"""
                    PROMPT = PromptTemplate(
                        template=prompt_template, input_variables=["context", "question"]
                    )
                    qa_chain = RetrievalQA.from_chain_type(
                        llm=llm,
                        retriever=retriever,
                        chain_type="stuff",
                        chain_type_kwargs={"prompt": PROMPT}
                    )
                    answer = qa_chain.invoke(question)
                    raw_result = answer["result"] if isinstance(answer, dict) else answer
                    response = extract_text(raw_result)

            elif answer_mode == "Smart / Both":
                # Mode: Smart / Both
                if not retriever:
                    response = "Please upload a PDF first to use Smart / Both mode."
                else:
                    prompt_template = """You are a helpful assistant. First, evaluate whether the provided context contains enough information to answer the question.
If the context has the answer, provide the answer and prepend it with "[Based on PDF]".
If the context does not contain the answer, ignore the context and use your general knowledge to answer the question, prepending your answer with "[Based on General Knowledge]".

Context: {context}

Question: {question}

Answer:"""
                    PROMPT = PromptTemplate(
                        template=prompt_template, input_variables=["context", "question"]
                    )
                    qa_chain = RetrievalQA.from_chain_type(
                        llm=llm,
                        retriever=retriever,
                        chain_type="stuff",
                        chain_type_kwargs={"prompt": PROMPT}
                    )
                    answer = qa_chain.invoke(question)
                    raw_result = answer["result"] if isinstance(answer, dict) else answer
                    response = extract_text(raw_result)

            st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
