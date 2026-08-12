sudo dnf update -y

sudo dnf install -y git python3.11 python3.11-pip python3.11-devel

cd /root

git clone YOUR_GITHUB_REPOSITORY_URL rag_chatbot

cd rag_chatbot

python3.11 -m venv venv

source venv/bin/activate

python --version

pip install --no-cache-dir -r requirements.txt

pip install --no-cache-dir torch==2.5.1+cpu \
--index-url https://download.pytorch.org/whl/cpu

pip install --no-cache-dir torchvision==0.20.1 \
--index-url https://download.pytorch.org/whl/cpu

nano .env

python -c "from dotenv import load_dotenv; import os; load_dotenv(); print('API KEY FOUND:', bool(os.getenv('GOOGLE_API_KEY')))"

python -c "import streamlit; print('Streamlit OK')"

python -c "from langchain_google_genai import ChatGoogleGenerativeAI; print('Gemini OK')"

python -c "from sentence_transformers import SentenceTransformer; print('Embeddings OK')"

python -c "import chromadb; print('ChromaDB OK')"

python -c "import torch, torchvision; print('Torch:', torch.__version__); print('Torchvision:', torchvision.__version__); print('CUDA:', torch.cuda.is_available())"

streamlit run app.py --server.address 0.0.0.0 --server.port 8501

                User
                 |
                 v
          Streamlit Web App
                 |
                 v
            Upload PDF
                 |
                 v
             PyPDF
                 |
                 v
        Text Chunking
                 |
                 v
       HuggingFace Embeddings
                 |
                 v
             ChromaDB
                 |
                 v
        Similarity Search
                 |
                 v
          Relevant Chunks
                 |
                 v
          Google Gemini
                 |
                 v
              Answer




              🧹 Disk Space Troubleshooting

If you get:

OSError: [Errno 28] No space left on device

Check:

df -h

Check pip cache:

pip cache purge

Clean temporary files:

sudo rm -rf /tmp/*

Check largest directories:

sudo du -xh / | sort -h | tail -20

For this project, use at least:

20 GB EBS
