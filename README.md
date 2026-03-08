# 📄 Local PDF RAG Assistant

A private, free, and local Chat-with-PDF application using **LangChain**, **Streamlit**, and **Ollama**.

## 🚀 Features
- **100% Free**: Uses HuggingFace embeddings and Ollama (Llama 3).
- **Private**: Your data never leaves your computer.
- **Easy UI**: Built with Streamlit for a clean web interface.

## 🛠️ Setup Instructions

### 1. Install Ollama
Download and install Ollama from [ollama.com](https://ollama.com). 
Once installed, run this in your terminal:
```bash
ollama run llama3

### 2. Clone and Install

git clone https://github.com
cd rag_pdf_assistant
python -m venv venv
source venv/bin/activate  # Or venv\Scripts\activate on Windows
pip install -r requirements.txt


### 3. Run this statment
python rag_app.py

### 4. Run the App

streamlit run app.py

###🧰 Tech Stack
# Framework: LangChain
# LLM: Ollama (Llama 3)
# Embeddings: HuggingFace (all-MiniLM-L6-v2)
# Vector Store: FAISS
# UI: Streamlit

