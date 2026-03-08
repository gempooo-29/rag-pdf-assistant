from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.vectorstores import FAISS
import os

folder_path = "data"
documents = []

# 1. Load Documents
for file in os.listdir(folder_path):
    if file.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(folder_path, file))
        documents.extend(loader.load())

print(f"Total pages loaded: {len(documents)}")

# 2. Split Text into Chunks (Added)
# chunk_size: 1000 characters per chunk
# chunk_overlap: keeps 200 characters from previous chunk so context isn't cut off
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = text_splitter.split_documents(documents)

print(f"Total chunks created: {len(docs)}")

# 3. Embeddings & Vector Store
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Use 'docs' (the chunks) instead of 'documents' (the full pages)
vectorstore = FAISS.from_documents(docs, embeddings)
vectorstore.save_local("faiss_index")

print("Vector store created and saved.")