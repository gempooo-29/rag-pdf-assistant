import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

# --- Page Config ---
st.set_page_config(page_title="PDF AI Assistant", page_icon="🤖")
st.title("📄 RAG SYSTEM FOR PDFs")

# --- Load Resources (Cached so it's fast) ---
@st.cache_resource
def load_rag_system():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    llm = OllamaLLM(model="llama3")
    
    prompt = ChatPromptTemplate.from_template("""
    Answer the following question based only on the provided context:
    <context>{context}</context>
    Question: {input}""")
    
    document_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(vectorstore.as_retriever(), document_chain)

# Initialize the chain
try:
    rag_chain = load_rag_system()
    st.success("Database loaded! Ready for questions.")
except Exception as e:
    st.error(f"Error loading index: Make sure you ran rag_app.py first!")

# --- UI Layout ---
user_question = st.text_input("Ask a question about your documents:")
ask_button = st.button("Get Answer")

if ask_button and user_question:
    with st.spinner("Thinking... (Ollama is working)"):
        response = rag_chain.invoke({"input": user_question})
        st.markdown("### 🤖 AI Answer:")
        st.write(response["answer"])
