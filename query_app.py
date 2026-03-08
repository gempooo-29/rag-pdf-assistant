import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Load the FREE embedding model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 2. Load your saved FAISS index
vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

# 3. Setup the FREE Chat Model (Ollama)
# Make sure Ollama is running on your computer!
llm = OllamaLLM(model="llama3")

# 4. Create a Prompt
prompt = ChatPromptTemplate.from_template("""
Answer the following question based only on the provided context:
<context>
{context}
</context>
Question: {input}""")

# 5. Build the Chain
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(vectorstore.as_retriever(), document_chain)

# 6. Ask the question
response = retrieval_chain.invoke({"input": "What is the main topic of these documents?"})

print("\n--- AI Answer ---")
print(response["answer"])
