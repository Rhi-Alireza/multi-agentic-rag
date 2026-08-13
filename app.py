import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from graph import app_graph

st.set_page_config(page_title="Multi-Agent RAG Assistant", page_icon="🤖")

st.title("🤖 Multi-Agent RAG System")
st.caption("M.Sc. Project - Multi-Agent System using LangGraph, Ollama (Phi-3) & ChromaDB")

uploaded_file = st.file_uploader("Upload your PDF document", type=["pdf"])

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF uploaded successfully!")

    # Load & Split PDF
    with st.spinner("Processing PDF and updating ChromaDB..."):
        loader = PyPDFLoader("temp.pdf")
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        chunks = splitter.split_documents(docs)

        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        vectorstore = Chroma.from_documents(
            documents=chunks, 
            embedding=embeddings, 
            persist_directory="./chroma_db"
        )
    
    st.info(f"PDF processed into {len(chunks)} chunks and indexed in ChromaDB.")

    question = st.text_input("Ask a question about the document:")

    if question:
        with st.spinner("Executing Multi-Agent Workflow..."):
            inputs = {"question": question}
            result = app_graph.invoke(inputs)

        st.subheader("Final Answer")
        st.write(result.get("generation", "No answer generated."))

        st.subheader("Retrieved Context Chunks")
        for i, doc in enumerate(result.get("documents", [])):
            with st.expander(f"Chunk {i+1} (Page {doc.metadata.get('page', 0)+1})"):
                st.write(doc.page_content)