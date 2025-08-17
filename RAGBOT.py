import os
import glob
from langchain.vectorstores import Chroma
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from ollama import Client
import streamlit as st
from PyPDF2 import PdfReader
from docx import Document as DocxDocument

DATA_DIR = "documents"
# RECOMMENDED: Use a smaller, faster model for snappy replies
OLLAMA_MODEL = "phi3"  # e.g. "phi3", "llama2", "mistral:latest" (ensure you've ollama pull'ed it)

# Document loaders
def read_txt(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"Error reading TXT: {file_path}: {e}")
        return ""

def read_pdf(file_path):
    try:
        pdf = PdfReader(file_path)
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        return text
    except Exception as e:
        print(f"Error reading PDF: {file_path}: {e}")
        return ""

def read_docx(file_path):
    try:
        doc = DocxDocument(file_path)
        return "\n".join([para.text for para in doc.paragraphs])
    except Exception as e:
        print(f"Error reading DOCX: {file_path}: {e}")
        return ""

def load_documents_from_folder(folder):
    docs = []
    for ext, reader in [("*.txt", read_txt), ("*.pdf", read_pdf), ("*.docx", read_docx)]:
        for fname in glob.glob(os.path.join(folder, ext)):
            content = reader(fname)
            if content and content.strip():
                docs.append(Document(page_content=content, metadata={"source": fname}))
    return docs

def process_upload(uploaded_file):
    content = ""
    if uploaded_file.name.endswith(".txt"):
        try:
            content = uploaded_file.read().decode("utf-8")
        except Exception as e:
            st.error(f"Could not read TXT: {e}")
    elif uploaded_file.name.endswith(".pdf"):
        try:
            pdf = PdfReader(uploaded_file)
            content = "\n".join(page.extract_text() or "" for page in pdf.pages)
        except Exception as e:
            st.error(f"Could not read PDF: {e}")
    elif uploaded_file.name.endswith(".docx"):
        try:
            doc = DocxDocument(uploaded_file)
            content = "\n".join([para.text for para in doc.paragraphs])
        except Exception as e:
            st.error(f"Could not read DOCX: {e}")
    if content and content.strip():
        return Document(page_content=content, metadata={"source": uploaded_file.name})
    else:
        st.error("No readable content found in uploaded file.")
        return None

def split_docs(docs):
    # Speed tweak: fewer, larger chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    all_chunks = []
    for doc in docs:
        if doc and doc.page_content and doc.page_content.strip():
            all_chunks.extend(splitter.split_documents([doc]))
    return all_chunks

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
ollama_client = Client()

st.title("⚡ Local Fast RAG Chatbot: Chat with Your Documents!")

st.sidebar.header("📁 Add/Reload Documents")

if st.sidebar.button("Reload folder"):
    docs_from_folder = load_documents_from_folder(DATA_DIR)
    st.session_state['base_docs'] = split_docs(docs_from_folder)
    st.sidebar.success(f"Loaded {len(st.session_state['base_docs'])} chunks from {len(docs_from_folder)} files.")
elif 'base_docs' not in st.session_state:
    docs_from_folder = load_documents_from_folder(DATA_DIR)
    st.session_state['base_docs'] = split_docs(docs_from_folder)

uploaded_file = st.sidebar.file_uploader("Upload TXT/PDF/DOCX File", type=["txt", "pdf", "docx"])
if uploaded_file:
    uploaded_doc = process_upload(uploaded_file)
    if uploaded_doc:
        st.session_state['uploaded_doc'] = split_docs([uploaded_doc])
        st.sidebar.success(f"Uploaded: {uploaded_file.name} ({len(st.session_state['uploaded_doc'])} chunks)")
else:
    if 'uploaded_doc' not in st.session_state:
        st.session_state['uploaded_doc'] = []

all_chunks = st.session_state['base_docs'] + st.session_state.get('uploaded_doc', [])
n_chunks = len(all_chunks)
if n_chunks == 0:
    st.error("No readable document chunks! Please check your 'documents' folder or upload a supported file.")
    st.stop()

st.info(f"Total indexed document chunks: {n_chunks}")

vectordb = Chroma.from_documents(all_chunks, embedding_model, persist_directory="chromadb/")

# FAST: Use only top 3 most relevant context chunks
def get_llm_answer(query, db=vectordb, top_k=3):
    retriever = db.as_retriever()
    docs = retriever.get_relevant_documents(query)[:top_k]
    context = "\n".join([doc.page_content for doc in docs])
    if not context.strip():
        return "No relevant context found in any document."
    prompt = f"Based only on the following context, answer:\n---\n{context}\n---\nQuestion: {query}"
    res = ollama_client.generate(model=OLLAMA_MODEL, prompt=prompt)
    return res['response']

st.write("**Ask a question about your documents:**")

query = st.text_input("Your question")
if query:
    with st.spinner("Retrieving and thinking..."):
        answer = get_llm_answer(query)
    st.markdown("**Bot:** " + answer)

st.write("---")
st.caption(f"Docs read from: {DATA_DIR} | Model: {OLLAMA_MODEL} | Chunks: {n_chunks}")
st.caption("Speed optimized for local usage. Try smaller models for even faster responses.")
