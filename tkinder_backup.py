import os
import glob
import threading
import tkinter as tk
from tkinter import scrolledtext

from langchain_community.vectorstores import Chroma
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from ollama import Client
from PyPDF2 import PdfReader
from docx import Document as DocxDocument

# ===== USER SETTINGS =====
DATA_DIR = "documents"
# 1. Choose a model you have already pulled with Ollama, e.g. "phi3", "mistral:latest", or "llama2"
OLLAMA_MODEL = "mistral:latest"
# 2. Make sure to run, for example: ollama pull mistral  (or) ollama pull phi3
# =========================

def read_txt(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except:
        return ""

def read_pdf(path):
    try:
        pdf = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except:
        return ""

def read_docx(path):
    try:
        doc = DocxDocument(path)
        return "\n".join([para.text for para in doc.paragraphs])
    except:
        return ""

def load_documents_from_folder(folder):
    docs = []
    for ext, func in [("*.txt", read_txt), ("*.pdf", read_pdf), ("*.docx", read_docx)]:
        for fname in glob.glob(os.path.join(folder, ext)):
            content = func(fname)
            if content and content.strip():
                docs.append(Document(page_content=content, metadata={"source": fname}))
    return docs

def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=50)
    all_chunks = []
    for doc in docs:
        if doc and doc.page_content and doc.page_content.strip():
            all_chunks.extend(splitter.split_documents([doc]))
    return all_chunks

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
ollama_client = Client()

def build_index_or_error():
    base_docs = split_docs(load_documents_from_folder(DATA_DIR))
    if not base_docs:
        return None, 0
    vectordb = Chroma.from_documents(base_docs, embedding_model, persist_directory="chromadb/")
    return vectordb, len(base_docs)

vectordb, chunk_count = build_index_or_error()

class RagTkApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("⚡ Local RAGBot (Tkinter-Fast)")

        if not vectordb:
            tk.Label(self, text="No documents found in 'documents' folder.\nPlease add .txt, .pdf, or .docx files and restart.", fg="red", font=("Arial", 13)).pack(padx=10, pady=40)
            return

        tk.Label(self, text=f"Indexed Chunks: {chunk_count} | Model: {OLLAMA_MODEL}", bg="#f0f0ff").pack(fill="x", padx=8, pady=4)

        self.text_area = scrolledtext.ScrolledText(self, height=20, width=85, font=("Consolas", 12))
        self.text_area.pack(padx=8, pady=4)
        self.text_area.insert("end", "Welcome! Ask about your local documents below.\n\n")
        self.text_area.config(state="disabled")

        self.entry = tk.Entry(self, font=("Consolas", 13))
        self.entry.pack(fill="x", padx=8, pady=(6, 3))
        self.entry.bind('<Return>', lambda e: self.ask())

        btn_frame = tk.Frame(self)
        btn_frame.pack(pady=(0, 10))
        self.ask_btn = tk.Button(btn_frame, text="Ask", command=self.ask, width=15)
        self.ask_btn.pack(side="left", padx=10)
        self.reload_btn = tk.Button(btn_frame, text="Reload folder", command=self.reload_index, width=15)
        self.reload_btn.pack(side="left")

    def rag_query(self, question):
        retriever = vectordb.as_retriever()
        docs = retriever.get_relevant_documents(question)[:2]
        context = "\n".join([doc.page_content for doc in docs])
        if not context.strip():
            return "[No relevant context found in any loaded document.]"
        prompt = f"Based only on this context, answer:\n---\n{context}\n---\nQuestion: {question}"
        try:
            resp = ollama_client.generate(model=OLLAMA_MODEL, prompt=prompt)
            return resp['response']
        except Exception as e:
            if "not found (status code: 404)" in str(e):
                return f"[Error: Model '{OLLAMA_MODEL}' not found. Please run 'ollama pull {OLLAMA_MODEL.split(':')[0]}' in your terminal and restart!]"
            return f"[Error running LLM: {e}]"

    def ask(self):
        question = self.entry.get().strip()
        if not question: return
        self.entry.delete(0, 'end')
        self.text_area.config(state="normal")
        self.text_area.insert("end", "\n\nYou: " + question + "\n")
        self.text_area.insert("end", "Bot (thinking...)")
        self.text_area.see(tk.END)
        self.text_area.config(state="disabled")
        threading.Thread(target=self.answer_thread, args=(question,), daemon=True).start()

    def answer_thread(self, question):
        try:
            answer = self.rag_query(question)
        except Exception as ex:
            answer = f"[Error: {ex}]"
        self.text_area.config(state="normal")
        self.text_area.delete("end-1c linestart", "end")
        self.text_area.insert("end", f"Bot: {answer}\n")
        self.text_area.config(state="disabled")
        self.text_area.see(tk.END)

    def reload_index(self):
        global vectordb, chunk_count
        self.text_area.config(state="normal")
        self.text_area.insert("end", "\nReloading and re-indexing folder...\n")
        self.text_area.config(state="disabled")
        self.update()
        vectordb, chunk_count = build_index_or_error()
        self.text_area.config(state="normal")
        msg = f"Reloaded. Chunks: {chunk_count}\n\n" if chunk_count else "No documents found after reload.\n"
        self.text_area.insert("end", msg)
        self.text_area.config(state="disabled")

if __name__ == "__main__":
    app = RagTkApp()
    app.mainloop()
