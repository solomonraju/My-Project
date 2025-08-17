import os
import glob
import threading
import tkinter as tk
from tkinter import scrolledtext, filedialog
from PIL import Image, ImageTk

from langchain_community.vectorstores import Chroma
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from ollama import Client

from PyPDF2 import PdfReader
from docx import Document as DocxDocument
import csv
import requests
import datetime
import pytz

OLLAMA_MODEL = "phi3"  # Use fastest small model you have (phi3, mistral:latest, llama2)
DATA_DIR = "documents"
IMG_PATH = os.path.join(DATA_DIR, "images.jpg")  # jpg or png, adjust here

WEATHER_API_KEY = "de8fe378f661d3ace867e82d2664f676"

def read_txt(path): 
    try: return open(path, "r", encoding="utf-8").read()
    except: return ""
def read_pdf(path):
    try: pdf = PdfReader(path); return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except: return ""
def read_docx(path):
    try: doc = DocxDocument(path); return "\n".join([para.text for para in doc.paragraphs])
    except: return ""
def read_md(path):
    try: return open(path, "r", encoding="utf-8").read()
    except: return ""
def read_csv(path): 
    try:
        with open(path, newline='', encoding="utf-8") as f:
            reader = csv.reader(f)
            return "\n".join(",".join(row) for row in reader)
    except: return ""

LOADER_MAP = {
    ".txt": read_txt, ".pdf": read_pdf, ".docx": read_docx, ".md": read_md, ".csv": read_csv
}

def load_documents_from_folder(folder):
    docs = []
    for ext, reader in LOADER_MAP.items():
        for fname in glob.glob(os.path.join(folder, "*" + ext)):
            content = reader(fname)
            if content and content.strip():
                docs.append(Document(page_content=content, metadata={"source": fname}))
    return docs

def split_docs(docs):
    # Extremely small chunks for pinpoint retrieval + low overlap for speed
    splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=50)
    all_chunks = []
    for doc in docs:
        if doc and doc.page_content and doc.page_content.strip():
            all_chunks.extend(splitter.split_documents([doc]))
    return all_chunks

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
ollama_client = Client()

def build_index_or_error():
    base_docs = split_docs(load_documents_from_folder(DATA_DIR))
    if not base_docs: return None, 0
    vectordb = Chroma.from_documents(base_docs, embedding_model, persist_directory="chromadb/")
    return vectordb, len(base_docs)

vectordb, chunk_count = build_index_or_error()

def get_weather(city, country_code):
    url = (
        f"https://api.openweathermap.org/data/2.5/weather?q={city},{country_code}"
        f"&appid={WEATHER_API_KEY}&units=metric")
    try:
        resp = requests.get(url)
        data = resp.json()
        if data.get("cod") == 200:
            desc = data["weather"][0]["description"].capitalize()
            temp = data["main"]["temp"]
            return f"{desc}, {temp}°C"
        else:
            return "N/A"
    except Exception as e:
        return "N/A"

def get_time(city, zone):
    try:
        tz = pytz.timezone(zone)
        dt = datetime.datetime.now(tz)
        return dt.strftime("%I:%M %p, %a %d %b"), zone
    except:
        return "N/A", zone

class RagTkApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Created by Solomon - Local RAGBot")
        main_bg, accent, dark, light = "#1e1b2d", "#1985a1", "#73859f", "#e2ecff"
        self.configure(bg=main_bg)
        self.resizable(False, False)
        sidebar = tk.Frame(self, bg=accent, width=165)
        sidebar.pack(side="left", fill="y")
        tk.Label(sidebar, text="RAGBot", fg="#ffe", bg=accent, font=("Rockwell", 23, "bold")).pack(pady=(18,5))
        # Robo image or jpg
        try:
            if os.path.exists(IMG_PATH):
                img_obj = Image.open(IMG_PATH).resize((110, 110))
                self.roboimg = ImageTk.PhotoImage(img_obj)
                tk.Label(sidebar, image=self.roboimg, bg=accent).pack(pady=(5,9))
        except:
            tk.Label(sidebar, text="🤖", fg="#ffd700", bg=accent, font=("Arial", 36, "bold")).pack(pady=30)
        tk.Label(sidebar, text="Created\nby\nSolomon", fg="#ffd700", bg=accent, font=("Space Mono",11,"bold")).pack(pady=(17,6), anchor="center")
        tk.Label(sidebar, text="Bangalore: " + get_weather('Bangalore','IN'), fg="#fff", bg=accent, font=("Arial",11)).pack(pady=(26,0))
        tk.Label(sidebar, text="London: " + get_weather('London','GB'), fg="#fff", bg=accent, font=("Arial",11)).pack()
        t_bgl = get_time('Bangalore', 'Asia/Kolkata')[0]
        t_lon = get_time('London', 'Europe/London')
        tk.Label(sidebar, text=f"IST: {t_bgl}", fg="#fff", bg=accent, font=("Arial",10)).pack()
        tk.Label(sidebar, text=f"GMT: {t_lon}", fg="#fff", bg=accent, font=("Arial",10)).pack()

        chatf = tk.Frame(self, bg=main_bg)
        chatf.pack(side="left", fill="both", expand=True)
        self.text_area = scrolledtext.ScrolledText(chatf, height=20, width=86, font=("Consolas", 13),
            bg=light, fg="#1e2239", bd=0, insertbackground=accent, highlightthickness=2)
        self.text_area.pack(padx=12, pady=10)
        self.text_area.insert("end", "👋 Welcome! Ask about your local docs below.\n")
        self.text_area.config(state="disabled")

        inp_frame = tk.Frame(chatf, bg=main_bg)
        inp_frame.pack(pady=4)
        self.entry = tk.Entry(inp_frame, font=("Consolas", 13), width=58, bg="#fdfaee", relief="flat")
        self.entry.pack(side="left", padx=(10,3))
        self.entry.bind('<Return>', lambda e: self.ask())
        tk.Button(inp_frame, text="ASK 🤖", font=("Arial", 13,"bold"), bg=accent, fg="#fff",
            cursor="hand2",activebackground="#1b4251",activeforeground="#fff", command=self.ask,width=10,bd=0).pack(side="left", padx=7)
        tk.Button(inp_frame, text="Upload", font=("Arial", 10), bg="#36a73c", fg="#fff",
            activebackground="#247622",activeforeground="#fff", command=self.upload_file,width=8,bd=0).pack(side="left", padx=1)
        tk.Button(inp_frame, text="Reload", font=("Arial",10), bg="#e07b18", fg="#fff",
            activebackground="#ba6215",activeforeground="#fff", command=self.reload_index,width=8,bd=0).pack(side="left")
        self.notevar = tk.StringVar()
        tk.Label(chatf, textvariable=self.notevar, font=("Arial", 10,"italic"), fg="#247622", bg=main_bg).pack(anchor="w", padx=16)

    def better_prompt(self, question, context):
        # Opt for extreme speed: ultra focused prompt, multi-answer logic
        prompt = (
         f"Answer the question accurately based ONLY on this CONTEXT.\n"
         f"- Summarize if long.\n"
         f"- Paraphrase and format, fix grammar.\n"
         f"- Think, reflect deeply. If document has multiple possible answers, show both as Answer 1 and Answer 2.\n"
         f"CONTEXT:\n{context}\nQUESTION: {question}\n"
        )
        return prompt

    def rag_query(self, question):
        retriever = vectordb.as_retriever()
        docs = retriever.get_relevant_documents(question)[:4]
        context = "\n".join([doc.page_content for doc in docs])
        if not context.strip(): return "[No relevant context found in any loaded document.]"
        prompt = self.better_prompt(question, context)
        try:
            resp = ollama_client.generate(model=OLLAMA_MODEL, prompt=prompt)
            return resp['response']
        except Exception as e:
            if "not found (status code: 404)" in str(e):
                return (f"[Error: Model '{OLLAMA_MODEL}' not found. Please run 'ollama pull "
                        f"{OLLAMA_MODEL.split(':')[0]}' in your terminal and restart!]")
            return f"[Error running LLM: {e}]"

    def ask(self):
        q = self.entry.get().strip()
        if not q: return
        self.entry.delete(0, 'end')
        self.text_area.config(state="normal")
        self.text_area.insert("end", "\n\n🧑‍💼 You: " + q + "\n🤖 Bot (thinking...)\n")
        self.text_area.see(tk.END)
        self.text_area.config(state="disabled")
        threading.Thread(target=self.answer_thread, args=(q,), daemon=True).start()

    def answer_thread(self, q):
        try: answer = self.rag_query(q)
        except Exception as ex: answer = f"[Error: {ex}]"
        self.text_area.config(state="normal")
        self.text_area.delete("end-2l linestart", "end")
        self.text_area.insert("end", f"🤖 Bot:\n{answer.strip()}\n")
        self.text_area.config(state="disabled")
        self.text_area.see(tk.END)

    def reload_index(self):
        global vectordb, chunk_count
        self.text_area.config(state="normal")
        self.text_area.insert("end", "\nReloading and re-indexing folder...\n")
        self.text_area.config(state="disabled")
        self.update()
        vectordb, chunk_count = build_index_or_error()
        self.notevar.set(f"Docs reloaded, total chunks: {chunk_count}")

    def upload_file(self):
        filetypes = [('Text', '*.txt'), ('PDF', '*.pdf'), ('Word', '*.docx'), ('Markdown', '*.md'), ('CSV', '*.csv'), ('All files', '*')]
        uploaded = filedialog.askopenfilename(title='Select file', filetypes=filetypes)
        if not uploaded: return
        ext = os.path.splitext(uploaded)[-1].lower()
        loader = LOADER_MAP.get(ext)
        if not loader:
            self.notevar.set(f"Unsupported file: {uploaded}")
            return
        content = loader(uploaded)
        if not content.strip():
            self.notevar.set(f"Could not read file: {uploaded}")
            return
        fname = os.path.basename(uploaded)
        dest = os.path.join(DATA_DIR, fname)
        with open(dest, "w", encoding="utf-8") as f:
            f.write(content)
        self.notevar.set(f"{fname} uploaded. Reindexing...")
        self.reload_index()

if __name__ == "__main__":
    if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)
    RagTkApp().mainloop()
