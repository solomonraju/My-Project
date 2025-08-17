import os
import glob
import threading
import pytesseract
import tkinter as tk
from tkinter import scrolledtext, filedialog, messagebox
from PIL import Image, ImageTk
import requests
from bs4 import BeautifulSoup
import datetime
import pytz
import csv
import openpyxl
import speech_recognition as sr
import pyttsx3

from langchain_community.vectorstores import Chroma, FAISS
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from ollama import Client
from PyPDF2 import PdfReader
from docx import Document as DocxDocument

OWNER = "Solomon"
OLLAMA_MODEL = "phi3"
DATA_DIR = "documents"
IMG_PATH = os.path.join(DATA_DIR, "images.jpg")
WEATHER_API_KEY = "de8fe378f661d3ace867e82d2664f676"
LOG_FILE = "ragbot_log.txt"
KB_FILE = "custom_kb.txt"

def read_txt(path): 
    try: return open(path, "r", encoding="utf-8").read()
    except: return ""
def read_pdf(path):
    try:
        pdf = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except: return ""
def read_docx(path):
    try:
        doc = DocxDocument(path)
        return "\n".join([para.text for para in doc.paragraphs])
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
def read_xlsx(path):
    try:
        wb = openpyxl.load_workbook(path, data_only=True)
        texts = []
        for ws in wb.worksheets:
            for row in ws.iter_rows(values_only=True):
                texts.append(",".join([str(cell) if cell is not None else "" for cell in row]))
        return "\n".join(texts)
    except: return ""
def read_image_text(path):
    try:
        img = Image.open(path)
        txt = pytesseract.image_to_string(img)
        return txt
    except Exception as e:
        return ""
def read_weblink(url):
    try:
        resp = requests.get(url, timeout=7)
        soup = BeautifulSoup(resp.text, "html.parser")
        return soup.get_text(separator="\n", strip=True)
    except Exception as e:
        return ""
LOADER_MAP = {
    ".txt": read_txt, ".pdf": read_pdf, ".docx": read_docx,
    ".md": read_md, ".csv": read_csv, ".xlsx": read_xlsx, ".xls": read_xlsx,
    ".jpg": read_image_text, ".png": read_image_text, ".jpeg": read_image_text,
}
web_prefixes = ("http://", "https://")

def load_documents_from_folder(folder):
    docs = []
    for ext, reader in LOADER_MAP.items():
        for fname in glob.glob(os.path.join(folder, "*" + ext)):
            content = reader(fname)
            if content and content.strip():
                docs.append(Document(page_content=content, metadata={"source": fname}))
    # URLs from "_links.txt" for web
    links_file = os.path.join(folder, "_links.txt")
    if os.path.exists(links_file):
        for url in open(links_file, encoding="utf-8"):
            url = url.strip()
            if url.startswith(web_prefixes):
                content = read_weblink(url)
                if content and len(content) > 20:
                    docs.append(Document(page_content=content, metadata={"source": url}))
    # Owner knowledge base
    if os.path.exists(KB_FILE):
        kb_text = open(KB_FILE, encoding="utf-8").read()
        if kb_text.strip():
            docs.append(Document(page_content=kb_text, metadata={"source": "Solomon_KB"}))
    return docs

def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=290, chunk_overlap=40)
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
    vectordb = FAISS.from_documents(base_docs, embedding_model)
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

def log_interaction(question, answer):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"Q: {question}\nA: {answer}\n----\n")
def voice_input():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        try:
            say("Speak your question, Solomon.")
            audio = r.listen(source, timeout=8)
            text = r.recognize_google(audio)
            return text
        except: return ""
def say(text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 175)
    engine.say(text)
    engine.runAndWait()
def teach_fact(text):
    with open(KB_FILE, "a", encoding="utf-8") as f:
        f.write(text.strip() + "\n")

class RagTkApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"Super RAGBot: Created for {OWNER}")
        main_bg, accent = "#1f2737", "#2071de"
        border_color = "#18b88e"
        self.configure(bg=main_bg)
        self.resizable(False, False)
        # Sidebar
        sidebar = tk.Frame(self, bg=accent, width=188, bd=5, relief="groove", highlightbackground=border_color,
                           highlightcolor=border_color, highlightthickness=4)
        sidebar.pack(side="left", fill="y")
        tk.Label(sidebar, text="RAGBot", fg="#ffe", bg=accent, font=("Rockwell", 24, "bold")).pack(pady=(15,7))
        try:
            if os.path.exists(IMG_PATH):
                img_obj = Image.open(IMG_PATH).resize((130, 130))
                self.roboimg = ImageTk.PhotoImage(img_obj)
                tk.Label(sidebar, image=self.roboimg, bg=accent, bd=2, relief="raised").pack(pady=(6,14))
        except:
            tk.Label(sidebar, text="🤖", fg="#ffd700", bg=accent, font=("Arial", 38, "bold")).pack(pady=30)
        tk.Label(sidebar, text=f"Created\nby\n{OWNER}", fg="#ffd700", bg=accent, font=("Space Mono",14,"bold")).pack(
            pady=(14,8), anchor="center")
        tk.Label(sidebar, text="Bangalore: " + get_weather('Bangalore','IN'), fg="#fff", bg=accent, font=("Arial",11)).pack(pady=(19,0))
        tk.Label(sidebar, text="London: " + get_weather('London','GB'), fg="#fff", bg=accent, font=("Arial",11)).pack()
        t_bgl = get_time('Bangalore', 'Asia/Kolkata')[0]
        t_lon = get_time('London', 'Europe/London')
        tk.Label(sidebar, text=f"IST: {t_bgl}", fg="#fff", bg=accent, font=("Arial",10)).pack()
        tk.Label(sidebar, text=f"GMT: {t_lon}", fg="#fff", bg=accent, font=("Arial",10)).pack()

        chatf = tk.Frame(self, bg=main_bg, bd=3, relief="solid", highlightbackground=border_color, highlightcolor=border_color, highlightthickness=3)
        chatf.pack(side="left", fill="both", expand=True)
        self.text_area = scrolledtext.ScrolledText(chatf, height=21, width=90, font=("Consolas", 13),
            bg="#e6eef7", fg="#212b44", bd=2, relief="sunken", insertbackground=accent, highlightthickness=2)
        self.text_area.pack(padx=14, pady=13)
        self.text_area.insert("end", f"👋 Welcome, {OWNER}! Ask about your local docs/images/links or use 'teach:' to add a fact.\n")
        self.text_area.config(state="disabled")
        inp_frame = tk.Frame(chatf, bg=main_bg)
        inp_frame.pack(pady=7)
        self.entry = tk.Entry(inp_frame, font=("Consolas", 13), width=58, bg="#fdfaee", relief="flat")
        self.entry.pack(side="left", padx=(16,3))
        self.entry.bind('<Return>', lambda e: self.ask())
        tk.Button(inp_frame, text="ASK 🤖", font=("Arial", 13,"bold"), bg=accent, fg="#fff",
            cursor="hand2",activebackground="#1b4251",activeforeground="#fff", command=self.ask,width=10,bd=0).pack(side="left", padx=8)
        tk.Button(inp_frame, text="🎤 Speak", font=("Arial",10), command=self.ask_voice, bg="#f6ba04", fg="#112244", bd=0, width=8).pack(side="left", padx=5)
        tk.Button(inp_frame, text="Upload", font=("Arial", 10), bg="#36a73c", fg="#fff",
            activebackground="#247622",activeforeground="#fff", command=self.upload_file,width=8,bd=0).pack(side="left", padx=2)
        tk.Button(inp_frame, text="Reload", font=("Arial",10), bg="#e07b18", fg="#fff",
            activebackground="#ba6215",activeforeground="#fff", command=self.reload_index,width=8,bd=0).pack(side="left")
        tk.Button(inp_frame, text="Export", font=("Arial",10), bg="#3556e0", fg="#fff",
            activebackground="#2737ad",activeforeground="#fff", command=self.export_log,width=8,bd=0).pack(side="left", padx=4)
        self.notevar = tk.StringVar()
        tk.Label(chatf, textvariable=self.notevar, font=("Arial", 10,"italic"), fg="#2b9242", bg=main_bg).pack(anchor="w", padx=18)

    def super_prompt(self, question, context):
        # Main SMART prompt engineering; includes owner and comparison logic
        return (f"You are a fast, expert AI. Address answers to Solomon. "
            "Read the CONTEXT then answer and compare if answers differ.\n"
            f"Summarize, paraphrase, format, correct grammar, and show multiple answers as needed.\n"
            f"Owner fact: 'Tibco is a company with many products: EMS, HAWK, RV, BW.'.\n"
            f"CONTEXT:\n{context}\n"
            f"QUESTION: {question}\n"
            f"1) Summarize 2) Paraphrase 3) Compare if multiple or internet answer is available\n"
            "Always greet Solomon in your answer.\n"
        )
    def rag_query(self, question):
        retriever = vectordb.as_retriever()
        docs = retriever.get_relevant_documents(question)[:7]
        context = "\n".join([doc.page_content for doc in docs])
        lrsp = ""
        # If "internet" or "web" in question, do a web search as well
        if any(x in question.lower() for x in ["internet", "web", "current", "latest", "online", "news", "today"]):
            try:
                from duckduckgo_search import ddg
                sr = ddg(question, max_results=1)
                if sr:
                    snippet = sr[0].get("body", "")
                    if snippet:
                        lrsp = "\n---INTERNET SEARCH---\n" + snippet
            except:
                pass
        if not context.strip() and not lrsp:
            return f"[No relevant context found, {OWNER}. Try uploading docs or ask for latest web info.]"
        prompt = self.super_prompt(question, context + lrsp)
        try:
            resp = ollama_client.generate(model=OLLAMA_MODEL, prompt=prompt)
            return resp['response']
        except Exception as e:
            if "not found (status code: 404)" in str(e):
                return (f"[Error: Model '{OLLAMA_MODEL}' not found. Please run 'ollama pull "
                        f"{OLLAMA_MODEL.split(':')}' in your terminal and restart!]")
            return f"[Error running LLM: {e}]"
    def ask(self):
        q = self.entry.get().strip()
        if not q.strip(): return
        if q.lower().startswith("teach:"):
            fact = q[len("teach:"):].strip()
            teach_fact(fact)
            self.reload_index()
            self.notevar.set(f"Added to your knowledge base, {OWNER}.")
            return
        self.entry.delete(0, 'end')
        self.text_area.config(state="normal")
        self.text_area.insert("end", f"\n\n🧑‍💼 {OWNER}: {q}\n🤖 Bot (thinking...)\n")
        self.text_area.see(tk.END)
        self.text_area.config(state="disabled")
        threading.Thread(target=self.answer_thread, args=(q,), daemon=True).start()
    def answer_thread(self, q):
        answer = self.rag_query(q)
        self.text_area.config(state="normal")
        self.text_area.delete("end-2l linestart", "end")
        self.text_area.insert("end", f"🤖 Bot:\n{answer.strip()}\n")
        self.text_area.config(state="disabled")
        self.text_area.see(tk.END)
        say(answer)
        log_interaction(q, answer)
    def ask_voice(self):
        self.notevar.set("Listening for your question, Solomon...")
        q = voice_input()
        self.notevar.set(f"You said: {q}")
        if q: self.entry.insert(0, q)
    def reload_index(self):
        global vectordb, chunk_count
        self.text_area.config(state="normal")
        self.text_area.insert("end", "\nReloading and re-indexing knowledge base...\n")
        self.text_area.config(state="disabled")
        self.update()
        vectordb, chunk_count = build_index_or_error()
        self.notevar.set(f"Knowledge base reloaded: {chunk_count} chunks")
    def upload_file(self):
        filetypes = [
            ('Text', '*.txt'), ('PDF', '*.pdf'), ('Word', '*.docx'), ('Markdown', '*.md'),
            ('CSV', '*.csv'), ('Excel', '*.xlsx;*.xls'), ('Image', '*.jpg;*.jpeg;*.png'), ('All files', '*')
        ]
        uploaded = filedialog.askopenfilename(title='Select file or enter web URL', filetypes=filetypes)
        if not uploaded: return
        if uploaded.lower().startswith(web_prefixes):
            with open(os.path.join(DATA_DIR, "_links.txt"), "a", encoding="utf-8") as f:
                f.write(uploaded+"\n")
            self.notevar.set("URL added, reindexing knowledge base ...")
        else:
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
            if ext in ['.jpg', '.png', '.jpeg']:
                # Save as binary
                with open(dest, "wb") as f:
                    f.write(open(uploaded, "rb").read())
            else:
                with open(dest, "w", encoding="utf-8") as f:
                    f.write(content)
            self.notevar.set(f"{fname} uploaded. Reindexing...")
        self.reload_index()
    def export_log(self):
        import shutil
        from tkinter import messagebox
        export_dest = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="Solomon_RAGBot_Log.txt")
        if export_dest:
            shutil.copyfile(LOG_FILE, export_dest)
            messagebox.showinfo("Exported", f"Chat log exported to {export_dest}")

if __name__ == "__main__":
    if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)
    RagTkApp().mainloop()
