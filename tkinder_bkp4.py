import os, glob, threading, tempfile, datetime, pytz, pyttsx3, csv, openpyxl, sys, json, shutil, hashlib, requests
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import scrolledtext, filedialog, messagebox, ttk
from bs4 import BeautifulSoup
from functools import lru_cache

OWNER = "Solomon"
DATA_DIR = "documents"
TEMP_DIR = os.path.join(tempfile.gettempdir(), "superragbot_cache_ultimate")
IMG_PATH = os.path.join(DATA_DIR, "images.jpg")
LOG_FILE = os.path.join(TEMP_DIR, "ragbot_log.txt")
KB_FILE = "custom_kb.txt"
CHUNK_SIZE = 256
CHUNK_OVERLAP = 32
ONLINE_MODE = [True]
TTS_MUTED = [False]
TTS_VOLUME = [0.85]
MODEL_PATH = r"C:\Python\Rag-ChatBot-main_1\models\all-MiniLM-L6-v2"

def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)
    if not os.path.exists(LOG_FILE): open(LOG_FILE, "w", encoding="utf-8").close()
ensure_dirs()

TTS_ENGINE = pyttsx3.init()
TTS_ENGINE.setProperty("rate", 185)
TTS_ENGINE.setProperty("volume", TTS_VOLUME[0])

def say(text):
    if not TTS_MUTED:
        try:
            TTS_ENGINE.setProperty('volume', TTS_VOLUME)
            TTS_ENGINE.say(text)
            TTS_ENGINE.runAndWait()
        except Exception: pass

def update_voice_label(label):
    if TTS_MUTED:
        label.config(text="VOICE: OFF", fg="#ffd700", bg="#d33")
    else:
        label.config(text="VOICE: ON", fg="#fff", bg="#2071de")
def mute_voice(label=None):
    TTS_MUTED = True
    if label: update_voice_label(label)
def unmute_voice(label=None):
    TTS_MUTED = False
    if label: update_voice_label(label)
def set_volume(val):
    try:
        TTS_VOLUME = float(val)
        TTS_ENGINE.setProperty("volume", TTS_VOLUME)
    except Exception: pass

def get_weather(city):
    d = {"Bangalore": "Sunny, 30°C", "London": "Rain, 17°C"}
    return d.get(city, "N/A")
def get_time(city, zone):
    try:
        tz = pytz.timezone(zone)
        dt = datetime.datetime.now(tz)
        return dt.strftime("%I:%M:%S %p"), dt.strftime("%b %d, %Y")
    except: return "N/A", "N/A"
def fetch_uk_news(count=3):
    return ["• UK Parliament debates AI", "• Energy sector braces for green transition", "• Britain's inflation dips"]
def fetch_india_news(count=3):
    return ["• ISRO unveils new satellite", "• Indian tech startups surge", "• Monsoon patterns shift"]

def hash_file(path):
    try: return hashlib.sha256(open(path, "rb").read()).hexdigest()
    except Exception: return None

def read_txt(path):
    try: return open(path, "r", encoding="utf-8").read()
    except: return ""
def read_pdf(path):
    from PyPDF2 import PdfReader
    try: return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    except: return ""
def read_docx(path):
    from docx import Document as DocxDocument
    try: return "\n".join([para.text for para in DocxDocument(path).paragraphs])
    except: return ""
def read_md(path): return read_txt(path)
def read_csv(path):
    try: return "\n".join(",".join(row) for row in csv.reader(open(path, newline='', encoding="utf-8")))
    except: return ""
def read_xlsx(path):
    try:
        wb = openpyxl.load_workbook(path, data_only=True)
        return "\n".join(",".join([str(cell) if cell else "" for cell in row])
                        for ws in wb.worksheets for row in ws.iter_rows(values_only=True))
    except: return ""
def read_image_text(path):
    try: return pytesseract.image_to_string(Image.open(path))
    except: return ""
def read_weblink(url):
    try:
        if url.startswith("http") and ONLINE_MODE[0]:
            resp = requests.get(url, timeout=8)
            soup = BeautifulSoup(resp.text, "html.parser")
            return soup.get_text(separator="\n", strip=True)
    except Exception: return ""

LOADER_MAP = {
    ".txt": read_txt, ".pdf": read_pdf, ".docx": read_docx, ".md": read_md,
    ".csv": read_csv, ".xlsx": read_xlsx, ".xls": read_xlsx,
    ".jpg": read_image_text, ".png": read_image_text, ".jpeg": read_image_text,
}

def load_documents_from_folder(folder):
    docs = []
    for ext, reader in LOADER_MAP.items():
        for fname in glob.glob(os.path.join(folder, "*" + ext)):
            content = reader(fname)
            if content and content.strip():
                docs.append({"content": content, "source": fname, "fhash": hash_file(fname)})
    links_file = os.path.join(folder, "_links.txt")
    if os.path.exists(links_file):
        with open(links_file, encoding="utf-8") as f:
            urls = [l.strip() for l in f if l.strip() and l.startswith("http")]
        for url in urls:
            content = read_weblink(url)
            if content and len(content) > 20:
                docs.append({"content": content, "source": url, "fhash": hash(url)})
    if os.path.exists(KB_FILE):
        kb = open(KB_FILE, encoding="utf-8").read()
        if kb.strip():
            docs.append({"content": kb, "source": "Solomon_KB", "fhash": hash(KB_FILE)})
    return docs

def split_docs(doc):
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return [
        {"content": chunk, "source": doc["source"], "fhash": doc["fhash"]}
        for chunk in splitter.split_text(doc["content"])
    ]

def batch_embed_texts(docs, embed_model_name):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(embed_model_name)
    all_chunks = []
    for doc in docs:
        all_chunks += split_docs(doc)
    batch_texts = [chunk['content'] for chunk in all_chunks]
    embs = model.encode(batch_texts, show_progress_bar=True, batch_size=8)
    for chunk, emb in zip(all_chunks, embs):
        chunk['embedding'] = emb.tolist() if hasattr(emb, 'tolist') else emb
    with open(os.path.join(TEMP_DIR, "embeddings_cache.json"), "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            json.dump(chunk, f)
            f.write("\n")
    return all_chunks

def build_faiss_index(chunks):
    import numpy as np
    import faiss
    if not chunks: return None,[],[]
    dim = len(chunks[0]['embedding'])
    embeddings = np.stack([np.array(chunk['embedding']) for chunk in chunks]).astype(np.float32)
    if getattr(embeddings, 'size', 0) == 0:
        return None,[],[]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, [chunk['content'] for chunk in chunks], [chunk['source'] for chunk in chunks]

def log_interaction(question, answers, sourceinfo):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        for answer, src in zip(answers, sourceinfo):
            f.write(f"Q: {question}\nSource: {src}\nA: {answer}\n----\n")

def teach_fact(text):
    with open(KB_FILE, "a", encoding="utf-8") as f:
        f.write(text.strip() + "\n")
def get_taught_facts():
    if os.path.exists(KB_FILE):
        with open(KB_FILE, "r", encoding="utf-8") as f:
            return [l.strip() for l in f if l.strip()]
    return []

@lru_cache(maxsize=256)
def cached_rag(question):
    try:
        import numpy as np
        chunks = []
        with open(os.path.join(TEMP_DIR, "embeddings_cache.json"), "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        chunks.append(json.loads(line))
                    except Exception:
                        continue
        if not chunks:
            return ["No vector database available! Upload a document then Reload."], ["N/A"]
        index, chunk_texts, chunk_sources = build_faiss_index(chunks)
        if index is None:
            return ["No valid embeddings index."], ["N/A"]
        from sentence_transformers import SentenceTransformer
        query_emb = SentenceTransformer(MODEL_PATH).encode([question])
        D, I = index.search(np.array(query_emb, dtype=np.float32), 5)
        if D is None or I is None or getattr(D,"size",0)==0 or getattr(I,"size",0)==0:
            return ["No similar results found in your knowledge base."], ["N/A"]
        # Universal numpy-tuple error resistance
        try:
            indices = I[0]
        except Exception:
            indices = []
        docs = [chunk_texts[idx] for idx in indices if isinstance(idx, (int, np.integer)) and idx < len(chunk_texts)]
        sources = [chunk_sources[idx] for idx in indices if isinstance(idx, (int, np.integer)) and idx < len(chunk_sources)]
        answers, cite_sources = [], []
        for doc, src in zip(docs, sources):
            ans = f"{doc[:512]}..."
            answers.append(ans)
            cite_sources.append(src)
        if answers:
            return answers, cite_sources
        for fact in get_taught_facts():
            if question.lower() in fact.lower():
                return [fact], ["taught"]
        return ["No answer found."], ["N/A"]
    except Exception as e:
        return [f"Diagnostics: {e}"], ["error"]

class RagTkApp(tk.Tk):
    def __init__(self):
        super().__init__()
        ensure_dirs()
        self.title("Solomon's SuperRAGBot Ultimate 🌈")
        self.configure(bg="#202842")
        self.geometry("1280x710")
        self.minsize(1100, 640)
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        sidebar = tk.Frame(self, bg="#232942", width=315)
        sidebar.grid(row=0, column=0, sticky="nsw", padx=(9,0), pady=8)
        sidebar.grid_propagate(False)
        user_frame = tk.Frame(sidebar, bg="#232942")
        user_frame.pack(fill="x", padx=4, pady=10)
        tk.Label(user_frame, text="User", fg="#78c8f9", bg="#232942", font=("Segoe UI",10,"italic")).pack(anchor='w', padx=5)
        tk.Label(user_frame, text=OWNER, font=("Segoe UI",17,"bold"), fg="#5be2fd", bg="#232942").pack(anchor="w", padx=5)
        try:
            if os.path.exists(IMG_PATH):
                img_obj = Image.open(IMG_PATH).resize((68, 68))
                img_obj = img_obj.convert("RGBA")
                self.imgtk = ImageTk.PhotoImage(img_obj)
                imglbl = tk.Label(user_frame, image=self.imgtk, bg="#232942")
                imglbl.pack(anchor='w', padx=5, pady=(7,0))
        except Exception:
            pass
        status_box = tk.LabelFrame(sidebar, text="Status", bg="#232942", fg="#4fd17f", bd=2, relief="groove")
        status_box.pack(fill="x", padx=9, pady=(8,2))
        self.online_label = tk.Label(status_box, text="ONLINE", bg="#2ff34b", fg="#091", font=("Segoe UI", 13, "bold"), width=8)
        self.online_label.pack(side="left", padx=5, pady=4)
        self.toggleOnlineBtn = tk.Button(status_box, text="Go OFFLINE", command=self.toggle_online, bg="#f0f0f0", fg="#004", font=("Segoe UI",12), width=12)
        self.toggleOnlineBtn.pack(side="right", padx=7, pady=4)
        voice_box = tk.LabelFrame(sidebar, text="Voice", bg="#232942", fg="#ff8", bd=2, relief="ridge")
        voice_box.pack(fill="x", padx=9, pady=6)
        self.voice_label = tk.Label(voice_box, text="VOICE: ON", fg="#fff", bg="#2071de", font=("Segoe UI", 12,"bold"), width=10)
        self.voice_label.pack(side="left", padx=4)
        tk.Button(voice_box, text="Mute", bg="#faa", fg="#234", font=("Segoe UI",10), command=lambda: mute_voice(self.voice_label), width=7).pack(side="left", padx=3)
        tk.Button(voice_box, text="Unmute", bg="#afa", fg="#124", font=("Segoe UI",10), command=lambda: unmute_voice(self.voice_label), width=8).pack(side="left", padx=3)
        ttk.Scale(voice_box, from_=0.1, to=1.0, orient="horizontal", length=78, value=float(TTS_VOLUME[0]), command=set_volume).pack(side='right', padx=5)
        wxbox = tk.LabelFrame(sidebar, text="Weather", fg="#66d", bg="#232942", bd=2, relief="ridge")
        wxbox.pack(fill="x", padx=9, pady=5)
        tk.Label(wxbox, text=f"🇮🇳 Bangalore: {get_weather('Bangalore')}", bg="#232942", fg="#fff", font=("Segoe UI",10)).pack(anchor='w')
        tk.Label(wxbox, text=f"🇬🇧 London: {get_weather('London')}", bg="#232942", fg="#fff", font=("Segoe UI",10)).pack(anchor='w')
        clock_box = tk.LabelFrame(sidebar, text="Date & Clocks", fg="#e60", bg="#232942", bd=2, relief="ridge")
        clock_box.pack(fill="x", padx=9, pady=5)
        bgl_time, bgl_date = get_time('Bangalore', 'Asia/Kolkata')
        lon_time, lon_date = get_time('London', 'Europe/London')
        tk.Label(clock_box, text=f"🇮🇳 IST: {bgl_time}", bg="#232942", fg="#fff", font=("Segoe UI",11)).pack(anchor='w')
        tk.Label(clock_box, text=f"Date: {bgl_date}", bg="#232942", fg="#67fd9a", font=("Segoe UI",10)).pack(anchor='w')
        tk.Label(clock_box, text=f"🇬🇧 GMT: {lon_time}", bg="#232942", fg="#fff", font=("Segoe UI",11)).pack(anchor='w')
        tk.Label(clock_box, text=f"Date: {lon_date}", bg="#232942", fg="#a7eefe", font=("Segoe UI",10)).pack(anchor='w')
        news_uk_box = tk.LabelFrame(sidebar, text="UK News", fg="#0cf", bg="#232942", bd=2, relief="ridge")
        news_uk_box.pack(fill="x", padx=9, pady=(6,3))
        for h in fetch_uk_news(3):
            tk.Label(news_uk_box, text=h, bg="#232942", fg="#ffe", wraplength=270, font=("Segoe UI",10)).pack(anchor="w", padx=7)
        news_in_box = tk.LabelFrame(sidebar, text="India News", fg="#ff8", bg="#232942", bd=2, relief="ridge")
        news_in_box.pack(fill="x", padx=9, pady=(3,5))
        for h in fetch_india_news(3):
            tk.Label(news_in_box, text=h, bg="#232942", fg="#fff", wraplength=270, font=("Segoe UI",10)).pack(anchor="w", padx=7)
        chat_outer = tk.Frame(self, bg="#dde9ff")
        chat_outer.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)
        chat_outer.grid_rowconfigure(0, weight=7)
        chat_outer.grid_rowconfigure(1, weight=1)
        chat_outer.grid_columnconfigure(0, weight=1)
        chatf = tk.LabelFrame(chat_outer, text="Chat Window", bg="#dde9ff", fg="#2071de", bd=4, relief="groove")
        chatf.grid(row=0, column=0, sticky="nsew", pady=(0,2), padx=2)
        chatf.grid_rowconfigure(0, weight=1)
        chatf.grid_columnconfigure(0, weight=1)
        self.text_area = scrolledtext.ScrolledText(chatf, height=14, width=82, font=("Segoe UI",12), bg="#edf6fb", fg="#202842", bd=4, relief="groove", highlightthickness=3)
        self.text_area.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.text_area.insert("end","👋 Welcome, Solomon! Ask about your docs/images/links, or use 'teach:' to add a fact.\n")
        self.text_area.config(state="disabled")
        bottom_frame = tk.Frame(chat_outer, bg="#dde9ff")
        bottom_frame.grid(row=1, column=0, sticky="ew")
        self.entry = tk.Entry(bottom_frame, font=("Segoe UI",13), width=30, bg="#fcfbe7")
        self.entry.pack(side="left", padx=(9,2), pady=3, ipady=4)
        self.entry.bind('<Return>', lambda e: self.ask())
        tk.Button(bottom_frame, text="ASK 🤖", font=("Segoe UI",12), bg="#009953", fg="#fff", command=self.ask, width=8).pack(side="left", padx=4)
        tk.Button(bottom_frame, text="🎤 Readout", font=("Segoe UI",10), command=self.readout_screen, bg="#009e41", fg="#fff", width=10).pack(side="left", padx=2)
        tk.Button(bottom_frame, text="Mute", font=("Segoe UI",10), command=lambda: mute_voice(self.voice_label), bg="#bbb", fg="#222", width=6).pack(side="left", padx=2)
        tk.Button(bottom_frame, text="Unmute", font=("Segoe UI",10), command=lambda: unmute_voice(self.voice_label), bg="#acf", fg="#222", width=7).pack(side="left", padx=2)
        tk.Button(bottom_frame, text="Online", command=self.toggle_online, font=("Segoe UI",10), bg="#9fd", fg="#021").pack(side="left", padx=1)
        tk.Button(bottom_frame, text="Offline", command=self.toggle_online, font=("Segoe UI",10), bg="#faa", fg="#821").pack(side="left", padx=1)
        tk.Button(bottom_frame, text="Reload", font=("Segoe UI",10), command=self.reload_index, bg="#e07b18", fg="#fff", width=7).pack(side="left", padx=1)
        tk.Button(bottom_frame, text="Export", font=("Segoe UI",10), command=self.export_log, bg="#0ebbdc", fg="#fff", width=7).pack(side="left", padx=1)
        tk.Button(bottom_frame, text="Clear", font=("Segoe UI",10), command=self.clear_screen, bg="#e64444", fg="#fff", width=7).pack(side="left", padx=2)
        self.notevar = tk.StringVar()
        tk.Label(chat_outer, textvariable=self.notevar, font=("Segoe UI",10,"bold"), fg="#22ad58", bg="#dde9ff").grid(row=2, column=0, sticky="ew", pady=2)
    def toggle_online(self):
        ONLINE_MODE[0] = not ONLINE_MODE
        color = "#2ff34b" if ONLINE_MODE else "#ed4747"
        txt = "ONLINE" if ONLINE_MODE else "OFFLINE"
        btn_txt = "Go OFFLINE" if ONLINE_MODE else "Go ONLINE"
        self.online_label.config(text=txt, bg=color, fg="#222" if ONLINE_MODE else "#fff")
        self.toggleOnlineBtn.config(text=btn_txt, bg="#f0f0f0" if ONLINE_MODE else "#ed4747")
        self.notevar.set(f"Mode: {txt}")
        self.reload_index()
    def clear_screen(self):
        self.text_area.config(state="normal")
        self.text_area.delete(1.0, "end")
        self.text_area.config(state="disabled")
        self.notevar.set("Screen cleared.")
    def readout_screen(self):
        text = self.text_area.get("1.0", "end").strip()
        if TTS_MUTED[0]:
            self.notevar.set("Voice muted.")
        else:
            say(text)
            self.notevar.set("Reading out loud...")
    def ask(self):
        q = self.entry.get().strip()
        if not q.strip(): return
        self.entry.delete(0, 'end')
        self.text_area.config(state="normal")
        self.text_area.insert("end", f"\n\n🧑💼 {OWNER}: {q}\n🤖 Bot (thinking...)\n")
        self.text_area.see(tk.END)
        self.text_area.config(state="disabled")
        threading.Thread(target=self.answer_thread, args=(q,), daemon=True).start()
    def answer_thread(self, q):
        import time
        start = time.time()
        answers, sources = cached_rag(q)
        elapsed = time.time() - start
        self.text_area.config(state="normal")
        self.text_area.delete("end-2l linestart", "end")
        self.text_area.insert("end", f"⏱️ Answered in {elapsed:.1f} seconds.\n")
        any_real = False
        for ans, src in zip(answers, sources):
            if not ans.strip(): continue
            any_real = True
            src_display = src if src else "N/A"
            self.text_area.insert("end", f"{ans}\n(Source: {src_display})\n-----------------------------\n")
            if not TTS_MUTED[0]:
                say(ans)
        if not any_real:
            self.text_area.insert("end", f"No knowledge found.\n")
        self.text_area.config(state="disabled")
        self.text_area.see(tk.END)
        log_interaction(q, answers, sources)
    def reload_index(self):
        docs = load_documents_from_folder(DATA_DIR)
        if docs:
            batch_embed_texts(docs, embed_model_name=MODEL_PATH)
        cached_rag.cache_clear()
        self.notevar.set("Knowledge base reloaded and indexed. 🚀")
    def export_log(self):
        export_dest = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="SuperRAGBot_Log.txt")
        if export_dest:
            shutil.copyfile(LOG_FILE, export_dest)
            messagebox.showinfo("Exported", f"Chat log exported to {export_dest}")

if __name__ == "__main__":
    ensure_dirs()
    cache_path = os.path.join(TEMP_DIR, "embeddings_cache.json")
    if not os.path.exists(cache_path):
        docs = load_documents_from_folder(DATA_DIR)
        if docs:
            batch_embed_texts(docs, embed_model_name=MODEL_PATH)
    RagTkApp().mainloop()
