import os, glob, threading, tempfile, time, feedparser
from functools import lru_cache
import pytesseract
import tkinter as tk
from tkinter import scrolledtext, filedialog, messagebox, ttk
from PIL import Image, ImageTk
import requests, datetime, pytz, csv, openpyxl, speech_recognition as sr, pyttsx3
from bs4 import BeautifulSoup
from langchain_community.vectorstores import Chroma
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from ollama import Client
from PyPDF2 import PdfReader
from docx import Document as DocxDocument

OWNER = "Solomon"
OLLAMA_MODEL = "phi3"
DATA_DIR = "documents"
TEMP_DIR = os.path.join(tempfile.gettempdir(), "superragbot_cache_v5")
IMG_PATH = os.path.join(DATA_DIR, "images.jpg")
MODEL_PATH = r"C:\Python\Rag-ChatBot-main_1\models\all-MiniLM-L6-v2"
WEATHER_API_KEY = "de8fe378f661d3ace867e82d2664f676"
LOG_FILE = "ragbot_log.txt"
KB_FILE = "custom_kb.txt"
HELP_TEXT = """\
💡 What can Solomon's SuperRAGBot do?
• Reads PDF, DOCX, TXT, CSV, Excel, OCR images, Markdown, web URLs (in _links.txt or Upload), APIs (text/HTML)
• Each answer shows its SOURCE: document, taught, link, or internet
• Use 'teach: [fact]' or Teach button to teach
• Voice chat: Speak, Mute/Unmute, Volume
• UK 🇬🇧 / India 🇮🇳 news, weather, time, logging, export, owner
• Select ONLINE to use web/news; OFFLINE for local answers only.
"""

ONLINE_MODE = [True]
ONLINE_LABEL = [None]
VOICE_LABEL = [None]
TTS_MUTED = [False]
TTS_VOLUME = [0.7]

def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)

def read_txt(path):
    try: return open(path, "r", encoding="utf-8").read()
    except: return ""
def read_pdf(path):
    try: return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    except: return ""
def read_docx(path):
    try: return "\n".join([para.text for para in DocxDocument(path).paragraphs])
    except: return ""
def read_md(path): return read_txt(path)
def read_csv(path):
    try:
        with open(path, newline='', encoding="utf-8") as f: return "\n".join(",".join(row) for row in csv.reader(f))
    except: return ""
def read_xlsx(path):
    try:
        wb = openpyxl.load_workbook(path, data_only=True)
        return "\n".join(",".join([str(cell) if cell else "" for cell in row]) for ws in wb.worksheets for row in ws.iter_rows(values_only=True))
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
    except: return ""
LOADER_MAP = {
    ".txt": read_txt, ".pdf": read_pdf, ".docx": read_docx, ".md": read_md,
    ".csv": read_csv, ".xlsx": read_xlsx, ".xls": read_xlsx,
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
    links_file = os.path.join(folder, "_links.txt")
    if os.path.exists(links_file):
        for url in open(links_file, encoding="utf-8"):
            url = url.strip()
            if url.startswith(web_prefixes):
                if ONLINE_MODE:
                    content = read_weblink(url)
                    if content and len(content) > 20:
                        docs.append(Document(page_content=content, metadata={"source": url}))
    if os.path.exists(KB_FILE):
        kb = open(KB_FILE, encoding="utf-8").read()
        if kb.strip():
            docs.append(Document(page_content=kb, metadata={"source": "Solomon_KB"}))
    return docs

def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=128, chunk_overlap=18)
    return [chunk for doc in docs for chunk in splitter.split_documents([doc]) if chunk.page_content.strip()]

embedding_model = HuggingFaceEmbeddings(model_name=MODEL_PATH)
ollama_client = Client()
def build_index_or_error():
    vectorstore_dir = os.path.join(TEMP_DIR, "chroma_index")
    base_docs = split_docs(load_documents_from_folder(DATA_DIR))
    if not base_docs: return None, 0
    vectordb = Chroma.from_documents(base_docs, embedding_model, persist_directory=vectorstore_dir)
    return vectordb, len(base_docs)
vectordb, chunk_count = build_index_or_error()

def get_weather(city, cc):
    try:
        url = (f"https://api.openweathermap.org/data/2.5/weather?q={city},{cc}&appid={WEATHER_API_KEY}&units=metric")
        d = requests.get(url).json()
        if d.get("cod") == 200: return f"{d['weather'][0]['description'].capitalize()}, {d['main']['temp']}°C"
    except: pass
    return "N/A"
def get_time(city, zone):
    try:
        tz = pytz.timezone(zone)
        dt = datetime.datetime.now(tz)
        return dt.strftime("%I:%M %p, %d %b"), zone
    except: return "N/A", zone
def fetch_uk_news(count=3):
    url = "https://feeds.bbci.co.uk/news/uk/rss.xml"
    try:
        if ONLINE_MODE:
            return [f"• {item.title}" for item in feedparser.parse(url).entries[:count]]
        else:
            return ["(offline mode)"]
    except: return ["(fail to load UK news)"]
def fetch_india_news(count=3):
    url = "https://feeds.bbci.co.uk/news/world/asia/india/rss.xml"
    try:
        if ONLINE_MODE:
            return [f"• {item.title}" for item in feedparser.parse(url).entries[:count]]
        else:
            return ["(offline mode)"]
    except: return ["(fail to load India news)"]

TTS_ENGINE = pyttsx3.init()
TTS_ENGINE.setProperty("rate", 185)
TTS_ENGINE.setProperty("volume", TTS_VOLUME)

def say(text):
    if not TTS_MUTED:
        try:
            TTS_ENGINE.setProperty("volume", TTS_VOLUME)
            TTS_ENGINE.say(text)
            TTS_ENGINE.runAndWait()
        except Exception as ex:
            pass

def mute_voice():
    TTS_MUTED = True
    if VOICE_LABEL: VOICE_LABEL.config(text="VOICE: OFF", fg="#ffd700", bg="#b76d6d")
def unmute_voice():
    TTS_MUTED = False
    if VOICE_LABEL: VOICE_LABEL.config(text="VOICE: ON", fg="#fff", bg="#2071de")
def set_volume(val):
    try:
        TTS_VOLUME = float(val)
        TTS_ENGINE.setProperty("volume", TTS_VOLUME)
    except: pass

def toggle_online():
    ONLINE_MODE = not ONLINE_MODE
    color = "#2ff34b" if ONLINE_MODE else "#ed4747"
    txt = "ONLINE" if ONLINE_MODE else "OFFLINE"
    if ONLINE_LABEL: ONLINE_LABEL.config(text=txt, bg=color, fg="#222")
    global vectordb, chunk_count
    vectordb, chunk_count = build_index_or_error()
    cached_rag.cache_clear()

def voice_input():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        try:
            say("Speak your question, Solomon.")
            audio = r.listen(source, timeout=8)
            text = r.recognize_google(audio)
            return text
        except: return ""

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

@lru_cache(maxsize=128)
def cached_rag(question):
    retriever = vectordb.as_retriever()
    docs = retriever.invoke(question)[:12]
    source_list = []
    answer_lines = []

    # ------ Document Search ------
    if docs:
        for doc in docs:
            source = doc.metadata.get("source", "Doc")
            prompt = f"Only give a clear answer to this question using this content. Show cited source as (document).\n\nContent:\n{doc.page_content}\n\nQuestion: {question}\nAnswer:"
            try:
                resp = ollama_client.generate(model=OLLAMA_MODEL, prompt=prompt)
                ans = resp['response'].strip()
                if ans and ans not in answer_lines:
                    answer_lines.append(ans)
                    source_list.append("document")
            except:
                continue
        if answer_lines:
            return answer_lines, source_list

    # ------ Taught/Known Facts ------
    if os.path.exists(KB_FILE):
        taughts = get_taught_facts()
        for fact in taughts:
            if question.lower() in fact.lower() or fact.lower().startswith(question.lower()):
                return [fact], ["taught"]

    # ------ Links then Internet ------
    expl_note = "No relevant answers found in your documents. Fetching from links or internet...\n"
    if ONLINE_MODE[0]:
        links_file = os.path.join(DATA_DIR, "_links.txt")
        answers = []
        sources = []
        if os.path.exists(links_file):
            for url in open(links_file, "r", encoding="utf-8"):
                url = url.strip()
                if url.startswith(web_prefixes):
                    content = read_weblink(url)
                    if content and len(content) > 20:
                        prompt = f"Use this webpage text to answer:\n\n{content}\n\nQuestion: {question}\nOnly answer using this page."
                        try:
                            resp = ollama_client.generate(model=OLLAMA_MODEL, prompt=prompt)
                            ans = resp['response'].strip()
                            answers.append(expl_note + ans if not answers else ans)
                            sources.append(url)
                        except:
                            continue
        if answers:
            return answers, sources
        web_ans, web_src = web_search_answer(question)
        return [expl_note + web_ans], ["internet"]
    return ["No relevant context found. Try uploading docs, teaching me, or toggle ONLINE."], ["N/A"]

def web_search_answer(question):
    try:
        url = f"https://api.duckduckgo.com/?q={requests.utils.quote(question)}&format=json"
        r = requests.get(url, timeout=12).json()
        abstract = r.get('AbstractText', '')
        source = r.get('AbstractURL', '') or "internet"
        if not abstract:
            return "Could not get web answer.", source
        return f"{abstract}", source
    except Exception as ex:
        return f"Internet error: {ex}", "internet"

class RagTkApp(tk.Tk):
    def __init__(self):
        super().__init__()
        ensure_dirs()
        hd_font = ("Consolas", 14)
        hd_font_sm = ("Consolas", 10)
        hd_font_lbl = ("Rockwell", 16, "bold")
        hd_font_own = ("Space Mono",11,"bold")
        self.title(f"Solomon's SuperRAGBot Ultra-Fast")
        main_bg, accent = "#212e40", "#2071de"
        border_color = "#17ba98"
        self.configure(bg=main_bg)
        self.resizable(False, False)
        sidebar = tk.Frame(self, bg=accent, width=305, bd=7, relief="ridge", highlightbackground=border_color,
                           highlightcolor=border_color, highlightthickness=5)
        sidebar.pack(side="left", fill="y")
        tk.Label(sidebar, text="RAGBot", fg="#ffe", bg=accent, font=hd_font_lbl).pack(pady=(8,2))
        try:
            img_path = IMG_PATH if os.path.exists(IMG_PATH) else IMG_PATH.replace(".jpg",".png")
            if os.path.exists(img_path):
                img_obj = Image.open(img_path).resize((95, 95))
                self.roboimg = ImageTk.PhotoImage(img_obj)
                tk.Label(sidebar, image=self.roboimg, bg=accent, bd=3, relief="solid").pack(pady=(1,4))
        except:
            tk.Label(sidebar, text="🤖", fg="#ffd700", bg=accent, font=("Arial", 29, "bold")).pack(pady=7)
        tk.Label(sidebar, text=f"OWNER: {OWNER}", fg="#ffd700", bg=accent, font=hd_font_own).pack(pady=(0,6), anchor="center")
        self.online_statusframe = tk.Frame(sidebar, bg=accent)
        self.online_statusframe.pack(pady=(3,7))
        ONLINE_LABEL[0] = tk.Label(self.online_statusframe, text="ONLINE", bg="#2ff34b", fg="#222", font=hd_font_lbl)
        ONLINE_LABEL[0].pack(side="left")
        self.toggleOnlineBtn = tk.Button(self.online_statusframe, text="Toggle", bg="#aaa", fg="#004", command=self.toggle_online, font=hd_font_sm)
        self.toggleOnlineBtn.pack(side="left", padx=10)
        tk.Label(sidebar, text=f"🇮🇳 Bangalore: " + get_weather('Bangalore','IN'), fg="#fff", bg=accent, font=hd_font_sm).pack()
        tk.Label(sidebar, text=f"🇬🇧 London: " + get_weather('London','GB'), fg="#fff", bg=accent, font=hd_font_sm).pack()
        t_bgl = get_time('Bangalore', 'Asia/Kolkata')
        t_lon = get_time('London', 'Europe/London')
        tk.Label(sidebar, text=f"IST: {t_bgl}", fg="#fff", bg=accent, font=hd_font_sm).pack()
        tk.Label(sidebar, text=f"GMT: {t_lon}", fg="#fff", bg=accent, font=hd_font_sm).pack()
        tk.Label(sidebar, text="🇬🇧 UK News:", bg=accent, fg="#0ff", font=hd_font_own).pack()
        for h in fetch_uk_news(3):
            tk.Label(sidebar, text=h, bg=accent, fg="#ffe", wraplength=250, font=hd_font_sm).pack(anchor="w", padx=7)
        tk.Label(sidebar, text="🇮🇳 India News:", bg=accent, fg="#ff8", font=hd_font_own).pack()
        for h in fetch_india_news(3):
            tk.Label(sidebar, text=h, bg=accent, fg="#fff", wraplength=250, font=hd_font_sm).pack(anchor="w", padx=7)
        voicebar = tk.Frame(sidebar, bg=accent)
        voicebar.pack(pady=13)
        VOICE_LABEL = tk.Label(voicebar, text="VOICE: ON", fg="#fff", bg="#2071de", font=hd_font_own)
        VOICE_LABEL.pack(side="left", padx=2)
        tk.Button(voicebar, text="Mute", width=6, bg="#faa", fg="#234", font=hd_font_sm, command=mute_voice).pack(side="left")
        tk.Button(voicebar, text="Unmute", width=7, bg="#afa", fg="#124", font=hd_font_sm, command=unmute_voice).pack(side="left")
        vol_lab = tk.Label(voicebar, text="Vol", bg=accent, fg='#ffe', font=hd_font_sm)
        vol_lab.pack(side="left")
        ttk.Scale(voicebar, from_=0.1, to=1.0, orient="horizontal", length=72, value=float(TTS_VOLUME[0]), command=set_volume).pack(side="left")
        tk.Label(sidebar, text="HELP:", bg=accent, fg="#ff0", font=hd_font_own).pack(pady=(8,0))
        tk.Label(sidebar, text=HELP_TEXT, bg=accent, fg="#fff", font=("Consolas",9), wraplength=245, justify='left').pack(pady=(0,5), anchor="w", padx=7)
        chatf = tk.Frame(self, bg=main_bg, bd=3, relief="solid", highlightbackground=border_color, highlightcolor=border_color, highlightthickness=4)
        chatf.pack(side="left", fill="both", expand=True)
        self.text_area = scrolledtext.ScrolledText(chatf, height=20, width=90, font=hd_font, bg="#e3f6fd", fg="#072140", bd=4, relief="groove", insertbackground=accent, highlightthickness=3)
        self.text_area.pack(padx=7, pady=8)
        self.text_area.insert("end", f"👋 Welcome, {OWNER}! Ask about your docs/images/links, or use 'teach:' to add a fact.\n")
        self.text_area.config(state="disabled")
        inp_frame = tk.Frame(chatf, bg=main_bg)
        inp_frame.pack(pady=4)
        self.entry = tk.Entry(inp_frame, font=hd_font, width=38, bg="#fcfbe7", relief="groove")
        self.entry.pack(side="left", padx=(10,2))
        self.entry.bind('<Return>', lambda e: self.ask())
        tk.Button(inp_frame, text="ASK 🤖", font=hd_font, bg=accent, fg="#fff", cursor="hand2",command=self.ask,width=11,bd=0).pack(side="left", padx=7)
        tk.Button(inp_frame, text="🎤 Speak", font=hd_font_sm, command=self.ask_voice, bg="#f6ba04", fg="#112244", bd=0, width=8).pack(side="left", padx=5)
        tk.Button(inp_frame, text="Upload", font=hd_font_sm, bg="#36a73c", fg="#fff",command=self.upload_file,width=8,bd=0).pack(side="left", padx=1)
        tk.Button(inp_frame, text="Reload", font=hd_font_sm, bg="#e07b18", fg="#fff",command=self.reload_index,width=8,bd=0).pack(side="left")
        tk.Button(inp_frame, text="Export", font=hd_font_sm, bg="#0ebbdc", fg="#fff",command=self.export_log,width=8,bd=0).pack(side="left", padx=3)
        tk.Button(inp_frame, text="Clear Screen", font=hd_font_sm, bg="#e64444", fg="#fff", command=self.clear_screen,width=13,bd=0).pack(side="left", padx=3)
        tk.Button(inp_frame, text="Read Out Loud", font=hd_font_sm, bg="#009e41", fg="#fff", command=self.readout_screen,width=13,bd=0).pack(side="left", padx=3)
        tk.Button(inp_frame, text="Teach", font=hd_font_sm, bg="#8867d1", fg="#fff", command=self.teach_lesson,width=8,bd=0).pack(side="left", padx=3)
        tk.Button(inp_frame, text="Show Taught", font=hd_font_sm, bg="#209ee0", fg="#fff", command=self.show_taught,width=11,bd=0).pack(side="left", padx=3)
        self.notevar = tk.StringVar()
        tk.Label(chatf, textvariable=self.notevar, font=hd_font_sm, fg="#1e7d2a", bg=main_bg).pack(anchor="w", padx=8)
    def clear_screen(self):
        self.text_area.config(state="normal")
        self.text_area.delete(1.0, "end")
        self.text_area.config(state="disabled")
        self.notevar.set("Screen cleared.")
    def readout_screen(self):
        text = self.text_area.get("1.0", "end").strip()
        if not TTS_MUTED[0]:
            say(text)
            self.notevar.set("Reading screen out loud...")
        else:
            self.notevar.set("Unmute the voice first!")
    def teach_lesson(self):
        teachwin = tk.Toplevel(self)
        teachwin.title("Teach the Bot")
        teachwin.geometry("410x150")
        teachwin.configure(bg="#dde6ff")
        tk.Label(teachwin, text="Type something you want me to learn:", font=("Consolas", 13), bg="#dde6ff").pack(pady=4)
        teachentry = tk.Entry(teachwin, font=("Consolas", 12), width=45)
        teachentry.pack(pady=6)
        statuslabel = tk.Label(teachwin, text="", font=("Consolas", 10), bg="#dde6ff", fg="#cc0000")
        statuslabel.pack()
        def threaded_teach():
            lesson = teachentry.get().strip()
            if lesson:
                teach_fact(lesson)
                statuslabel.config(text="Taught! Reloading knowledge base...")
                threading.Thread(target=self.reload_index, daemon=True).start()
                self.notevar.set(f"Taught: '{lesson}'")
                teachwin.after(700, teachwin.destroy)
            else:
                statuslabel.config(text="Please enter a lesson or fact.")
        tk.Button(teachwin, text="Teach!", font=("Consolas", 12, "bold"), bg="#8867d1", fg="#fff", command=threaded_teach).pack(pady=4)
    def show_taught(self):
        taughts = get_taught_facts()
        if not taughts:
            messagebox.showinfo("Taught Facts", "No facts taught yet.")
        else:
            messagebox.showinfo("Taught Facts", "Knowledge taught:\n\n" + "\n".join(taughts))
    def toggle_online(self):
        toggle_online()
        self.reload_index()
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
        start = time.time()
        answers, sources = cached_rag(q)
        elapsed = time.time() - start
        self.text_area.config(state="normal")
        self.text_area.delete("end-2l linestart", "end")
        self.text_area.insert("end", f"⏱️ Answered in {elapsed:.1f} seconds.\n")
        for ans, src in zip(answers, sources):
            self.text_area.insert("end", f"{ans}\n(Source: {src})\n-----------------------------\n")
            if not TTS_MUTED[0]:
                say(ans)
        self.text_area.config(state="disabled")
        self.text_area.see(tk.END)
        log_interaction(q, answers, sources)
    def ask_voice(self):
        self.notevar.set("Listening for your question, Solomon...")
        q = voice_input()
        self.notevar.set(f"You said: {q}")
        if q: self.entry.insert(0, q)
    def reload_index(self):
        global vectordb, chunk_count
        vectordb, chunk_count = build_index_or_error()
        cached_rag.cache_clear()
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
                with open(dest, "wb") as f:
                    f.write(open(uploaded, "rb").read())
            else:
                with open(dest, "w", encoding="utf-8") as f:
                    f.write(content)
            self.notevar.set(f"{fname} uploaded. Reindexing...")
        self.reload_index()
    def export_log(self):
        import shutil
        export_dest = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="Solomon_RAGBot_Log.txt")
        if export_dest:
            shutil.copyfile(LOG_FILE, export_dest)
            messagebox.showinfo("Exported", f"Chat log exported to {export_dest}")

if __name__ == "__main__":
    ensure_dirs()
    RagTkApp().mainloop()
