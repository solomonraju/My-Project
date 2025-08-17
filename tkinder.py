import os, glob, threading, datetime, pytz, csv, openpyxl, requests, time, re
from PIL import Image, ImageTk
from bs4 import BeautifulSoup
import tkinter as tk
from tkinter import scrolledtext, ttk
import pyttsx3

OWNER = "Solomon"
DATA_DIR = "documents"
IMG_PATH = r"C:\Python\Rag-ChatBot-main_1\venv\documents\images.jpg"
UK_FLAG = r"C:\Python\Rag-ChatBot-main_1\venv\documents\uk.png"
INDIA_FLAG = r"C:\Python\Rag-ChatBot-main_1\venv\documents\india.jpg"
LINKS_FILE = os.path.join(DATA_DIR, "_links.txt")
ONLINE_MODE = [True]
TTS_MUTED = [False]

def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
ensure_dirs()

def get_weather_icon_desc(city):
    city_l = city.lower()
    if "london" in city_l:
        return "🌥️", "Partly Cloudy, 21°C"
    if "bangalore" in city_l:
        return "⛅", "Clouds & Sun, 27°C"
    if "delhi" in city_l:
        return "🌫️", "Foggy, 24°C"
    if "mumbai" in city_l:
        return "🌧️", "Showers, 29°C"
    return "☀️", "Sunny, 30°C"

def get_time(city, zone):
    try:
        tz = pytz.timezone(zone)
        dt = datetime.datetime.now(tz)
        return dt.strftime("%I:%M %p, %b %d")
    except Exception:
        return "N/A"

def fetch_uk_news(count=3):
    return [
        "UK: AI adoption accelerates digital innovation in the government sector.",
        "London sees a surge in startup investments despite global uncertainties.",
        "Healthcare reforms promise faster and fairer NHS access nationwide."
    ][:count]

def fetch_india_news(count=3):
    return [
        "India: ISRO's spacecraft achieves major scientific milestone.",
        "Investors flock to India's rapidly growing FinTech scene.",
        "Monsoon brings both relief and urban challenges to megacities."
    ][:count]

def load_sidebar_image(path, siz=(48,32), fallback='#6a6a9d'):
    try:
        if os.path.exists(path):
            img = Image.open(path).resize(siz)
            return ImageTk.PhotoImage(img)
    except Exception:
        pass
    col = fallback if isinstance(fallback, str) else "#ababab"
    img = Image.new('RGB', siz, col)
    return ImageTk.PhotoImage(img)

def load_avatar_image(path):
    try:
        if os.path.exists(path):
            img = Image.open(path).resize((72,72))
            return ImageTk.PhotoImage(img)
    except Exception:
        pass
    img = Image.new('RGB', (72,72), '#3a3a3a')
    return ImageTk.PhotoImage(img)

def split_paragraphs(text):
    sentences = re.split(r'(?<=[.!?]) +', text.replace('\n', ' '))
    paras, para, wc = [], [], 0
    for s in sentences:
        s = s.strip()
        if not s or len(re.findall(r"\w+", s)) < 5: continue
        para.append(s)
        wc += len(s.split())
        if len(para) >= 2 or wc >= 40:
            chunk = " ".join(para)
            if len(chunk.split()) >= 8:  # even smaller chunks are now accepted
                paras.append(chunk)
            para, wc = [], 0
    if para and len(" ".join(para).split()) >= 5:
        paras.append(" ".join(para))
    return paras

def summarize_text(paragraph, query, maxlen=36):
    if isinstance(paragraph, tuple): paragraph = paragraph[0]
    words = paragraph.strip().split()
    if len(words) <= maxlen:
        return paragraph
    query_tokens = set(re.findall(r"\w+", query.lower()))
    block = []
    for i in range(max(1, len(words) - maxlen)):
        chunk = words[i:i + maxlen]
        if any(q in " ".join(chunk).lower() for q in query_tokens):
            block = chunk
            break
    if not block:
        block = words[:maxlen]
    return " ".join(block) + "."

def is_semantically_relevant(paragraph, query):
    para_l = paragraph.lower()
    qwords = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    matches = [w for w in qwords if w in para_l]
    return len(matches) >= 1 and len(paragraph.split()) >= 8  # relaxed!

def ai_refine(text):
    if isinstance(text, tuple): text = text[0]
    if not text: return None
    summary = text.strip()
    summary = re.sub(r'\s+', ' ', summary)
    summary = summary.replace(" is ", " is best described as ").replace(" are ", " typically represent ")
    if len(summary.split('.')) > 1:
        summary = max([s.strip() for s in summary.split('.') if len(s.strip()) > 10], default=summary, key=len)
    return summary.capitalize()

def extract_doc_answers(query):
    results = []
    for ext in [".txt", ".pdf", ".docx", ".md", ".csv", ".xlsx", ".xls"]:
        for fname in glob.glob(os.path.join(DATA_DIR, "*" + ext)):
            try:
                content = ""
                if ext in [".txt", ".md"]:
                    content = open(fname, encoding="utf-8").read()
                elif ext == ".pdf":
                    from PyPDF2 import PdfReader
                    content = "\n".join(page.extract_text() or "" for page in PdfReader(fname).pages)
                elif ext == ".docx":
                    from docx import Document as DocxDocument
                    content = "\n".join(para.text for para in DocxDocument(fname).paragraphs)
                elif ext == ".csv":
                    content = "\n".join(",".join(row) for row in csv.reader(open(fname, encoding="utf-8")))
                elif ext in [".xlsx", ".xls"]:
                    wb = openpyxl.load_workbook(fname, data_only=True)
                    content = "\n".join(",".join([str(cell) if cell else "" for cell in row])
                                      for ws in wb.worksheets for row in ws.iter_rows(values_only=True))
                for para in split_paragraphs(content):
                    if is_semantically_relevant(para, query):
                        results.append((para, f"(Source: documents/{os.path.basename(fname)})"))
            except Exception:
                continue
    return results

def extract_link_answers(query, offline):
    results = []
    if offline or not os.path.exists(LINKS_FILE): return []
    with open(LINKS_FILE, encoding="utf-8") as f:
        for url in f:
            url = url.strip()
            if not url or not url.startswith("http"):
                continue
            try:
                r = requests.get(url, timeout=8)
                soup = BeautifulSoup(r.text, "html.parser")
                text = soup.get_text(separator="\n", strip=True)
                for para in split_paragraphs(text):
                    if is_semantically_relevant(para, query):
                        results.append((para, "(Source: _Links.txt)"))
            except Exception:
                continue
    return results

def extract_web_answers(query, offline):
    if offline: return []
    results = []
    # Wikipedia first!
    try:
        topic = '_'.join(query.split()[:2]).capitalize()
        r = requests.get(f"https://en.wikipedia.org/wiki/{topic}", timeout=8)
        soup = BeautifulSoup(r.text, "html.parser")
        text = ' '.join(para.get_text(strip=True) for para in soup.find_all("p"))
        for para in split_paragraphs(text):
            if is_semantically_relevant(para, query):
                results.append((para, "(Source: wikipedia.org)"))
    except Exception: pass
    # DuckDuckGo fallback
    if not results:
        try:
            r = requests.get(f"https://duckduckgo.com/html/?q={query}", headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.find_all("a", class_="result__a"):
                href = a["href"]
                page = requests.get(href, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
                psoup = BeautifulSoup(page.text, "html.parser")
                blob = psoup.get_text(separator="\n", strip=True)
                for para in split_paragraphs(blob):
                    if is_semantically_relevant(para, query):
                        results.append((para, "(Source: internet)"))
                if results:
                    break
        except Exception: pass
    return results

TTS_ENGINE = pyttsx3.init()
TTS_ENGINE.setProperty("rate", 185)
TTS_ENGINE.setProperty("volume", 0.85)
def say(text):
    global TTS_MUTED, TTS_ENGINE
    try:
        if not TTS_MUTED[0] and TTS_ENGINE:
            TTS_ENGINE.setProperty('volume', 0.85)
            TTS_ENGINE.say(text)
            TTS_ENGINE.runAndWait()
    except Exception as e:
        print("Voice engine failed:", e)
        TTS_MUTED = True

class RagTkApp(tk.Tk):
    def __init__(self):
        super().__init__()
        main_bg = "#191932"
        headline_uk = "#0ad1de"
        headline_in = "#ffaa47"
        uk_border = "#28e7e7"
        in_border = "#ffa34c"
        pfp_border = "#c547ee"
        shine = ("#feb4e8", "#6ef2fa", "#ffd779", "#fbc3c3")
        self.title("RAgBOT: Superintelligent Document Agent")
        self.configure(bg=main_bg)
        self.geometry("1240x765")
        self.minsize(965, 720)
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        sidebar = tk.Frame(self, bg=main_bg, width=370)
        sidebar.grid(row=0, column=0, sticky="nsw", padx=(12,0), pady=12)
        sidebar.grid_propagate(False)
        userf = tk.Frame(sidebar, bg=main_bg)
        userf.pack(fill="x", padx=8, pady=(6,14))
        pfpimg = load_avatar_image(IMG_PATH)
        pfpl = tk.Label(userf, image=pfpimg, bg=main_bg, bd=3, relief="solid", highlightbackground=pfp_border, highlightcolor=pfp_border, highlightthickness=3)
        pfpl.pack(side="left", padx=(0,12), pady=4)
        self.pfpimg = pfpimg
        tk.Label(userf, text="Solomon", font=("Segoe UI",16,"bold"), fg="#ffe5ff", bg=main_bg).pack(anchor="w", padx=5)
        ukfimg = load_sidebar_image(UK_FLAG, siz=(62,38), fallback='#2abdbd')
        ukb = tk.Frame(sidebar, bg="#19243c", highlightbackground=uk_border, highlightcolor=uk_border, highlightthickness=3, bd=0)
        ukb.pack(fill="x", padx=7, pady=(8,8))
        tk.Label(ukb, image=ukfimg, bg="#19243c").pack(side="left", padx=6, pady=9)
        self.ukfimg = ukfimg
        ukt = tk.Frame(ukb, bg="#1f3350")
        ukt.pack(side="left", fill="both", expand=True, padx=(7,2), pady=(8,4))
        tk.Label(ukt, text="UK News", fg=headline_uk, bg="#1f3350", font=("Segoe UI",14,"bold")).pack(anchor="w")
        tk.Label(ukt, text="Headlines", fg="#c0eff2", bg="#1f3350", font=("Segoe UI",11)).pack(anchor="w")
        for h in fetch_uk_news(3):
            tk.Label(ukt, text="• " + h, bg="#1f3350", fg="#74f6fe", font=("Segoe UI",10,"italic"), wraplength=227, justify="left").pack(anchor='w', pady=1)
        icon_uk, weather_uk = get_weather_icon_desc('London')
        uk_weather = tk.Frame(ukt, bg="#102236")
        uk_weather.pack(anchor='w', fill='x', padx=0, pady=(6,2))
        tk.Label(uk_weather, text=icon_uk, font=("Segoe UI Emoji", 19), bg="#102236", fg="#c0eff2").pack(side="left", padx=0)
        tk.Label(uk_weather, text=weather_uk, font=("Segoe UI", 11, "italic"), bg="#102236", fg="#f1f6fe").pack(side="left", padx=(7, 0))
        infimg = load_sidebar_image(INDIA_FLAG, siz=(62,38), fallback='#fdcc60')
        inb = tk.Frame(sidebar, bg="#28235e", highlightbackground=in_border, highlightcolor=in_border, highlightthickness=3, bd=0)
        inb.pack(fill="x", padx=7, pady=(8,8))
        tk.Label(inb, image=infimg, bg="#28235e").pack(side="left", padx=6, pady=8)
        self.infimg = infimg
        int = tk.Frame(inb, bg="#442a28")
        int.pack(side="left", fill="both", expand=True, padx=(7,2), pady=(8,4))
        tk.Label(int, text="India News", fg=headline_in, bg="#442a28", font=("Segoe UI",14,"bold")).pack(anchor="w")
        tk.Label(int, text="Headlines", fg="#ffe9bb", bg="#442a28", font=("Segoe UI",11)).pack(anchor="w")
        for h in fetch_india_news(3):
            tk.Label(int, text="• " + h, bg="#442a28", fg="#ffbc6a", font=("Segoe UI",10,"italic"), wraplength=227, justify="left").pack(anchor='w', pady=1)
        icon_in, weather_in = get_weather_icon_desc('Bangalore')
        in_weather = tk.Frame(int, bg="#34342d")
        in_weather.pack(anchor='w', fill='x', padx=0, pady=(6,2))
        tk.Label(in_weather, text=icon_in, font=("Segoe UI Emoji", 19), bg="#34342d", fg="#ffe9bb").pack(side="left", padx=0)
        tk.Label(in_weather, text=weather_in, font=("Segoe UI", 11, "italic"), bg="#34342d", fg="#ffe9bb").pack(side="left", padx=(7, 0))
        tz_box = tk.LabelFrame(sidebar, text="Timezone", bg="#192930", fg="#0af", bd=3, relief="ridge",
                              highlightbackground="#42f4f8", highlightcolor="#42f4f8", highlightthickness=3)
        tz_box.pack(fill="x", padx=15, pady=(4,2))
        t_uk = get_time('London', 'Europe/London')
        t_in = get_time('Bangalore', 'Asia/Kolkata')
        tk.Label(tz_box, text=f"🇬🇧 London: {t_uk}", bg="#192930", fg="#bef", font=("Segoe UI",11)).pack(anchor='w', padx=9)
        tk.Label(tz_box, text=f"🇮🇳 Bangalore: {t_in}", bg="#192930", fg="#ffeec2", font=("Segoe UI",11)).pack(anchor='w', padx=9)
        date_box = tk.LabelFrame(sidebar, text="Date", bg="#222c30", fg="#fc7", bd=3, relief="ridge",
                                highlightbackground="#fc7", highlightcolor="#fc7", highlightthickness=3)
        date_box.pack(fill="x", padx=15, pady=(4,14))
        today = datetime.datetime.now().strftime("%A, %d %B %Y")
        tk.Label(date_box, text=today, bg="#222c30", fg="#fff5c1", font=("Segoe UI",13,"bold")).pack(anchor='center', pady=7)
        status_box = tk.LabelFrame(sidebar, text="Status", bg="#321e50", fg="#42f4f8", bd=2, relief="groove",
                                  highlightbackground=shine[0], highlightcolor=shine[1], highlightthickness=3)
        status_box.pack(fill="x", padx=22, pady=(10, 8))
        self.online_label = tk.Label(status_box, text="ONLINE", bg="#28ffa8", fg="#112", font=("Segoe UI", 13, "bold"), width=9)
        self.online_label.pack(side="left", padx=7, pady=6)
        self.toggleOnlineBtn = tk.Button(status_box, text="Go OFFLINE", command=self.toggle_online, bg="#7af5ff", fg="#004", font=("Segoe UI",12), width=12)
        self.toggleOnlineBtn.pack(side="right", padx=9)
        chat_outer = tk.Frame(self, bg="#dde9ff")
        chat_outer.grid(row=0, column=1, sticky="nsew", padx=8, pady=12)
        chat_outer.grid_rowconfigure(0, weight=7)
        chat_outer.grid_rowconfigure(1, weight=1)
        chat_outer.grid_columnconfigure(0, weight=1)
        chatf = tk.LabelFrame(chat_outer, text="RAgBOT Chat", bg="#dde9ff", fg="#2071de", bd=4, relief="groove")
        chatf.grid(row=0, column=0, sticky="nsew", pady=(0,2), padx=2)
        chatf.grid_rowconfigure(0, weight=1)
        chatf.grid_columnconfigure(0, weight=1)
        self.text_area = scrolledtext.ScrolledText(
            chatf, height=16, width=80,
            font=("Segoe UI",12), bg="#f2fbfa", fg="#242860", bd=4,
            relief="groove", highlightthickness=2)
        self.text_area.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.text_area.insert("end", "👋 Welcome, Solomon! Ask a question about your documents, links, or anything!\n")
        self.text_area.config(state="disabled")
        bottom_frame = tk.Frame(chat_outer, bg="#dde9ff")
        bottom_frame.grid(row=1, column=0, sticky="ew")
        self.entry = tk.Entry(bottom_frame, font=("Segoe UI",13), width=35, bg="#fcfbe7")
        self.entry.pack(side="left", padx=(8,2), pady=3, ipady=4)
        self.entry.bind('<Return>', lambda e: self.ask())
        tk.Button(bottom_frame, text="ASK 🤖", font=("Segoe UI",12), bg="#009953", fg="#fff", command=self.ask, width=9).pack(side="left", padx=4)
        tk.Button(bottom_frame, text="Clear", font=("Segoe UI",10), command=self.clear_screen, bg="#e64444", fg="#fff", width=7).pack(side="left", padx=2)
        self.notevar = tk.StringVar()
        tk.Label(chat_outer, textvariable=self.notevar, font=("Segoe UI",10,"bold"), fg="#227EE2", bg="#dde9ff").grid(row=2, column=0, sticky="ew", pady=1)
        self.voice_label = tk.Label(status_box, text="VOICE: ON", fg="#fff", bg="#2071de", font=("Segoe UI", 12, "bold"), width=12)
        self.voice_label.pack(side="left", padx=3)
        tk.Button(status_box, text="Mute", bg="#faa", fg="#234", font=("Segoe UI",10), command=self.mute_voice, width=7).pack(side="left", padx=2)
        tk.Button(status_box, text="Unmute", bg="#afa", fg="#124", font=("Segoe UI",10), command=self.unmute_voice, width=8).pack(side="left", padx=2)
    def mute_voice(self):
        global TTS_MUTED
        TTS_MUTED[0] = True
        self.voice_label.config(text="VOICE: OFF", fg="#ffd700", bg="#d33")
    def unmute_voice(self):
        global TTS_MUTED
        TTS_MUTED = False
        self.voice_label.config(text="VOICE: ON", fg="#fff", bg="#2071de")
    def say_main(self, text):
        self.after(1, lambda: say(text))
    def toggle_online(self):
        ONLINE_MODE = not ONLINE_MODE
        if ONLINE_MODE:
            self.online_label.config(text="ONLINE", bg="#28ffa8", fg="#112")
            self.toggleOnlineBtn.config(text="Go OFFLINE", bg="#7af5ff", fg="#004")
            self.notevar.set("Mode: ONLINE (Web/links enabled)")
        else:
            self.online_label.config(text="OFFLINE", bg="#ff4e7d", fg="#fff")
            self.toggleOnlineBtn.config(text="Go ONLINE", bg="#ff4e7d", fg="#fff")
            self.notevar.set("Mode: OFFLINE (docs only)")
    def clear_screen(self):
        self.text_area.config(state="normal")
        self.text_area.delete(1.0, "end")
        self.text_area.config(state="disabled")
        self.notevar.set("Screen cleared.")
    def ask(self):
        q = self.entry.get().strip()
        if not q.strip(): return
        offline = not ONLINE_MODE[0]
        self.entry.delete(0, 'end')
        self.text_area.config(state="normal")
        self.text_area.insert("end", f"\n\n🧑💼 {OWNER}: {q}\n")
        self.text_area.config(state="disabled")
        threading.Thread(target=self.answer, args=(q, offline), daemon=True).start()
    def answer(self, q, offline):
        self.notevar.set("🤖 Searching for relevant knowledge...")
        start = time.time()
        doc_ans = extract_doc_answers(q)
        link_ans = extract_link_answers(q, offline)
        web_ans = extract_web_answers(q, offline)
        results = []
        # Multi-match, up to 3 per category!
        for candidate_set in (doc_ans, link_ans, web_ans):
            for para_src in candidate_set[:3]:
                para, src = para_src
                summary = ai_refine(summarize_text(para, q))
                results.append((summary, src))
        elapsed = time.time() - start
        self.text_area.config(state="normal")
        self.text_area.insert("end", f"⏱️ Answered in {elapsed:.2f} seconds.\n")
        spoken = False
        for summary, src in results:
            if summary:
                lines = [l.strip()+"." for l in summary.split('.') if l.strip()]
                if len(lines) > 2: summary = ' '.join(lines[:2])
                self.text_area.insert("end", f"{summary}\n{src}\n\n")
                if not spoken and not TTS_MUTED[0] and TTS_ENGINE:
                    try:
                        self.say_main(summary)
                        spoken = True
                    except Exception:
                        self.text_area.insert("end", "(Voice output error, fallback to text only.)\n")
        if not results:
            self.text_area.insert("end", "(No relevant content found.)\n")
        else:
            self.text_area.insert("end", "If you'd like more information, just type 'more' followed by the topic!\n")
        self.text_area.config(state="disabled")
        self.notevar.set("Done.")

if __name__ == "__main__":
    RagTkApp().mainloop()
