"""Notebook Studio - a NotebookLM-style, source-grounded AI notebook built with Streamlit.

Mirrors NotebookLM's 3-panel layout:  Sources | Chat (with citations) | Studio
Studio outputs: Reports (briefing / study guide / FAQ / blog), Flashcards, Quiz,
Mind map, Audio Overview (two-host podcast), Notes.
LLM providers: Gemini (google-genai) or Groq. Retrieval: TF-IDF over chunks.
"""
import asyncio
import io
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import requests
import streamlit as st
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Notebook Studio", page_icon="📓", layout="wide")

# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------
def new_nb():
    return {"sources": [], "chat": [], "notes": [], "artifacts": {}, "next_id": 1}


if "nbs" not in st.session_state:
    st.session_state.nbs = {"My notebook": new_nb()}
    st.session_state.current = "My notebook"

LANG_CODE = {"English": "en", "Roman Urdu": "en", "Urdu": "ur"}
MODELS = {
    "Gemini": ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro"],
    "Groq": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
}
CHAR_LIMIT = {"Gemini": 120_000, "Groq": 18_000}  # corpus size sent for studio outputs


def nb():
    return st.session_state.nbs[st.session_state.current]


def export_nb():
    d = dict(nb())
    d["artifacts"] = {k: v for k, v in nb()["artifacts"].items() if k not in ("audio", "video")}
    return json.dumps(d)


# --------------------------------------------------------------------------
# LLM layer
# --------------------------------------------------------------------------
def get_key(provider):
    name = "GEMINI_API_KEY" if provider == "Gemini" else "GROQ_API_KEY"
    typed = st.session_state.get("key_" + provider, "")
    if typed:
        return typed
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name, "")


def llm(prompt, system="", json_mode=False):
    provider, model = st.session_state.provider, st.session_state.model
    key = get_key(provider)
    if not key:
        raise RuntimeError(f"Add your {provider} API key in the sidebar.")
    if provider == "Gemini":
        from google import genai
        from google.genai import types

        cfg = {"temperature": 0.3}
        if system:
            cfg["system_instruction"] = system
        if json_mode:
            cfg["response_mime_type"] = "application/json"
        r = genai.Client(api_key=key).models.generate_content(
            model=model, contents=prompt, config=types.GenerateContentConfig(**cfg)
        )
        return r.text or ""
    from groq import Groq

    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    r = Groq(api_key=key).chat.completions.create(
        model=model,
        temperature=0.3,
        messages=[{"role": "system", "content": system or "You are a helpful assistant."},
                  {"role": "user", "content": prompt}],
        **kwargs,
    )
    return r.choices[0].message.content


def llm_json(prompt, system=""):
    raw = llm(prompt + "\n\nReturn ONLY a valid JSON object. No markdown fences.", system, json_mode=True)
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    return json.loads(raw)


# --------------------------------------------------------------------------
# Source ingestion
# --------------------------------------------------------------------------
def read_pdf(f):
    from pypdf import PdfReader

    return "\n".join((p.extract_text() or "") for p in PdfReader(f).pages)


def read_docx(f):
    import docx

    return "\n".join(p.text for p in docx.Document(f).paragraphs)


def read_url(url):
    r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        t.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    return title, re.sub(r"\n{3,}", "\n\n", soup.get_text("\n"))


def read_youtube(url):
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", url)
    if not m:
        raise ValueError("Could not find a YouTube video id in that link.")
    from youtube_transcript_api import YouTubeTranscriptApi

    vid = m.group(1)
    try:
        items = YouTubeTranscriptApi().fetch(vid)
        text = " ".join(getattr(i, "text", None) or i["text"] for i in items)
    except AttributeError:
        text = " ".join(i["text"] for i in YouTubeTranscriptApi.get_transcript(vid))
    return f"YouTube {vid}", text


def transcribe_media(f, is_video):
    """Transcribe an uploaded audio/video file with Gemini (needs a Gemini key)."""
    key = get_key("Gemini")
    if not key:
        raise RuntimeError("Audio/video sources need a Gemini API key (add it in the sidebar).")
    from google import genai

    client = genai.Client(api_key=key)
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(f.name).suffix) as t:
        t.write(f.getvalue())
        tmp = t.name
    try:
        up = client.files.upload(file=tmp)
        for _ in range(90):
            if up.state.name != "PROCESSING":
                break
            time.sleep(2)
            up = client.files.get(name=up.name)
        if up.state.name != "ACTIVE":
            raise RuntimeError("Gemini could not process this file.")
        ask = ("Transcribe all speech in this file accurately, in the original language. "
               + ("Also add short [bracketed notes] for important on-screen text or visuals. " if is_video else "")
               + "Return only the transcript.")
        r = client.models.generate_content(model="gemini-2.5-flash", contents=[up, ask])
        return r.text or ""
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


AUDIO_EXT = ["mp3", "wav", "m4a", "ogg", "flac", "aac"]
VIDEO_EXT = ["mp4", "mov", "webm", "mkv", "avi"]


def add_source(name, kind, text):
    text = (text or "").strip()
    if len(text) < 20:
        st.warning(f"'{name}' has no readable text.")
        return
    n = nb()
    n["sources"].append({"id": n["next_id"], "name": name, "kind": kind, "text": text, "on": True})
    n["next_id"] += 1


# --------------------------------------------------------------------------
# Retrieval (RAG with citations)
# --------------------------------------------------------------------------
def chunk(text, size=1200, overlap=200):
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out


def active_sources():
    return [s for s in nb()["sources"] if s["on"]]


def corpus(limit=None):
    limit = limit or CHAR_LIMIT[st.session_state.provider]
    srcs = active_sources()
    if not srcs:
        return ""
    per = max(2000, limit // len(srcs))
    return "\n\n".join(f"### SOURCE: {s['name']}\n{s['text'][:per]}" for s in srcs)


def retrieve(query, k=6):
    chunks = []
    for s in active_sources():
        for c in chunk(s["text"]):
            chunks.append((s["name"], c))
    if not chunks:
        return []
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        m = vec.fit_transform([c for _, c in chunks] + [query])
    except ValueError:
        return chunks[:k]
    sims = cosine_similarity(m[-1], m[:-1]).ravel()
    top = sims.argsort()[::-1][:k]
    return [chunks[i] for i in top]


def answer(question):
    hits = retrieve(question)
    ctx = "\n\n".join(f"[{i + 1}] (from {n})\n{c}" for i, (n, c) in enumerate(hits))
    mode = st.session_state.chat_mode
    style = {
        "Default": "Answer clearly and helpfully.",
        "Learning Guide": "Act as a patient tutor: explain simply, then ask one probing open-ended follow-up question "
                          "to check understanding. Do not just dump the answer.",
        "Concise": "Answer in at most 3 sentences.",
        "Detailed": "Give a thorough, well-structured answer with headings or bullets where useful.",
    }[mode]
    custom = st.session_state.get("custom_instr", "")
    system = (
        "You are a source-grounded research assistant. Answer ONLY using the numbered passages. "
        "Cite supporting passages inline like [1] or [2][3]. If the passages do not contain the answer, "
        "say you cannot find it in the sources - never invent facts. "
        f"{style} {custom} Reply in {st.session_state.lang}."
    )
    hist = "\n".join(f"{m['role']}: {m['content']}" for m in nb()["chat"][-6:])
    prompt = f"PASSAGES:\n{ctx}\n\nCONVERSATION SO FAR:\n{hist}\n\nQUESTION: {question}"
    return llm(prompt, system), hits


# --------------------------------------------------------------------------
# Studio generators
# --------------------------------------------------------------------------
REPORTS = {
    "Briefing doc": "Write a briefing document: executive summary, key themes, important facts/figures, and takeaways.",
    "Study guide": "Write a study guide: key concepts with short definitions, a short-answer quiz with an answer key, "
                   "and a glossary of important terms.",
    "FAQ": "Write an FAQ with 8-10 questions and concise answers that a newcomer would ask.",
    "Blog post": "Write an engaging blog post that explains the main ideas to a general audience.",
    "Timeline": "Build a chronological timeline of events/steps with a one-line explanation each, plus a cast of key "
                "people or entities if any.",
}


def gen_report(kind, extra=""):
    system = f"You write from the provided sources only. Use Markdown. Write in {st.session_state.lang}."
    return llm(f"{REPORTS[kind]} {extra}\n\nSOURCES:\n{corpus()}", system)


def gen_flashcards(n, topic):
    d = llm_json(
        f"Create {n} flashcards from the sources{(' focused on: ' + topic) if topic else ''}. "
        f'Schema: {{"cards":[{{"front":"question or term","back":"answer"}}]}}. Language: {st.session_state.lang}.\n\n'
        f"SOURCES:\n{corpus()}"
    )
    return d["cards"]


def gen_quiz(n, topic):
    d = llm_json(
        f"Create {n} multiple-choice questions from the sources{(' on: ' + topic) if topic else ''}. "
        f'Schema: {{"questions":[{{"q":"...","options":["A","B","C","D"],"answer_index":0,"why":"short explanation"}}]}}. '
        f"Exactly 4 options each. Language: {st.session_state.lang}.\n\nSOURCES:\n{corpus()}"
    )
    return d["questions"]


def gen_mindmap():
    return llm_json(
        'Build a mind map of the sources, max depth 3, max 6 children per node. Schema: '
        '{"title":"central topic","children":[{"title":"branch","children":[{"title":"leaf","children":[]}]}]}. '
        f"Keep node titles under 6 words. Language: {st.session_state.lang}.\n\nSOURCES:\n{corpus()}"
    )


def mindmap_to_dot(tree):
    lines = ["digraph G {", "rankdir=LR;", 'node [shape=box, style="rounded,filled", fillcolor="#eef2ff", fontname="Helvetica"];']
    counter = [0]

    def esc(t):
        return str(t).replace('"', "'")

    def walk(node, parent=None):
        nid = f"n{counter[0]}"
        counter[0] += 1
        lines.append(f'{nid} [label="{esc(node.get("title", ""))}"];')
        if parent:
            lines.append(f"{parent} -> {nid};")
        for c in node.get("children", []) or []:
            walk(c, nid)

    walk(tree)
    lines.append("}")
    return "\n".join(lines)


# ---------------- Audio / Video overview ----------------
VOICES = {
    "English": {"A": "en-US-AriaNeural", "B": "en-US-GuyNeural"},
    "Urdu": {"A": "ur-PK-UzmaNeural", "B": "ur-PK-AsadNeural"},
}


def spoken_lang():
    """Voices read English or Urdu script. Roman Urdu is spoken in Urdu voices (script generated for TTS)."""
    return "English" if st.session_state.lang == "English" else "Urdu"


def run_ff(args):
    import imageio_ffmpeg

    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *args],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg error: " + r.stderr[-400:])


def speak(text, host, path):
    """Text -> mp3. edge-tts (neural voices) first, gTTS as fallback."""
    voice = VOICES[spoken_lang()][host]
    try:
        import edge_tts

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(edge_tts.Communicate(text, voice).save(path))
        finally:
            loop.close()
        if Path(path).stat().st_size < 500:
            raise RuntimeError("empty audio")
    except Exception:
        from gtts import gTTS

        gTTS(text=text, lang="en" if spoken_lang() == "English" else "ur").save(path)


def concat(paths, out, kind):
    lst = Path(out).with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(p).as_posix()}'\n" for p in paths))
    base = ["-f", "concat", "-safe", "0", "-i", str(lst)]
    if kind == "audio":
        run_ff(base + ["-ar", "44100", "-ac", "2", "-c:a", "libmp3lame", "-q:a", "4", out])
    else:
        run_ff(base + ["-c", "copy", out])


def gen_audio_script(fmt, focus):
    guide = {
        "Deep Dive": "a lively, in-depth conversation that connects ideas and explains them with analogies",
        "Brief": "a quick 1-2 minute overview of the core ideas",
        "Critique": "a constructive expert critique: strengths, weaknesses, gaps and suggestions",
        "Debate": "a friendly debate where the hosts take opposing viewpoints grounded in the sources",
    }[fmt]
    roman = st.session_state.lang != "English"
    lang_rule = ("'text' = spoken line in Urdu script (for text-to-speech); 'roman' = the same line in Roman Urdu "
                 "(Latin letters)." if roman else "'text' = spoken line in English.")
    schema = ('{"dialogue":[{"speaker":"Alex","text":"...","roman":"..."}]}' if roman
              else '{"dialogue":[{"speaker":"Alex","text":"..."}]}')
    d = llm_json(
        f"Write a podcast script between two hosts, Alex and Sam: {guide}. {('Focus on: ' + focus) if focus else ''} "
        f"Use only the sources. 14-22 turns, each 1-3 sentences, natural spoken style, no stage directions. {lang_rule} "
        f"Schema: {schema}."
        f"\n\nSOURCES:\n{corpus()}"
    )
    return d["dialogue"]


def make_audio(dialogue, progress=None):
    with tempfile.TemporaryDirectory() as d:
        parts = []
        lines = dialogue[:26]
        for i, line in enumerate(lines):
            p = str(Path(d) / f"a{i}.mp3")
            host = "A" if str(line.get("speaker", "")).lower().startswith("a") else "B"
            speak(line["text"], host, p)
            parts.append(p)
            if progress:
                progress(i + 1, len(lines))
        out = str(Path(d) / "audio.mp3")
        concat(parts, out, "audio")
        return Path(out).read_bytes()


def gen_video_plan(n, focus):
    roman = st.session_state.lang != "English"
    screen = "Roman Urdu (Latin letters)" if roman else "English"
    spoken = "Urdu (Urdu script)" if roman else "English"
    d = llm_json(
        f"Create a narrated explainer video of exactly {n} slides from the sources"
        f"{(', focused on: ' + focus) if focus else ''}. Slide 1 is an intro, the last slide a conclusion. "
        f"Each slide: 'title' (max 8 words), 'bullets' (3-4 short on-screen points, max 12 words each) in {screen}; "
        f"'narration' (2-3 sentences spoken aloud) in {spoken}. "
        'Schema: {"slides":[{"title":"...","bullets":["..."],"narration":"..."}]}.'
        f"\n\nSOURCES:\n{corpus()}"
    )
    return d["slides"]


def get_font(size, bold=False):
    from PIL import ImageFont

    try:
        import matplotlib

        f = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        return ImageFont.truetype(str(f), size)
    except Exception:
        return ImageFont.load_default()


def render_slide(sl, idx, total, title, path):
    from PIL import Image, ImageDraw

    W, H = 1280, 720
    themes = [("#0f172a", "#38bdf8"), ("#1e1b4b", "#a78bfa"), ("#022c22", "#34d399"), ("#431407", "#fb923c")]
    bg, ac = themes[idx % len(themes)]
    img = Image.new("RGB", (W, H), bg)
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, 18, H], fill=ac)
    tf, bf, sf = get_font(54, True), get_font(34), get_font(22)

    def wrap(text, font, maxw):
        lines, cur = [], ""
        for w in str(text).split():
            t = (cur + " " + w).strip()
            if dr.textlength(t, font=font) <= maxw:
                cur = t
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    y = 70
    for ln in wrap(sl.get("title", ""), tf, W - 160)[:2]:
        dr.text((80, y), ln, font=tf, fill="white")
        y += 72
    y += 20
    dr.rectangle([80, y, 260, y + 6], fill=ac)
    y += 40
    for b in (sl.get("bullets") or [])[:5]:
        dr.text((80, y), "•", font=bf, fill=ac)
        for ln in wrap(b, bf, W - 220)[:3]:
            dr.text((120, y), ln, font=bf, fill="#e2e8f0")
            y += 46
        y += 14
        if y > H - 90:
            break
    dr.text((80, H - 50), f"{title}  ·  {idx + 1}/{total}", font=sf, fill="#94a3b8")
    img.save(path)


def make_video(slides, title, progress=None):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        clips = []
        for i, sl in enumerate(slides):
            png, mp3, mp4 = d / f"s{i}.png", d / f"s{i}.mp3", d / f"c{i}.mp4"
            render_slide(sl, i, len(slides), title, str(png))
            speak(sl["narration"], "A", str(mp3))
            run_ff(["-loop", "1", "-i", str(png), "-i", str(mp3), "-c:v", "libx264", "-tune", "stillimage",
                    "-r", "24", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
                    "-shortest", str(mp4)])
            clips.append(str(mp4))
            if progress:
                progress(i + 1, len(slides))
        out = str(d / "video.mp4")
        concat(clips, out, "video")
        return Path(out).read_bytes()


def safe(fn, *a, **k):
    if not active_sources():
        st.warning("Add and tick at least one source first.")
        return None
    try:
        with st.spinner("Generating..."):
            return fn(*a, **k)
    except Exception as e:
        st.error(f"Generation failed: {e}")
        return None


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("📓 Notebook Studio")
    st.caption("Source-grounded AI notebook, inspired by NotebookLM.")
    st.selectbox("LLM provider", list(MODELS), key="provider")
    st.selectbox("Model", MODELS[st.session_state.provider], key="model")
    st.text_input(f"{st.session_state.provider} API key", type="password", key="key_" + st.session_state.provider,
                  help="Or set it in .streamlit/secrets.toml / environment variable.")
    st.selectbox("Output language", list(LANG_CODE), key="lang")
    st.divider()

    st.subheader("Notebooks")
    names = list(st.session_state.nbs)
    st.session_state.current = st.selectbox("Open notebook", names, index=names.index(st.session_state.current))
    new_name = st.text_input("New notebook name")
    if st.button("➕ Create notebook") and new_name and new_name not in st.session_state.nbs:
        st.session_state.nbs[new_name] = new_nb()
        st.session_state.current = new_name
        st.rerun()
    st.download_button("⬇️ Export notebook (JSON)", export_nb(), f"{st.session_state.current}.json", "application/json")
    up = st.file_uploader("Import notebook JSON", type="json", key="imp")
    if up and st.button("Import"):
        st.session_state.nbs[up.name.replace(".json", "")] = json.load(up)
        st.rerun()
    if st.button("🗑️ Delete this notebook") and len(st.session_state.nbs) > 1:
        del st.session_state.nbs[st.session_state.current]
        st.session_state.current = list(st.session_state.nbs)[0]
        st.rerun()

st.subheader(f"📓 {st.session_state.current}")
col_src, col_chat, col_studio = st.columns([1.1, 2, 1.6], gap="medium")

# --------------------------------------------------------------------------
# Sources panel
# --------------------------------------------------------------------------
with col_src:
    st.markdown("### Sources")
    files = st.file_uploader("Upload PDF / DOCX / TXT / MD / audio / video",
                             type=["pdf", "docx", "txt", "md"] + AUDIO_EXT + VIDEO_EXT,
                             accept_multiple_files=True, key="files")
    if files and st.button("Add uploaded files", use_container_width=True):
        for f in files:
            try:
                ext = f.name.rsplit(".", 1)[-1].lower()
                if ext in AUDIO_EXT + VIDEO_EXT:
                    with st.spinner(f"Transcribing {f.name} with Gemini..."):
                        text = transcribe_media(f, ext in VIDEO_EXT)
                    add_source(f.name, "video" if ext in VIDEO_EXT else "audio", text)
                    continue
                text = read_pdf(f) if ext == "pdf" else read_docx(f) if ext == "docx" else f.read().decode("utf-8", "ignore")
                add_source(f.name, ext, text)
            except Exception as e:
                st.error(f"{f.name}: {e}")
        st.rerun()

    url = st.text_input("Website or YouTube link")
    if st.button("Add link", use_container_width=True) and url:
        try:
            if "youtu" in url:
                n_, t_ = read_youtube(url)
                add_source(n_, "youtube", t_)
            else:
                n_, t_ = read_url(url)
                add_source(n_[:60], "web", t_)
            st.rerun()
        except Exception as e:
            st.error(f"Could not read link: {e}")

    with st.expander("Paste text"):
        pt = st.text_area("Pasted text", height=120, label_visibility="collapsed")
        if st.button("Add pasted text") and pt:
            add_source(f"Pasted text {nb()['next_id']}", "text", pt)
            st.rerun()

    st.markdown("---")
    if not nb()["sources"]:
        st.info("Add sources to get started. Answers and studio outputs use only ticked sources.")
    for s in nb()["sources"]:
        c1, c2 = st.columns([5, 1])
        s["on"] = c1.checkbox(f"{s['name']}", value=s["on"], key=f"on{s['id']}",
                              help=f"{s['kind']} · {len(s['text']):,} chars")
        if c2.button("✕", key=f"rm{s['id']}"):
            nb()["sources"].remove(s)
            st.rerun()
    if active_sources() and st.button("✨ Source summary", use_container_width=True):
        r = safe(llm, "Summarize these sources in one short paragraph and list 5 key topics as bullets.\n\n" + corpus(),
                 f"Write in {st.session_state.lang}.")
        if r:
            nb()["artifacts"]["summary"] = r
    if nb()["artifacts"].get("summary"):
        st.markdown(nb()["artifacts"]["summary"])

# --------------------------------------------------------------------------
# Chat panel
# --------------------------------------------------------------------------
with col_chat:
    st.markdown("### Chat")
    c1, c2 = st.columns([1, 2])
    c1.selectbox("Chat style", ["Default", "Learning Guide", "Concise", "Detailed"], key="chat_mode")
    c2.text_input("Custom instructions (optional)", key="custom_instr", placeholder="e.g. explain like I'm a beginner")

    box = st.container(height=470)
    with box:
        if not nb()["chat"]:
            st.caption("Ask a question about your sources. Every answer is cited, e.g. [1].")
        for i, m in enumerate(nb()["chat"]):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m["role"] == "assistant":
                    if m.get("hits"):
                        with st.expander("Citations"):
                            for j, (n_, c_) in enumerate(m["hits"]):
                                st.markdown(f"**[{j + 1}] {n_}**")
                                st.caption(c_[:500] + ("..." if len(c_) > 500 else ""))
                    if st.button("📌 Save to notes", key=f"sv{i}"):
                        nb()["notes"].append(m["content"])
                        st.toast("Saved to notes")

    q = st.chat_input("Ask about your sources...")
    if q:
        if not active_sources():
            st.warning("Add and tick at least one source first.")
        else:
            nb()["chat"].append({"role": "user", "content": q})
            try:
                with st.spinner("Thinking..."):
                    a, hits = answer(q)
                nb()["chat"].append({"role": "assistant", "content": a, "hits": hits})
            except Exception as e:
                nb()["chat"].pop()
                st.error(f"Chat failed: {e}")
            st.rerun()
    if nb()["chat"] and st.button("Clear chat"):
        nb()["chat"] = []
        st.rerun()

# --------------------------------------------------------------------------
# Studio panel
# --------------------------------------------------------------------------
with col_studio:
    st.markdown("### Studio")
    tool = st.radio("Output", ["Reports", "Flashcards", "Quiz", "Mind map", "Audio", "Video", "Notes"],
                    horizontal=True, label_visibility="collapsed")
    art = nb()["artifacts"]

    if tool == "Reports":
        kind = st.selectbox("Report type", list(REPORTS))
        extra = st.text_input("Extra instructions (optional)", key="rep_extra")
        if st.button("Generate report", use_container_width=True):
            r = safe(gen_report, kind, extra)
            if r:
                art["report"] = (kind, r)
        if art.get("report"):
            k, r = art["report"]
            st.markdown(f"**{k}**")
            st.markdown(r)
            st.download_button("Download .md", r, f"{k}.md")
            if st.button("📌 Save report to notes"):
                nb()["notes"].append(r)

    elif tool == "Flashcards":
        n = st.slider("Cards", 5, 20, 10)
        topic = st.text_input("Focus topic (optional)", key="fc_topic")
        if st.button("Generate flashcards", use_container_width=True):
            r = safe(gen_flashcards, n, topic)
            if r:
                art["cards"], art["card_i"], art["flip"] = r, 0, False
        cards = art.get("cards")
        if cards:
            i = art["card_i"] % len(cards)
            card = cards[i]
            st.markdown(f"**Card {i + 1}/{len(cards)}**")
            st.info(card["back"] if art["flip"] else card["front"])
            b1, b2, b3 = st.columns(3)
            if b1.button("◀ Prev"):
                art["card_i"], art["flip"] = i - 1, False
                st.rerun()
            if b2.button("Flip"):
                art["flip"] = not art["flip"]
                st.rerun()
            if b3.button("Next ▶"):
                art["card_i"], art["flip"] = i + 1, False
                st.rerun()

    elif tool == "Quiz":
        n = st.slider("Questions", 3, 15, 5)
        topic = st.text_input("Focus topic (optional)", key="qz_topic")
        if st.button("Generate quiz", use_container_width=True):
            r = safe(gen_quiz, n, topic)
            if r:
                art["quiz"] = r
                art["quiz_gen"] = art.get("quiz_gen", 0) + 1
        quiz = art.get("quiz")
        if quiz:
            g = art.get("quiz_gen", 0)
            score, answered = 0, 0
            for i, qq in enumerate(quiz):
                choice = st.radio(f"{i + 1}. {qq['q']}", qq["options"], index=None, key=f"q{g}_{i}")
                if choice is not None:
                    answered += 1
                    ok = qq["options"].index(choice) == qq["answer_index"]
                    score += ok
                    (st.success if ok else st.error)(("Correct. " if ok else "Not quite. ") + qq.get("why", ""))
            if answered:
                st.markdown(f"**Score: {score}/{answered} answered ({len(quiz)} total)**")

    elif tool == "Mind map":
        if st.button("Generate mind map", use_container_width=True):
            r = safe(gen_mindmap)
            if r:
                art["mindmap"] = r
        if art.get("mindmap"):
            try:
                st.graphviz_chart(mindmap_to_dot(art["mindmap"]), use_container_width=True)
            except Exception as e:
                st.error(f"Could not draw map: {e}")
            with st.expander("Mind map data"):
                st.json(art["mindmap"])

    elif tool == "Audio":
        fmt = st.selectbox("Format", ["Deep Dive", "Brief", "Critique", "Debate"])
        focus = st.text_input("What should the hosts focus on? (optional)", key="au_focus")
        if st.button("🎙️ Generate Audio Overview", use_container_width=True):
            script = safe(gen_audio_script, fmt, focus)
            if script:
                art["script"] = script
                art.pop("audio", None)
                bar = st.progress(0.0, text="Recording the hosts...")
                try:
                    art["audio"] = make_audio(script, lambda i, t: bar.progress(i / t, text=f"Recording {i}/{t}"))
                except Exception as e:
                    st.error(f"Script is ready but audio failed: {e}")
                bar.empty()
        if art.get("audio"):
            st.audio(art["audio"], format="audio/mp3")
            st.download_button("⬇️ Download audio (mp3)", art["audio"], "audio_overview.mp3", "audio/mpeg")
        if art.get("script"):
            with st.expander("Transcript", expanded=not art.get("audio")):
                for line in art["script"]:
                    st.markdown(f"**{line['speaker']}:** {line.get('roman') or line['text']}")

    elif tool == "Video":
        st.caption("Narrated slide video: AI writes the slides + script, renders them, adds a voice-over.")
        n = st.slider("Slides", 4, 10, 6)
        focus = st.text_input("Focus (optional)", key="vd_focus")
        if st.button("🎬 Generate Video Overview", use_container_width=True):
            plan = safe(gen_video_plan, n, focus)
            if plan:
                art["vplan"] = plan
                art.pop("video", None)
                bar = st.progress(0.0, text="Rendering video...")
                try:
                    art["video"] = make_video(plan, st.session_state.current,
                                              lambda i, t: bar.progress(i / t, text=f"Slide {i}/{t} done"))
                except Exception as e:
                    st.error(f"Slides are ready but video failed: {e}")
                bar.empty()
        if art.get("video"):
            st.video(art["video"], format="video/mp4")
            st.download_button("⬇️ Download video (mp4)", art["video"], "video_overview.mp4", "video/mp4")
        if art.get("vplan"):
            with st.expander("Slides & narration"):
                for i, sl in enumerate(art["vplan"], 1):
                    st.markdown(f"**{i}. {sl.get('title', '')}**")
                    for b in sl.get("bullets", []):
                        st.markdown(f"- {b}")
                    st.caption(sl.get("narration", ""))

    elif tool == "Notes":
        new_note = st.text_area("Write a note", height=100, key="newnote")
        if st.button("Add note") and new_note:
            nb()["notes"].append(new_note)
            st.rerun()
        if not nb()["notes"]:
            st.caption("Save chat answers or reports here, or write your own.")
        for i, nt in enumerate(nb()["notes"]):
            with st.container(border=True):
                st.markdown(nt)
                if st.button("Delete", key=f"dn{i}"):
                    nb()["notes"].pop(i)
                    st.rerun()
        if nb()["notes"]:
            st.download_button("Download notes", "\n\n---\n\n".join(nb()["notes"]), "notes.md")
