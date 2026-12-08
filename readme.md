# 📓 Notebook Studio — a NotebookLM-style app

A source-grounded AI notebook built with **Streamlit**, powered by **Gemini** or **Groq**.

## What I learned from NotebookLM (Step 1)
NotebookLM works in three panels: **Sources** (PDFs, websites, YouTube, text, docs) → **Chat**
(answers only from your sources, with inline citations) → **Studio** (reports, study guides, FAQ,
flashcards, quizzes, mind maps, Audio Overview podcasts, notes). Its key idea: the AI is
*grounded* — it knows only what you upload and shows where each claim comes from.

## Features implemented
| NotebookLM feature | Here |
|---|---|
| Multiple notebooks | Create / switch / delete / export / import (JSON) |
| Sources: PDF, DOCX, TXT/MD, website, YouTube, pasted text | Yes, with per-source on/off toggle |
| Source summary | One-click |
| Grounded chat with citations | TF-IDF retrieval + numbered `[1]` citations + passage viewer |
| Chat customization / Learning Guide | Default, Learning Guide (tutor), Concise, Detailed + custom instructions |
| Save to note | 📌 on any answer or report |
| Reports | Briefing doc, Study guide, FAQ, Blog post, Timeline |
| Flashcards, Quiz (with explanations) | Yes, interactive |
| Mind map | Graphviz tree |
| Audio Overview | Two-host script (Deep Dive / Brief / Critique / Debate) + gTTS audio |
| Multi-language | English, Roman Urdu, Urdu |

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Paste a Gemini or Groq API key in the sidebar, or set `GEMINI_API_KEY` / `GROQ_API_KEY`
(env var or `.streamlit/secrets.toml`). **Never commit keys to GitHub.**

## Deploy
Push to GitHub → share.streamlit.io → pick `app.py` → add keys under *Secrets*.

## Limits
Scanned PDFs need OCR (not included). Retrieval is keyword-based TF-IDF (no embeddings), so
very paraphrased questions may retrieve weaker passages. Audio uses gTTS (robotic voices).

## Audio & Video (new)
- **Audio Overview**: two-host podcast (Alex/Sam) with neural voices (edge-tts; gTTS fallback), merged to a real mp3 with ffmpeg. Download button included.
- **Video Overview**: AI writes N slides + narration -> slides rendered with Pillow -> voice-over -> mp4 (H.264/AAC) via ffmpeg. Download button included.
- **Audio/video as sources**: upload mp3/wav/m4a/mp4/mov/webm; transcribed with Gemini (needs a Gemini key).
- Roman Urdu / Urdu: voices speak Urdu (script generated for TTS); on-screen text and transcripts stay in Roman Urdu.
- ffmpeg is bundled through `imageio-ffmpeg` (no system install needed). edge-tts needs internet.
