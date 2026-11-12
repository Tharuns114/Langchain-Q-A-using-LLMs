import os
import re
import time
import asyncio
from io import BytesIO
from collections import Counter, defaultdict
import nest_asyncio
import numpy as np
import requests
import streamlit as st
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from PyPDF2 import PdfReader

# ----------------------
# Fix for async + Streamlit
# ----------------------
nest_asyncio.apply()
if not asyncio.get_event_loop().is_running():
    asyncio.set_event_loop(asyncio.new_event_loop())

# ---------------------------
# Page config + styling
# ---------------------------
st.set_page_config(page_title="📖 Multi-Source QA App", page_icon="🤖", layout="wide")
st.markdown("""
<style>
.main .block-container {background-color: #eef2f7; padding: 2rem; color: #2c3e50;}
.header-container {background-color: #e0f7fa; border-radius: 12px; padding: 20px; text-align: center; margin-bottom: 20px; border: 2px solid #b2ebf2;}
.header-container h1 {color: #00796b; font-size: 2.5em; font-weight: bold;}
.content-box {background-color: #ffffff; padding: 20px; border-radius: 12px; border: 1px solid #e0f2f1; box-shadow: 0 4px 6px rgba(0,0,0,0.1);}
.stButton>button {background-color: #00796b; color: white; font-size: 16px; padding: 10px 20px; border-radius: 8px; border: none; transition: background-color 0.3s;}
.stButton>button:hover {background-color: #004d40;}
.stTextInput>div>div>input {border-radius: 8px; border: 1px solid #ccc; padding: 8px;}
</style>
""", unsafe_allow_html=True)

# ---------------------------
# App state
# ---------------------------
if "page" not in st.session_state: st.session_state.page = "Home"
if "history" not in st.session_state: st.session_state.history = []

def set_page(page_name): st.session_state.page = page_name

# ---------------------------
# Config (from .env)
# ---------------------------
load_dotenv(override=True)
api_key = os.getenv("OPENAI_API_KEY")
default_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

OFFLINE, OLLAMA, OPENAI = "Offline (no API key)", "Local AI (Ollama)", "OpenAI"
HYBRID, KEYWORD, SEMANTIC = "Hybrid (keyword + semantic)", "Keyword (BM25)", "Semantic (embeddings)"
RRF_K = 60            # standard Reciprocal Rank Fusion constant
GROUNDED_AT = 0.6     # a sentence counts as supported if 60% of its key words appear in one source chunk

@st.cache_data(ttl=30)
def ollama_models():
    """Models installed in a running Ollama, or None if Ollama isn't running."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=1)
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return None

# ---------------------------
# Sidebar settings
# ---------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    local_models = ollama_models()
    chat_models = [m for m in (local_models or []) if "embed" not in m]
    embed_ready = any(m.split(":")[0] == EMBED_MODEL for m in (local_models or []))

    st.subheader("🤖 Answer engine")
    engine = st.selectbox("Engine", [OFFLINE, OLLAMA, OPENAI], index=1 if chat_models else 0,
                          help="Offline: free, instant, quotes answers from your content. "
                               "Local AI: free AI model running on this PC. OpenAI: needs a key with credits.")
    model_name = None
    if engine == OPENAI:
        model_options = list(dict.fromkeys([default_model, "gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"]))
        model_name = st.selectbox("Model", model_options)
        st.caption("🟢 API key loaded from .env" if api_key else "🔴 OPENAI_API_KEY missing in .env")
    elif engine == OLLAMA:
        if chat_models:
            model_name = st.selectbox("Local model", chat_models)
        elif local_models is None:
            st.warning("Ollama is not running. Install it from https://ollama.com, then run:\n\n`ollama pull qwen2.5:1.5b`")
        else:
            st.warning("Ollama has no chat models yet. Run:\n\n`ollama pull qwen2.5:1.5b`")
    else:
        st.caption("Answers are taken directly from your content. No AI model, no API key, no cost.")

    if engine != OFFLINE:
        temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)
        use_memory = st.checkbox("Remember previous questions", value=True,
                                 help="Lets you ask follow-up questions like 'explain that in simpler words'.")
    else:
        temperature, use_memory = 0.3, False

    st.subheader("🔍 Retrieval")
    retrieval_mode = st.selectbox("Search method", [HYBRID, KEYWORD, SEMANTIC] if embed_ready else [KEYWORD],
                                  help="Keyword finds exact words, semantic finds meaning, hybrid fuses both "
                                       "with Reciprocal Rank Fusion.")
    if not embed_ready:
        st.caption(f"Hybrid and semantic search need the local embedding model: `ollama pull {EMBED_MODEL}`")
    top_k = st.slider("Chunks used per answer", 2, 15, 6,
                      help="How many of the most relevant text chunks are used for each answer.")

    st.subheader("🛡️ Answer checks")
    show_sources = st.checkbox("Show sources", value=True)
    check_grounding = st.checkbox("Hallucination check", value=True,
                                  help="Checks each answer sentence against the sources and flags unsupported claims.")
    show_debug = st.checkbox("Show 'Under the hood' panel", value=True,
                             help="Timings, retrieval ranks and the exact prompt sent to the model.")

# ---------------------------
# Header + Navigation
# ---------------------------
st.markdown('<div class="header-container"><h1>Langchain Q&A using LLMs 🧑‍🏫</h1></div>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("Home"): set_page("Home")
with col2:
    if st.button("Process URL"): set_page("URL")
with col3:
    if st.button("Process Files"): set_page("Files")

# ---------------------------
# Loading + chunking
# ---------------------------
@st.cache_data
def extract_text_from_pdf(file_bytes):
    pdf_reader = PdfReader(BytesIO(file_bytes))
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() or ""
    return text

@st.cache_data
def extract_text_from_url(url):
    try:
        loader = WebBaseLoader(url)
        docs = loader.load()
        return "\n".join([doc.page_content for doc in docs])
    except Exception as e:
        st.error(f"Failed to load URL {url}: {e}")
        return ""

@st.cache_data
def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.split_text(text)

def load_sources(page, source_input):
    """Return a list of (source name, text) pairs for the uploaded files or URLs."""
    sources = []
    if page == "Files":
        for f in source_input:
            data = f.getvalue()
            if f.name.lower().endswith(".pdf"):
                text = extract_text_from_pdf(data)
            else:
                text = data.decode("utf-8", errors="ignore")
            sources.append((f.name, text))
    else:
        for url in [u.strip() for u in source_input.splitlines() if u.strip()]:
            sources.append((url, extract_text_from_url(url)))
    return [(name, text) for name, text in sources if text.strip()]

def build_documents(sources):
    docs = []
    for name, text in sources:
        for chunk in get_text_chunks(text):
            docs.append(Document(page_content=chunk, metadata={"source": name}))
    return docs

# ---------------------------
# Text helpers
# ---------------------------
STOPWORDS = set("""a an the and or but if of to in on at by for with from as is are was were be been being
it its this that these those i you he she we they them his her their our your what which who whom when where
why how do does did not no so than too very can will just about into over also there here has have had""".split())

def tokenize(text):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]

def split_sentences(text):
    text = re.sub(r"\[\d+\]", "", text)  # drop citation markers like [8]
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text)]
    # Keep real prose: skip links, menu items and very short or very long fragments.
    junk = ("http", "↑", "Archived from", "Retrieved ")  # links and reference-list lines
    return [s for s in parts if 30 <= len(s) <= 600 and len(s.split()) >= 6 and not any(j in s for j in junk)]

def preview(text, n=120):
    text = text.replace("\n", " ")
    return text[:n] + ("…" if len(text) > n else "")

# ---------------------------
# Retrieval: BM25 + embeddings, fused with Reciprocal Rank Fusion
# ---------------------------
@st.cache_data(show_spinner=False)
def embed_texts(texts):
    """Embed texts with the local Ollama embedding model (cached, so each chunk is embedded once)."""
    vectors = []
    for i in range(0, len(texts), 32):
        r = requests.post(f"{OLLAMA_URL}/api/embed",
                          json={"model": EMBED_MODEL, "input": list(texts[i:i + 32])}, timeout=300)
        r.raise_for_status()
        vectors.extend(r.json()["embeddings"])
    return np.array(vectors, dtype=np.float32)

def retrieve(docs, question, k, mode):
    """Rank chunks with keyword and/or semantic search and fuse the rankings.
    Returns the top-k chunks and a table showing how each one was ranked."""
    texts = [d.page_content for d in docs]
    rankings, sem_scores = {}, None
    if mode != SEMANTIC:
        kw_scores = BM25Okapi([tokenize(t) or ["_"] for t in texts]).get_scores(tokenize(question) or ["_"])
        rankings["Keyword rank"] = np.argsort(-kw_scores)
    if mode != KEYWORD:
        try:
            # nomic-embed-text expects these task prefixes on documents and queries.
            doc_vecs = embed_texts(tuple(f"search_document: {t}" for t in texts))
            q_vec = embed_texts((f"search_query: {question}",))[0]
            sem_scores = doc_vecs @ q_vec / (np.linalg.norm(doc_vecs, axis=1) * np.linalg.norm(q_vec) + 1e-9)
            rankings["Semantic rank"] = np.argsort(-sem_scores)
        except Exception as e:
            st.warning(f"Semantic search unavailable ({e}). Using keyword search only.")
            if not rankings:
                kw_scores = BM25Okapi([tokenize(t) or ["_"] for t in texts]).get_scores(tokenize(question) or ["_"])
                rankings["Keyword rank"] = np.argsort(-kw_scores)

    # Reciprocal Rank Fusion: score = sum of 1 / (60 + rank) over each ranking.
    positions = {name: {int(idx): r for r, idx in enumerate(order)} for name, order in rankings.items()}
    fused = defaultdict(float)
    for pos in positions.values():
        for idx, r in pos.items():
            fused[idx] += 1 / (RRF_K + r + 1)
    top = sorted(fused, key=fused.get, reverse=True)[:k]

    rows = []
    for n, idx in enumerate(top, 1):
        row = {"#": n, "Source": docs[idx].metadata["source"]}
        for name, pos in positions.items():
            row[name] = pos[idx] + 1
        if sem_scores is not None:
            row["Similarity"] = round(float(sem_scores[idx]), 3)
        row["Fused score"] = round(fused[idx], 4)
        row["Preview"] = preview(docs[idx].page_content)
        rows.append(row)
    return [docs[i] for i in top], rows

def spread_chunks(docs, k):
    """Pick chunks evenly across the content, for summaries."""
    step = max(1, len(docs) // k)
    return docs[::step][:k]

# ---------------------------
# Offline engine (no AI model): extractive answers and summaries, with citations
# ---------------------------
def offline_answer(docs, question, n=4):
    """Return the sentences from the retrieved chunks that best match the question."""
    sents = [(s, i) for i, d in enumerate(docs, 1) for s in split_sentences(d.page_content)]
    if not sents or not tokenize(question):
        return "Answer is not available in the context."
    q = tokenize(question)
    scores = BM25Okapi([tokenize(s) or ["_"] for s, _ in sents]).get_scores(q)
    overlap = [len(set(q) & set(tokenize(s))) for s, _ in sents]
    ranked = sorted(range(len(sents)), key=lambda i: (overlap[i], scores[i]), reverse=True)
    top = [i for i in ranked if overlap[i] > 0][:n]
    if not top:
        return "Answer is not available in the context."
    (best, best_src), rest = sents[top[0]], [sents[i] for i in top[1:]]
    text = f"**Best match:**\n\n> {best} [{best_src}]"
    if rest:
        text += "\n\n**Related passages:**\n" + "\n".join(f"- {s} [{src}]" for s, src in rest)
    return text

def offline_summary(docs, n=7):
    """Pick the most important sentences (by word frequency), kept in their original order."""
    sents = [(s, j) for j, d in enumerate(docs) for s in split_sentences(d.page_content) if s[-1] in ".!?"]
    if not sents:
        return "No text could be summarized.", []
    freq = Counter(w for s, _ in sents for w in tokenize(s))
    top_freq = max(freq.values()) if freq else 1
    def score(s):
        words = tokenize(s)
        return sum(freq[w] / top_freq for w in words) / (len(words) ** 0.5) if words else 0
    seen, picked = set(), []
    for i in sorted(range(len(sents)), key=lambda i: score(sents[i][0]), reverse=True):
        if sents[i][0] not in seen:
            seen.add(sents[i][0]); picked.append(i)
        if len(picked) == n: break
    picked.sort()
    used = list(dict.fromkeys(sents[i][1] for i in picked))
    cite = {j: n for n, j in enumerate(used, 1)}
    text = "**Key points:**\n" + "\n".join(f"- {sents[i][0]} [{cite[sents[i][1]]}]" for i in picked)
    return text, [docs[j] for j in used]

# ---------------------------
# AI engines (OpenAI or local Ollama)
# ---------------------------
def build_prompt(task, context_docs, question, languages, history):
    language_list = ", ".join(languages)
    context = "\n\n".join(f"[{n}] (Source: {d.metadata['source']})\n{d.page_content}"
                          for n, d in enumerate(context_docs, 1))
    past = ""
    if history:
        past = "Previous conversation (for follow-up questions):\n" + "\n".join(
            f"Q: {h['question']}\nA: {h['answer']}" for h in history[-3:]) + "\n"
    if task == "summary":
        instructions = "Write a clear, well-structured summary of the provided context with the key points as bullet points."
    else:
        instructions = ("Answer the question as detailed as possible from the provided context.\n"
                        'If the answer is not in the context, say "Answer is not available in the context."')
    instructions += ("\nWrite full sentences. End each sentence with the number of the passage it came from, "
                     "for example: \"LangChain is a software framework [2].\"")
    if len(languages) > 1:
        language_rule = (f"Write the answer once in EACH of these languages: {language_list}. "
                         "Put each version under its own heading with the language name, e.g. '### Hindi'.")
    else:
        language_rule = f"Write the answer in {language_list}."
    return f"""
{instructions}
{language_rule}

{past}
Context:
{context}

Question:
{question}

Answer:
"""

def get_llm():
    if engine == OLLAMA:
        # Ollama serves an OpenAI-compatible API locally; the key is ignored.
        return ChatOpenAI(model=model_name, temperature=temperature, base_url=f"{OLLAMA_URL}/v1", api_key="ollama")
    return ChatOpenAI(model=model_name, temperature=temperature)

def stream_answer(prompt, stats):
    """Stream the answer, recording time to first token and total generation time into stats."""
    start = time.perf_counter()
    for chunk in get_llm().stream(prompt):
        if "Time to first token" not in stats:
            stats["Time to first token"] = f"{time.perf_counter() - start:.1f}s"
        yield chunk.content
    stats["Generation"] = f"{time.perf_counter() - start:.1f}s"

# ---------------------------
# Hallucination check (groundedness)
# ---------------------------
def grounding_report(answer, context_docs):
    """Check each answer sentence against the source chunks.
    Support = share of the sentence's key words found in its best-matching chunk."""
    clean = re.sub(r"\[\d+\]", "", answer)
    sentences = [s.strip(" -*>#") for s in re.split(r"(?<=[.!?])\s+|\n+", clean)]
    sentences = [s for s in sentences if len(tokenize(s)) >= 4]
    chunk_words = [set(tokenize(d.page_content)) for d in context_docs]
    rows = []
    for s in sentences:
        words = set(tokenize(s))
        support = max((len(words & cw) / len(words) for cw in chunk_words), default=0)
        rows.append((s, support))
    if not rows:
        return None
    supported = sum(1 for _, v in rows if v >= GROUNDED_AT)
    return {"score": supported / len(rows), "supported": supported, "total": len(rows), "rows": rows}

# ---------------------------
# Display helpers
# ---------------------------
def show_sources_box(docs):
    with st.expander(f"📚 Sources ({len(docs)})"):
        for n, d in enumerate(docs, 1):
            st.markdown(f"**[{n}] {d.metadata['source']}**")
            st.caption(d.page_content[:400] + ("..." if len(d.page_content) > 400 else ""))

def show_grounding(report):
    pct = round(report["score"] * 100)
    icon = "🟢" if pct >= 80 else "🟡" if pct >= 50 else "🔴"
    with st.expander(f"🛡️ Groundedness {icon} {pct}%: {report['supported']}/{report['total']} sentences supported by the sources"):
        for s, v in report["rows"]:
            mark = "✅" if v >= GROUNDED_AT else "⚠️ **Possibly unsupported:**"
            st.markdown(f"{mark} {s}  \n<small>support {v:.0%}</small>", unsafe_allow_html=True)

def show_debug_panel(debug):
    with st.expander("🔬 Under the hood"):
        items = list(debug["metrics"].items())
        for i in range(0, len(items), 4):
            for col, (name, value) in zip(st.columns(4), items[i:i + 4]):
                col.metric(name, value)
        st.markdown("**Retrieved chunks** (lower rank = better match)")
        st.dataframe(debug["retrieval"], use_container_width=True, hide_index=True)
        if debug.get("prompt"):
            st.markdown("**Prompt sent to the model**")
            st.code(debug["prompt"], language="text")

def show_answer_extras(chat):
    if show_sources and chat.get("sources"): show_sources_box(chat["sources"])
    if check_grounding and chat.get("grounding"): show_grounding(chat["grounding"])
    if show_debug and chat.get("debug"): show_debug_panel(chat["debug"])

def history_as_markdown():
    lines = ["# Q&A Chat History\n"]
    for i, chat in enumerate(st.session_state.history, 1):
        lines.append(f"## Q{i}: {chat['question']}\n")
        lines.append(f"{chat['answer']}\n")
        if chat.get("sources"):
            lines.append("Sources:\n" + "\n".join(f"[{n}] {d.metadata['source']}" for n, d in enumerate(chat["sources"], 1)) + "\n")
        if chat.get("grounding"):
            lines.append(f"Groundedness: {round(chat['grounding']['score'] * 100)}%\n")
    return "\n".join(lines)

# ---------------------------
# Main Logic
# ---------------------------
def main():
    if st.session_state.page == "Home":
        st.markdown("""
        <div class="content-box">
        <h2>Welcome to the Multi-Source Q&A App!</h2>
        <p>Use the tabs to process files or URLs and ask questions directly from the content.</p>
        <ul>
          <li>🔍 <b>Hybrid search</b>: keyword (BM25) + semantic (embeddings) fused with Reciprocal Rank Fusion</li>
          <li>🔢 <b>Inline citations</b>: every fact points to the passage it came from</li>
          <li>🛡️ <b>Hallucination check</b>: flags answer sentences the sources don't support</li>
          <li>🔬 <b>Under the hood</b>: timings, retrieval ranks and the exact prompt</li>
          <li>🆓 Works without an API key (Offline or Local AI engine)</li>
          <li>📂 Several PDF/TXT files or URLs at once · 📝 summaries · 💬 follow-ups · ⬇️ chat export</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        return

    st.markdown('<div class="content-box">', unsafe_allow_html=True)

    languages = ["English", "Spanish", "French", "German", "Japanese", "Hindi", "Kannada", "Telugu"]

    if st.session_state.page == "Files":
        source_input = st.file_uploader("📂 Upload PDF or TXT files:", type=["pdf", "txt"], accept_multiple_files=True)
    else:
        source_input = st.text_area("🔗 Enter URLs (one per line):", placeholder="https://example.com", height=80)
    user_question = st.text_area("❓ Enter your question:", height=100)
    selected_languages = st.multiselect("Select answer languages:", options=languages, default=["English"])

    st.markdown('</div>', unsafe_allow_html=True)

    b1, b2 = st.columns(2)
    with b1: ask_clicked = st.button("🚀 Get Answer", use_container_width=True)
    with b2: summarize_clicked = st.button("📝 Summarize Content", use_container_width=True)

    # Show history (oldest first, chat style)
    for chat in st.session_state.history:
        with st.chat_message("user"): st.markdown(chat["question"])
        with st.chat_message("assistant"):
            st.markdown(chat["answer"])
            show_answer_extras(chat)

    if ask_clicked or summarize_clicked:
        if engine == OPENAI and not api_key: st.error("OPENAI_API_KEY is not set in .env.")
        elif engine == OLLAMA and not model_name: st.error("Local AI is not available. See the sidebar, or switch to Offline.")
        elif ask_clicked and not user_question.strip(): st.warning("Please enter a question.")
        elif not source_input: st.warning("Please upload a file." if st.session_state.page == "Files" else "Please enter a URL.")
        elif not selected_languages: st.warning("Please select at least one answer language.")
        else:
            try:
                debug = {"metrics": {"Engine": model_name or "Offline"}, "retrieval": [], "prompt": None}
                metrics = debug["metrics"]

                t = time.perf_counter()
                with st.spinner("Processing content..."):
                    docs = build_documents(load_sources(st.session_state.page, source_input))
                if not docs:
                    st.error("No text could be extracted.")
                    return
                metrics["Load + chunk"] = f"{time.perf_counter() - t:.2f}s"

                question = "📝 Summarize the content" if summarize_clicked else user_question.strip()

                t = time.perf_counter()
                if summarize_clicked:
                    if engine == OFFLINE:
                        answer_text, context_docs = offline_summary(docs)
                    else:
                        context_docs = spread_chunks(docs, max(top_k, 10))
                    debug["retrieval"] = [{"#": n, "Source": d.metadata["source"], "Preview": preview(d.page_content)}
                                          for n, d in enumerate(context_docs, 1)]
                    metrics["Search"] = "Spread across content"
                else:
                    with st.spinner("Searching..."):
                        context_docs, debug["retrieval"] = retrieve(docs, question, top_k, retrieval_mode)
                    metrics["Search"] = retrieval_mode.split(" (")[0]
                    if engine == OFFLINE:
                        answer_text = offline_answer(context_docs, question)
                metrics["Retrieval"] = f"{time.perf_counter() - t:.2f}s"
                metrics["Chunks searched"] = len(docs)
                metrics["Chunks used"] = len(context_docs)

                if engine == OFFLINE:
                    if selected_languages != ["English"]:
                        answer_text = ("_Translation needs an AI engine; offline answers are shown in the "
                                       "content's original language._\n\n" + answer_text)
                else:
                    history = st.session_state.history if (use_memory and ask_clicked) else []
                    prompt = build_prompt("summary" if summarize_clicked else "qa",
                                          context_docs, question, selected_languages, history)
                    debug["prompt"] = prompt
                    metrics["Prompt tokens (est.)"] = len(prompt) // 4

                with st.chat_message("user"): st.markdown(question)
                with st.chat_message("assistant"):
                    if engine == OFFLINE:
                        answer = answer_text
                        st.markdown(answer)
                    else:
                        stats = {}
                        answer = st.write_stream(stream_answer(prompt, stats))
                        metrics.update(stats)
                        metrics["Answer tokens (est.)"] = len(answer) // 4

                    # Word-overlap checks only make sense when the answer is in the sources' language.
                    grounding = grounding_report(answer, context_docs) if selected_languages == ["English"] else None
                    if grounding:
                        metrics["Groundedness"] = f"{round(grounding['score'] * 100)}%"
                    chat = {"question": question, "answer": answer, "sources": context_docs,
                            "grounding": grounding, "debug": debug}
                    show_answer_extras(chat)

                st.session_state.history.append(chat)
            except Exception as e:
                msg = str(e).lower()
                if "429" in msg or "credits" in msg or "quota" in msg:
                    st.error("⚠️ The OpenAI account has no credits. Switch the **Answer engine** in the sidebar "
                             "to Offline or Local AI to get answers for free.")
                elif engine == OLLAMA:
                    st.error(f"⚠️ Local AI error (is Ollama running?): {e}")
                else:
                    st.error(f"⚠️ An error occurred: {e}")

    if st.session_state.history:
        c1, c2 = st.columns(2)
        with c1:
            st.download_button("⬇️ Download Chat", data=history_as_markdown(),
                               file_name="chat_history.md", mime="text/markdown", use_container_width=True)
        with c2:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.history = []
                st.rerun()

main()
