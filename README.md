# Multi-Source Q&A with Hybrid RAG

Ask questions about web pages, PDFs and text files and get answers with **inline citations**, a
**hallucination check** and a **full view of the retrieval pipeline**. Runs fully free and local
(Ollama or an offline engine), or with OpenAI.

<img width="1755" height="776" alt="Screenshot 2025-11-25 125936" src="https://github.com/user-attachments/assets/ec547301-f3cb-469c-bfc4-3ff33a57ea66" />
<img width="1770" height="836" alt="Screenshot 2025-11-25 130724" src="https://github.com/user-attachments/assets/88f49ce4-d4a5-4a5e-b326-58b2a4c3b26c" />
<img width="1659" height="853" alt="Screenshot 2025-11-25 130802" src="https://github.com/user-attachments/assets/ad804bce-80b8-450f-b123-73bf037ffc8b" />

## Features

| Feature | What it does |
|---|---|
| **Hybrid search** | Ranks chunks with keyword search (BM25) *and* semantic search (embeddings), then merges the two rankings with **Reciprocal Rank Fusion**. |
| **Inline citations** | Every passage sent to the model is numbered; answers cite them like `[1][3]`, and the Sources panel shows each one. |
| **Hallucination check** | Each answer sentence is compared with the retrieved passages. Sentences the sources don't support are flagged ⚠️, and the answer gets a groundedness score. |
| **"Under the hood" panel** | Time per stage, time to first token, chunk counts, token estimates, each chunk's keyword/semantic rank and similarity, and the exact prompt. |
| **Three answer engines** | **Offline** (no model: extractive answers), **Local AI** via Ollama (free, private), **OpenAI**. |
| **Multi-source** | Several URLs or PDF/TXT files at once. |
| Also | Streaming answers, follow-up questions (conversation memory), one-click summaries, multi-language answers, chat export to Markdown. |

## Architecture

```mermaid
flowchart LR
    A[URLs / PDFs / TXT] --> B[Load & extract text]
    B --> C[Split into ~1000-char chunks<br/>100-char overlap]
    C --> D1[BM25 keyword ranking]
    C --> D2[Embedding similarity<br/>nomic-embed-text]
    Q[Question] --> D1
    Q --> D2
    D1 --> E[Reciprocal Rank Fusion<br/>top-k chunks]
    D2 --> E
    E --> F[Numbered context + rules<br/>+ last 3 Q&As]
    F --> G{Engine}
    G -->|OpenAI / Ollama| H[Streamed answer with citations]
    G -->|Offline| I[Best-matching sentences]
    H --> J[Groundedness check]
    I --> J
    J --> K[Answer + sources + score + debug panel]
```

## Design decisions and trade-offs

**Why hybrid search instead of only embeddings?**
Keyword search is exact and good at names, IDs and rare terms, but misses paraphrases.
Embeddings capture meaning ("who founded it" ≈ "launched by Harrison Chase") but can miss exact
terms. Using both covers each one's blind spot.

**Why Reciprocal Rank Fusion?**
BM25 scores (unbounded) and cosine similarities (−1 to 1) are on different scales, so adding them
directly is meaningless. RRF uses only each chunk's *rank*: `score = Σ 1 / (60 + rank)`. It needs
no tuning or normalization, and a chunk ranked highly by either method rises to the top.

**Why a lexical hallucination check?**
It runs instantly at no cost and with no extra model: a sentence counts as supported if ≥ 60% of
its key words appear in one retrieved passage. Limitation: it can't catch a paraphrase that
changes the meaning, or a negation ("did" vs "did not"). The production upgrade is an NLI model or
an LLM-as-judge that checks entailment.

**Chunking: 1000 characters, 100 overlap.** Big enough to keep a fact and its context together,
small enough that the top-k chunks fit a small model's context. The overlap keeps sentences that
cross a boundary findable.

**Why local models?** Free, private (documents never leave the machine) and they work without
credits. `qwen2.5:1.5b` runs on an 8 GB laptop with no GPU; the trade-off is speed
(~20–45 s per answer) and weaker non-English output.

**Caching.** Extracted text, chunks and embeddings are cached, so repeat questions on the same
source skip the expensive steps.

**Next steps.** A persistent vector store (FAISS or Chroma) for large document sets, a
cross-encoder re-ranker after fusion, and an evaluation set to measure retrieval hit rate and
answer faithfulness.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Free local AI (optional): install [Ollama](https://ollama.com), then:

```bash
ollama pull qwen2.5:1.5b          # answer model
ollama pull nomic-embed-text      # embeddings for hybrid / semantic search
```

OpenAI (optional): create a `.env` file with

```
OPENAI_API_KEY=sk-...
```

With neither, choose **Offline** in the sidebar: it still answers, by quoting the best-matching
sentences.

## Tech stack

Streamlit · LangChain (loaders, text splitter, OpenAI chat client) · rank_bm25 · Ollama
(`qwen2.5:1.5b`, `nomic-embed-text`) · NumPy · PyPDF2
