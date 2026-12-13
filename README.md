# 🌎 RAG Chatbot — Latin America Shares

Chatbot with a RAG architecture (Retrieval-Augmented Generation) for Latin America Shares.  
It uses the chunking and embeddings logic from the professor's project and the visual interface developed by the team.

---

## Project Structure

```
proyecto_final/
├── app.py                        # Flask server
├── requirements.txt
├── ejecutar_linux_mac.sh
├── ejecutar_windows.bat
├── data/
│   ├── raw/                      # Source documents (.txt, .pdf, .docx)
│   └── processed/
│       ├── chunks.jsonl          # Generated chunks
│       └── embeddings.npy        # NumPy embeddings
├── indexes/
│   └── faiss.index               # FAISS index
├── scripts/
│   ├── build_knowledge_base.py   # Generates chunks + embeddings + FAISS
│   ├── download_models.py        # Downloads every model to the local cache
│   └── evaluate.py               # Measures answers and refusals on a question set
├── src/rag/
│   ├── text_cleaner.py           # Text cleaning
│   ├── chunker.py                # Semantic chunking
│   ├── document_loader.py        # Loads .txt, .pdf, .docx files
│   ├── embeddings.py             # Multilingual embeddings
│   ├── vector_store.py           # FAISS index
│   ├── config.py                 # Models, thresholds and paths (overridable with env vars)
│   ├── retriever.py              # Dense search, reranking and relevance gate
│   ├── generator.py              # Grounded generation with Qwen
│   ├── verifier.py               # Sentence-level support check (NLI)
│   └── pipeline.py               # Full pipeline
├── tests/
│   ├── eval_questions.jsonl      # In-domain, out-of-domain and follow-up questions
│   └── test_offline.py           # Unit tests that need no model download
├── static/
│   ├── css/styles.css            # Latin America Shares purple color palette
│   └── js/chat.js
└── templates/
    └── index.html
```

---

## How to Run

### Requirements

- Python 3.10 or newer
- About 10 GB of free RAM while the chatbot is running
- About 7 GB of disk space for the models, which are downloaded only on the first run
- Internet connection on the first run (later runs work offline)

The run scripts create a virtual environment, install the dependencies, download the models, build the knowledge base and start the server. The first run can take several minutes.

### Linux / macOS

```bash
chmod +x ejecutar_linux_mac.sh
./ejecutar_linux_mac.sh
```

### Windows

```bash
ejecutar_windows.bat
```

Then open: **http://127.0.0.1:5000**

---

## Adding Documents

Place your `.txt`, `.pdf`, or `.docx` files inside `data/raw/` and run again:

```bash
python scripts/build_knowledge_base.py --download-model
```

Documents written as titled sections (an UPPERCASE title line or a markdown heading followed by its text) get one chunk per section.

---

## How the Chatbot Avoids Inventing Answers

1. **One chunk per section.** Each titled section of the source document becomes its own chunk, so every embedding is about a single topic. Instructions for the chatbot (tone, rules, donations) are not indexed.
2. **Dense search + reranker.** `multilingual-e5-small` finds candidates and the cross-encoder `bge-reranker-v2-m3` scores each (question, chunk) pair.
3. **Relevance gate.** If the best reranker score is below `RAG_RERANK_MIN_SCORE`, the bot answers with the "no information" message and the LLM is never called.
4. **Strict generation.** `Qwen2.5-1.5B-Instruct` with greedy decoding receives only the selected chunks and must reply `SIN_INFORMACION` when they do not contain the answer.
5. **Sentence verification.** A multilingual NLI model removes every sentence of the answer that the chunks do not support. If nothing is left, the bot answers with the "no information" message.
6. **Sources.** Each answer shows the sections it came from.

## Conversation Memory

The browser keeps the conversation for the whole session (it survives a page reload and is cleared with the clear button or when the tab closes) and sends the last 10 exchanges with each message.

When there is earlier conversation, the LLM first rewrites the new message as a question that stands alone, for example "¿Y cuánto dura?" after talking about DESKUBRE becomes "¿Cuánto dura DESKUBRE?". That rewritten question is used to search, and the model also sees the last exchanges so it knows what the user means. Earlier answers are never a source of facts: the prompt says so, and the verifier checks every sentence only against the retrieved chunks. If the rewrite fails, the search falls back to the user's previous question plus the new one.

---

## Evaluation

```bash
python -m unittest discover -s tests -v        # logic tests, no models needed
python scripts/evaluate.py --calibrate         # best retrieval score per question + suggested threshold
python scripts/evaluate.py --output eval_results.json
```

`tests/eval_questions.jsonl` contains in-domain questions with the facts each answer must include, out-of-domain questions that must be refused, follow-ups and fixed answers. The summary reports the pass rate per category, false refusals and answers given outside the knowledge base.

### Results

Same 78 questions, run on CPU (4 cores, 15 GB RAM):

| Category | Before (`main`) | After |
|---|---|---|
| In-domain answered correctly | 10/30 | 28/30 |
| Follow-ups answered correctly | 5/22 | 21/22 |
| Fixed answers | 4/4 | 4/4 |
| Out-of-domain refused | 15/22 | 22/22 |
| **Total** | **34/78 (44 %)** | **75/78 (96 %)** |
| Answers invented outside the knowledge base | 9 | 0 |
| In-domain questions refused | 23 | 2 |
| Average time per answer | 8 s | 15 s |

Before, for example, "¿Cuántos años tiene Eduardo?" got "Carolina Ruiz Herrera y Eduardo Del Castillo tienen 39 años de edad." Now it gets the "no information" message.

To compare with a previous version, check it out and run the new script inside it:

```bash
git checkout main
git show fix/grounded-answers:scripts/evaluate.py > scripts/evaluate_new.py
git show fix/grounded-answers:tests/eval_questions.jsonl > eval_questions_new.jsonl
python scripts/evaluate_new.py --questions eval_questions_new.jsonl --output eval_before.json
rm scripts/evaluate_new.py eval_questions_new.jsonl
```

---

## Configuration

Every value in `src/rag/config.py` can be overridden with an environment variable, for example:

```bash
RAG_RERANK_MIN_SCORE=0.3 python app.py
RAG_USE_VERIFIER=0 python app.py               # lighter, uses a lexical check instead of NLI
RAG_REWRITE_FOLLOWUPS=0 python app.py          # skip rewriting follow-ups (faster, weaker memory)
RAG_HISTORY_TURNS=5 python app.py              # earlier exchanges the model sees (default 3)
RAG_GENERATION_MODEL=Qwen/Qwen2.5-3B-Instruct python scripts/download_models.py
```

After changing `RAG_EMBEDDING_MODEL`, rebuild the knowledge base. The index stores which embedding model built it and the app refuses to start with a mismatched index.

---

## Features

- **Section-based chunking** with a paragraph-based fallback for documents without titles
- **Multilingual embeddings** using `intfloat/multilingual-e5-small`
- **FAISS index** with cosine similarity
- **Cross-encoder reranking** and a relevance gate before generation
- **Qwen2.5-1.5B-Instruct generation** with a strict, grounded prompt
- **NLI verification** of every sentence in the answer
- **Conversation memory** that rewrites follow-up questions before searching
- **Evaluation script** with in-domain, out-of-domain and follow-up questions
- **Purple UI** based on the visual identity of Latin America Shares
