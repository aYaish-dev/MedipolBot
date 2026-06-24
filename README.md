# MedipolBot

MedipolBot is a local Retrieval-Augmented Generation (RAG) assistant for Istanbul Medipol University student questions. It answers from official public Medipol sources, shows citations, and compares grounded RAG answers against a vanilla local LLM baseline.

Verified locally on 2026-06-10 with:

- Python 3.14.4
- Ollama `mistral:latest`
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- FAISS vector index with 10 official sources and 95 chunks

## Project Goal

General LLMs can answer university-specific questions with generic or unsupported information. MedipolBot reduces that risk by retrieving relevant passages from official Medipol documents before generating an answer.

The project demonstrates:

- Official source collection from public Medipol pages and PDFs
- Text extraction, chunking, multilingual embeddings, and FAISS indexing
- Local generation with Mistral through Ollama
- Source-cited answers in a Streamlit interface
- A baseline comparison against vanilla Mistral without retrieval
- A 20-question evaluation set for final reporting

## Architecture

```text
Official Medipol pages/PDFs
        |
        v
medipolbot.ingest
  - download/cache sources
  - extract text with BeautifulSoup and pypdf
  - chunk text with LangChain text splitters
  - embed with sentence-transformers
        |
        v
FAISS index in data/index/
        |
        v
medipolbot.rag
  - retrieve top-k chunks
  - rerank with light lexical/domain scoring
  - build focused context snippets
  - answer with Ollama Mistral
        |
        v
Streamlit app + evaluation CSV
```

## Repository Layout

```text
app.py                                      Streamlit UI
requirements.txt                           Python dependencies
data/sources.yaml                          Official source inventory
data/raw/                                  Cached downloaded PDFs, ignored by Git
data/index/                                FAISS index, ignored by Git
evaluation/questions.csv                   20-question test set
evaluation/results/                        Generated evaluation outputs, ignored by Git
medipolbot/config.py                       Environment defaults
medipolbot/ingest.py                       Source loading and indexing
medipolbot/rag.py                          Retrieval, reranking, prompting, safety guard
medipolbot/evaluate.py                     RAG vs vanilla baseline evaluation
tests/                                     Unit tests
presentation/MedipolBot_Project_Presentation.ipynb
```

## Setup

Create and activate the environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If a machine has trouble installing the ML stack on Python 3.14, use Python 3.12 instead:

```powershell
& "C:\Users\abdal\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check Ollama:

```powershell
ollama list
ollama pull mistral
```

If the default Ollama server on port `11434` is not responding, start a temporary server on another port:

```powershell
$env:OLLAMA_HOST = "127.0.0.1:11435"
ollama serve
```

In a second terminal, point the project to that server:

```powershell
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11435"
```

## Build The Index

Run ingestion after setup:

```powershell
python -m medipolbot.ingest --sources data/sources.yaml --index-dir data/index
```

Expected current result:

```text
sources loaded: 10/10
chunks indexed: 95
```

The generated files in `data/index/` are ignored by Git because they can be rebuilt from `data/sources.yaml`.

## Run The App

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, usually:

[http://localhost:8501/](http://localhost:8501/)

The app has three modes:

- `MedipolBot RAG`: retrieves official Medipol context and cites sources.
- `Vanilla Mistral`: asks the same model with no retrieved documents.
- `Compare`: shows both answers side by side for the final presentation demo.

Good demo questions:

- `What office manages student registration and personal academic records?`
- `Does tuition fee cover summer school?`
- `How many ECTS credits are required for the Midwifery bachelor's degree?`
- `How many ECTS credits are required for the School of Medicine diploma?`
- `Where can candidates inspect quotas and fee information?`
- `What is the cafeteria menu for next Friday?`

## Evaluate

Run the full evaluation:

```powershell
python -m medipolbot.evaluate --questions evaluation/questions.csv --out evaluation/results/results.csv
```

Run a quick smoke evaluation:

```powershell
python -m medipolbot.evaluate --questions evaluation/questions.csv --out evaluation/results/smoke.csv --limit 2
```

The output CSV includes:

- `rag_answer`
- `rag_sources`
- `rag_contexts`
- `baseline_answer`
- `hallucination_flag`
- `manual_correctness_notes`

RAGAS can be attempted with:

```powershell
python -m medipolbot.evaluate --questions evaluation/questions.csv --out evaluation/results/results.csv --ragas
```

If no compatible judge model is configured, the script saves a RAGAS error file and still keeps the manual-review evaluation CSV.


## Configuration

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_MODEL` | `mistral:latest` | Local generation model |
| `OLLAMA_BASE_URL` | empty | Custom Ollama API URL |
| `EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Multilingual embedding model |
| `EMBEDDING_DEVICE` | empty | Optional `cpu` or `cuda` override |
| `TOP_K` | `5` | Number of retrieved source chunks |

## Current Readiness Checklist

- Dependencies install successfully in `.venv`.
- All configured official sources are reachable.
- Ingestion loads all 10 sources.
- FAISS index builds successfully.
- Streamlit app runs locally.
- RAG mode gives cited answers.
- Compare mode demonstrates RAG vs vanilla baseline.
- Personal password questions are refused.
- Tests pass with `pytest`.
- Full evaluation CSV can be regenerated.

## Known Limitations

- The source set is intentionally small for a course project demo.
- Some Medipol pages are dynamic web pages, so extracted text quality depends on the public HTML.
- RAGAS scoring is optional because local judge-model setup can vary.
- The system is not connected to private MEBIS data and should not answer private account questions.
- Official policies may change, so the index should be rebuilt before the final submission or demo.

## Useful Commands

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python -m medipolbot.ingest --sources data/sources.yaml --index-dir data/index
python -m medipolbot.evaluate --questions evaluation/questions.csv --out evaluation/results/results.csv
streamlit run app.py
```
