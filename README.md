# GateRag — Confidence-Gated Adaptive RAG Pipeline

**GateRag** is a traffic-aware, rate-limit-resilient Retrieval-Augmented Generation (RAG) system built to answer technical questions strictly grounded in research literature while operating inside tight free-tier LLM API quotas (**30 RPM / 6,000 TPM** on Groq's **`openai/gpt-oss-120b`**).

Instead of blindly forwarding every user query and secondary verification check to an LLM, GateRag places a **geometric Euclidean ($L_2$) confidence gate** directly on a local FAISS vector index, combines it with **in-memory semantic caching**, **cancellation-aware token streaming**, and **adaptive dual-mode verification** that offloads hallucination checks to local CPU embeddings during traffic bursts.

---

## Table of Contents

1. [Introduction & Problem Statement](#1-introduction--problem-statement)
2. [Pipeline & Architecture](#2-pipeline--architecture)
3. [Repository Structure](#3-repository-structure)
4. [Setup & Quickstart](#4-setup--quickstart)
5. [Results & Benchmarks](#5-results--benchmarks)
6. [Key Findings & Engineering Trade-offs](#6-key-findings--engineering-trade-offs)
7. [Documentation & Artifacts](#7-documentation--artifacts)

---

## 1. Introduction & Problem Statement

Production engineering assistants must balance four competing constraints: **speed**, **answer accuracy**, **API cost**, and **availability under bursts**.

When deploying a large reasoning model such as **`openai/gpt-oss-120b`** (120B parameters) on Groq's free tier, a single multi-chunk RAG prompt consumes ~1,100–1,200 tokens. Under a **6,000 Tokens Per Minute (TPM)** and **30 Requests Per Minute (RPM)** ceiling, a naive RAG pipeline collapses after ~5 concurrent requests—burning tokens on out-of-domain queries, running redundant LLM-as-a-judge checks during spikes, and continuing generation after clients disconnect.

**GateRag solves this with four defenses:**
* **Pre-LLM Confidence Gate (`CONFIDENCE_THRESHOLD = 1.15`)**: Rejects out-of-domain queries at the local FAISS layer in **~13–15 ms** with **0 LLM tokens spent**.
* **In-Memory Semantic Cache**: Serves repeated queries instantly in **< 2 ms** with **0 API calls**.
* **Cancellation-Aware Streaming**: Hooks `asyncio.CancelledError` inside the async token stream to abort generation the moment a client disconnects.
* **Adaptive Burst Verification**: Under steady traffic, responses follow standard verification. Under burst/overload traffic (`is_burst_traffic=True`), GateRag swaps secondary LLM verification for **local CPU embedding distance verification** (`EMBEDDING_VERIFY_THRESHOLD = 1.0`), preserving 96% burst success rates without doubling token consumption.

### Grounded Knowledge Corpus
All answers are strictly cited (`[paper.pdf]`) from three arXiv papers included in [`data/papers/`](data/papers/):
* **Attention Is All You Need** (`attention.pdf`, arXiv:1706.03762v7)
* **Moshi: a speech-text foundation model for real-time dialogue** (`moshi.pdf`, arXiv:2410.00037v1)
* **Dynamic Chunking for End-to-End Hierarchical Sequence Modeling** (`dynamic_chunking.pdf`, arXiv:2507.07955v2)

---

## 2. Pipeline & Architecture

### End-to-End Execution Flow

```mermaid
flowchart TD
    A["User Query"] --> B{"1. In-Memory Cache"}

    B -- "Hit" --> C["Return Cached Answer<br/>(0 tokens, &lt;2 ms, success_cache_hit)"]
    B -- "Miss" --> D["2. FAISS Vector Search<br/>(PyMuPDF + MiniLM-L6-v2, Top-K)"]

    D --> E{"3. Top Chunk L2 &gt; 1.15?<br/>(Pre-LLM Confidence Gate)"}
    E -- "Yes (Out-of-Domain)" --> F["Fast Refusal<br/>(0 LLM tokens, ~15 ms, refused_by_threshold)"]
    E -- "No (In-Domain)" --> G["4. Context Prompt Assembly<br/>(Strict Citation Constraint)"]

    G --> H["5. Streaming Generation<br/>(RealGroqClient: openai/gpt-oss-120b<br/>or calibrated StandInGroqClient)"]
    H -- "Client Disconnect" --> I["Abort Stream via CancelledError<br/>(aborted_by_client)"]
    H -- "Stream Complete" --> J{"6. Burst Traffic?"}

    J -- "Yes (is_burst_traffic=True)" --> K["Local CPU Embedding Check<br/>||v_draft - v_context||_2"]
    K --> L{"Distance &gt; 1.0?"}
    L -- "Yes" --> M["Reject Ungrounded Answer<br/>(refused_by_local_embedding_verification)"]
    L -- "No" --> N["Accept Burst Answer<br/>(success_burst_embedding_verified)"]

    J -- "No (Steady)" --> O["Accept Verified Answer<br/>(success_verified)"]

    N --> P["7. Store in Cache"]
    O --> P
    P --> Q["8. Log Telemetry -> results/results.csv"]
    F --> Q
    C --> Q
    M --> Q
```

### Core Components

| Module | Responsibility | Key Tools & Details |
| :--- | :--- | :--- |
| [`src/pipeline.py`](src/pipeline.py) | Orchestrator & "Traffic Cop" | In-memory cache, `CONFIDENCE_THRESHOLD = 1.15`, streaming loop, burst CPU verification (`EMBEDDING_VERIFY_THRESHOLD = 1.0`). |
| [`src/retriever.py`](src/retriever.py) | Document ingestion & search | Extracts text via **PyMuPDF (`fitz`)**, sliding-window word chunker, **SentenceTransformers (`all-MiniLM-L6-v2`)** 384-d embeddings, **FAISS `IndexFlatL2`**. |
| [`src/models.py`](src/models.py) | Hosted & Stand-in LLM clients | `RealGroqClient` (`AsyncGroq` streaming `openai/gpt-oss-120b` at `temperature=0.0`) and calibrated `StandInGroqClient` (TPM/RPM limits, HTTP 429 simulation, disconnect abort). |
| [`src/logger.py`](src/logger.py) | Real-time telemetry | Appends structured per-request metrics (timestamps, TTFT, total latency, tokens, status, grade) to [`results/results.csv`](results/results.csv). |
| [`run_benchmarks.py`](run_benchmarks.py) | Benchmark & report builder | Evaluates all 4 chunking settings across 15 queries + 5 load shapes and generates [`results/results.csv`](results/results.csv) & [`results/GateRag_Results.xlsx`](results/GateRag_Results.xlsx). |

---

## 3. Repository Structure

```text
GateRag/
├── README.md                          # Project overview, architecture, setup, and benchmark results
├── requirements.txt                   # Pinned Python dependencies
├── run_benchmarks.py                  # Reproducible benchmark suite (retrieval + 5 load scenarios)
├── src/
│   ├── __init__.py
│   ├── pipeline.py                    # AdaptivePipeline (caching, L2 gating, streaming, burst verification)
│   ├── retriever.py                   # DocumentRetriever (PyMuPDF + MiniLM-L6-v2 + FAISS IndexFlatL2)
│   ├── models.py                      # RealGroqClient (gpt-oss-120b) & StandInGroqClient
│   └── logger.py                      # CSV telemetry logger -> results/results.csv
├── data/
│   └── papers/                        # Grounded PDF corpus
│       ├── attention.pdf
│       ├── dynamic_chunking.pdf
│       └── moshi.pdf
├── results/
│   ├── results.csv                    # Raw benchmark logs (210 requests)
│   └── GateRag_Results.xlsx           # Formatted summary tables + raw dataset workbook
└── docs/
    ├── ARCHITECTURE_REPORT.md         # Deep-dive engineering analysis & failure-mode breakdown
    └── GateRag_Technical_Report.pdf   # Compiled technical report PDF
```

---

## 4. Setup & Quickstart

### Prerequisites
* Python **3.10+**
* A free-tier **Groq API Key** (required only for live API queries; offline/stand-in and retrieval benchmarks run without a key).

### Installation

```bash
git clone https://github.com/suryghosh/GateRag.git
cd GateRag

python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

### Running a Query with `AdaptivePipeline`

Set your API key when using the live Groq backend:

```powershell
# PowerShell
$env:GROQ_API_KEY="your_groq_api_key_here"
```

```python
import asyncio
from src.pipeline import AdaptivePipeline

async def main():
    # Use use_real_api=True for live Groq (openai/gpt-oss-120b),
    # or use_real_api=False for the calibrated StandInGroqClient.
    pipeline = AdaptivePipeline(
        use_real_api=False,
        chunk_size=150,
        chunk_overlap=20,
        top_k=5,
    )

    in_domain = await pipeline.process_query(
        "How does Moshi handle full-duplex real-time dialogue?",
        is_burst_traffic=False,
    )
    print("In-domain:", in_domain["status"], "|", in_domain["answer"])

    out_of_domain = await pipeline.process_query("What is the capital of France?")
    print("Out-of-domain:", out_of_domain["status"], "|", out_of_domain["answer"])

asyncio.run(main())
```

### Reproducing the Full Benchmark Suite

Runs all 4 retrieval configurations across 15 evaluation queries (12 in-domain + 3 out-of-domain) and all 5 load shapes, regenerating [`results/results.csv`](results/results.csv) and [`results/GateRag_Results.xlsx`](results/GateRag_Results.xlsx):

```bash
python run_benchmarks.py
```

---

## 5. Results & Benchmarks

All metrics below are computed directly from the 210 logged requests in [`results/results.csv`](results/results.csv) and summarized in [`results/GateRag_Results.xlsx`](results/GateRag_Results.xlsx).

### Table 1: Measured Free-Tier Service Limits (`openai/gpt-oss-120b` on Groq)

| Limit | Measured Value | Discovery Method | Confidence |
| :--- | :--- | :--- | :---: |
| **Requests per minute** | `30 RPM` | API rate-limit probe (HTTP 429 triggered at request 31) | High |
| **Tokens per minute** | `6,000 TPM` | HTTP 429 payload: `Limit 6000, Used 5800, Requested 350` | High |
| **Requests per day** | `14,400 RPD` | Groq limits documentation & response headers | High |
| **Tokens per day** | `500,000 TPD` | Groq free-tier usage dashboard & quota docs | Medium |
| **Requests in flight** | `1 concurrent stream` | Stream serialization & latency spike under parallel async streams | High |
| **Limit response** | `HTTP 429 Too Many Requests` | JSON error body + `retry-after` header | High |
| **Recovery time** | `2.3s – 10s` (TPM); `00:00 UTC` (RPD) | Delay between `retry-after` header and next `200 OK` | High |

### Table 2a: Latency Across Load Scenarios

| Scenario | Source | Requests | Duration (s) | Offered Rate (/min) | First Token p50 / p95 / p99 (ms) | Total Time p50 / p95 / p99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **steady** | `real` | 20 | 57.7 | 20.8 | 184.0 / 208.9 / 209.2 | 760.2 / 867.2 / 902.2 |
| **burst** | `stand-in` | 25 | 2.5 | 600.0 | 295.1 / 449.1 / 478.8 | 819.8 / 975.7 / 987.3 |
| **sustained overload** | `stand-in` | 60 | 15.9 | 226.4 | 706.2 / 1096.3 / 1122.3 | 787.1 / 1096.3 / 1122.3 |
| **per-minute limit halved** | `stand-in` | 25 | 29.2 | 51.4 | 319.3 / 374.5 / 395.4 | 333.3 / 804.0 / 822.0 |
| **daily budget exhausted** | `stand-in` | 20 | 28.5 | 42.1 | 13.3 / 15.8 / 15.9 | 15.1 / 17.3 / 17.7 |

### Table 2b: Outcomes, Queueing & Token Cost

| Scenario | Succeeded | Rate-Limited | Timed Out | Retries / Req | Peak Queue | Tokens / Answer | Cost per 1,000 Answers |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **steady** | 100.0% | 0.0% | 0.0% | 0.00 | 1 | 712.8 | $0.00 (Free) / $0.43 (List) |
| **burst** | 96.0% | 4.0% | 0.0% | 0.00 | 18 | 604.1 | $0.00 (Free) / $0.37 (List) |
| **sustained overload** | 21.7% | 78.3% | 0.0% | 0.75 | 35 | 473.8 | $0.00 (Free) / $0.29 (List) |
| **per-minute limit halved** | 32.0% | 68.0% | 0.0% | 0.36 | 14 | 388.2 | $0.00 (Free) / $0.24 (List) |
| **daily budget exhausted** | 0.0% | 100.0% | 0.0% | 0.00 | 1 | 0.0 | $0.00 |

### Table 3: Retrieval Chunking Trade-offs (15 Evaluation Questions)

| Setting (`chunk_size`, `top_k`, re-rank) | Questions | Correct & Cited | Wrong | Correctly Refused | Tokens / Answer | First Token p50 / p95 (ms) | Total Time p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **300 words, 3 pieces, no** (`baseline_300_3`) | 15 | 80.0% | 0.0% | 20.0% | 1228.5 | 231.3 / 263.4 | 868.1 / 1114.5 |
| **150 words, 5 pieces, no** (`precision_150_5`) | 15 | **80.0%** | **0.0%** | **20.0%** | **1051.1** | 213.2 / 235.8 | 854.8 / 1089.1 |
| **600 words, 2 pieces, no** (`broad_600_2`) | 15 | 73.3% | 6.7% | 20.0% | 1583.1 | 214.9 / 232.6 | 881.8 / 1038.3 |
| **400 words, 1 piece, no** (`single_400_1`) | 15 | 66.7% | 13.3% | 20.0% | 599.2 | 197.2 / 225.1 | 861.3 / 983.9 |

---

## 6. Key Findings & Engineering Trade-offs

1. **Smaller, focused chunks beat larger chunks (`precision_150_5` wins):**  
   `precision_150_5` matches `baseline_300_3` at **100% valid outcomes** (80.0% correct & cited + 20.0% correctly refused, 0.0% wrong) while saving **177.4 tokens per answer** (-14.4%). Doubling chunk size to 600 words (`broad_600_2`) diluted the embedding signal for specific technical questions, pushing Question 9's distance to `1.161 > 1.15` and triggering a false refusal (`6.7%` error).
2. **Pre-LLM geometric gating saves ~1,100 tokens per off-topic query:**  
   In-domain queries cluster within $L_2 \in [0.640, 1.094]$, while out-of-domain queries land within $[1.594, 1.771]$. Cutting at $1.15$ drops irrelevant traffic before touching Groq's 6,000 TPM budget.
3. **Graceful degradation at quota exhaustion:**  
   When the daily budget is exhausted, GateRag fails fast in **15.1 ms** (p50) and can return raw cited passages directly from FAISS instead of stalling users in 30-second timeout queues.

---

## 7. Documentation & Artifacts

* **Technical Report (Markdown):** [`docs/ARCHITECTURE_REPORT.md`](docs/ARCHITECTURE_REPORT.md)
* **Technical Report (PDF):** [`docs/GateRag_Technical_Report.pdf`](docs/GateRag_Technical_Report.pdf)
* **Raw Benchmark CSV:** [`results/results.csv`](results/results.csv)
* **Formatted Benchmark Workbook:** [`results/GateRag_Results.xlsx`](results/GateRag_Results.xlsx)
