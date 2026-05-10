# Arabic Medical RAG System

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)
![Groq](https://img.shields.io/badge/Groq-Llama--3.3-70B-green.svg)
![FAISS](https://img.shields.io/badge/FAISS-VectorStore-yellow.svg)
![Whisper](https://img.shields.io/badge/Whisper-large--v3-orange.svg)
![Memory](https://img.shields.io/badge/Memory-Session--Based-purple.svg)

## Overview
An AI-powered medical Question-Answering system designed for Arabic speakers, leveraging Retrieval-Augmented Generation (RAG) to provide accurate, context-aware medical answers. It uses the **MAQA dataset** (Arabic medical Q&A pairs) as its core knowledge base.

The system offers two deployment options:
- 🖥️ **Streamlit Web App** (`app.py`): Interactive, user-friendly interface with voice input and session memory
- 🔌 **FastAPI Backend** (`main_api.py`): RESTful API for integration with external systems (e.g., Spring Boot, mobile apps)

---

## Key Features
- 🔍 Semantic search with FAISS vector store (276,000+ indexed chunks)
- 🤖 Groq-powered LLM (`llama-3.3-70b-versatile`) for natural, professional Arabic answers
- 🇦🇪 Specialized Arabic text preprocessing (normalization, diacritic removal, smart chunking)
- 🏥 Medical category filtering for more relevant results
- ⚠️ Built-in safety measures (similarity thresholds, mandatory medical disclaimers, emergency warnings)
- 📊 Evaluation tools for testing system performance against ground truth data
- 🧠 **Session-based user memory** — remembers conversation history across turns (sliding window, max 8 turns)
- 🎙️ **Arabic Speech-to-Text** — voice input via `openai/whisper-large-v3` (HuggingFace), forced Arabic transcription

---

## Project Structure
```
Arabic medical RAG System/
├── app.py                      # Streamlit web application (with memory + STT)
├── main_api.py                 # FastAPI backend server
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables (GROQ_API_KEY, HF_TOKEN)
├── data/
│   ├── MAQA_Train.xlsx         # Training dataset (Q&A pairs)
│   ├── MAQA_Test.xlsx          # Test dataset for evaluation
│   └── vector_store/           # FAISS index files (index.faiss, index.pkl)
├── src/
│   ├── __init__.py
│   ├── ingestion/              # Data loading & preprocessing
│   │   ├── __init__.py
│   │   ├── loader.py           # Load Excel datasets (MAQA)
│   │   └── preprocessor.py     # Arabic text cleaning & chunking
│   ├── indexing/               # Embeddings & vector store management
│   │   ├── __init__.py
│   │   └── vector_store.py     # BGE-M3 embeddings, FAISS index creation/loading
│   ├── retrieval/              # Semantic search
│   │   ├── __init__.py
│   │   └── retriever.py        # FAISS similarity search with filtering
│   ├── generation/             # LLM answer generation
│   │   ├── __init__.py
│   │   └── generator.py        # Groq LLM integration, prompt engineering
│   ├── memory/                 # ✨ NEW — Session memory
│   │   ├── __init__.py
│   │   └── memory_manager.py   # UserMemory + MemoryStore (sliding window)
│   ├── stt/                    # ✨ NEW — Arabic Speech-to-Text
│   │   ├── __init__.py
│   │   └── whisper_stt.py      # Whisper-large-v3 wrapper + lazy singleton
│   ├── api/                    # FastAPI backend components
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   └── routes.py       # API endpoints (/ask, /categories) — memory-aware
│   │   └── schemas/
│   │       ├── __init__.py
│   │       └── schemas.py      # Pydantic models (now includes session_id)
│   └── utils/                  # Configuration & utilities
│       ├── __init__.py
│       └── config.py           # Environment variable management
├── tests/
│   ├── __init__.py
│   └── eval_rag.py             # RAG system evaluation script
└── venv/                       # Python virtual environment (excluded from VCS)
```

---

## Technology Stack
| Category | Technology | Purpose |
|----------|------------|---------|
| **Embeddings** | BGE-M3 (BAAI/bge-m3) | High-quality multilingual/Arabic text embeddings |
| **Vector Store** | FAISS (faiss-cpu) | Fast similarity search for retrieved chunks |
| **LLM** | Groq (`llama-3.3-70b-versatile`) | Fast, accurate Arabic text generation |
| **Web Framework** | FastAPI + Uvicorn | RESTful API backend |
| **Frontend** | Streamlit | Interactive web UI |
| **Validation** | Pydantic | API request/response schema validation |
| **Data Processing** | pandas, openpyxl | Excel dataset (MAQA) loading |
| **Text Processing** | camel-tools, nltk, regex | Arabic text normalization |
| **Evaluation** | RAGAS | RAG system performance evaluation |
| **Preprocessing** | langchain-text-splitters | Document chunking |
| **Speech-to-Text** ✨ | Whisper-large-v3 (HuggingFace) | Arabic voice input transcription |
| **Session Memory** ✨ | In-process sliding window | Per-session conversation history |

---

## System Flow

### 1. Data Ingestion Pipeline (One-Time Setup)
```
┌──────────────────┐
│  DataLoader      │
│ (loader.py)      │
└────────┬─────────┘
         │
         ▼
┌──────────────────────────────┐
│  ArabicPreprocessor          │
│ (preprocessor.py)            │
│ • Clean Arabic text          │
│ • Normalize Alef/Yeh         │
│ • Remove Tashkeel            │
│ • Chunk text (1000 chars)    │
└────────┬─────────────────────┘
         │
         ▼
┌──────────────────────────────┐
│  Q&A Pairs (Cleaned & Chunked)│
└────────┬─────────────────────┘
         │
         ▼
┌──────────────────────────────┐
│  VectorStoreManager          │
│ (vector_store.py)            │
│ • BGE-M3 Embeddings          │
│ • FAISS Index Creation       │
└────────┬─────────────────────┘
         │
         ▼
┌──────────────────────────────┐
│  FAISS Vector Store          │
│ (./data/vector_store)        │
│ • 276,000+ chunks            │
└──────────────────────────────┘
```

### 2. Query Flow (Runtime) ✨ Updated
```
User Voice (mic)          User Text Input
      │                         │
      ▼                         │
ArabicWhisperSTT                │
(whisper-large-v3)              │
      │  Arabic text            │
      └──────────┬──────────────┘
                 │
                 ▼
      ┌─────────────────────┐
      │  UserMemory          │
      │  get_context_string()│  ← prior turns (sliding window)
      └────────┬────────────┘
               │ memory_context
               ▼
      ┌─────────────────────────────┐
      │  MedicalRetriever.retrieve() │
      │  • FAISS similarity search   │
      │  • Threshold filtering (≤1.2)│
      └────────┬────────────────────┘
               │ relevant chunks
               ▼
      ┌─────────────────────────────┐
      │  MedicalGenerator.generate() │
      │  • prompt = memory + context │
      │    + question                │
      │  • Groq LLM API call         │
      └────────┬────────────────────┘
               │
               ▼
      ┌─────────────────────────────┐
      │  Final Answer + Disclaimer   │
      └────────┬────────────────────┘
               │
               ▼
      memory.add_turn(question, answer)
```

---

## Key Components
| Component | File Path | Role | Technology |
|-----------|-----------|------|------------|
| **DataLoader** | `src/ingestion/loader.py` | Load MAQA train/test data from Excel | pandas, openpyxl |
| **ArabicPreprocessor** | `src/ingestion/preprocessor.py` | Clean & chunk Arabic text | langchain-text-splitters, regex |
| **SimpleEmbeddings** | `src/indexing/vector_store.py` | Text-to-vector conversion | BGE-M3 (sentence-transformers) |
| **VectorStoreManager** | `src/indexing/vector_store.py` | FAISS index creation/management | FAISS |
| **MedicalRetriever** | `src/retrieval/retriever.py` | Semantic search with filtering | FAISS similarity search |
| **MedicalGenerator** | `src/generation/generator.py` | Generate LLM answers (memory-aware) | Groq llama-3.3-70b |
| **UserMemory** ✨ | `src/memory/memory_manager.py` | Per-session sliding-window history | Python deque |
| **MemoryStore** ✨ | `src/memory/memory_manager.py` | Singleton session store | In-process dict (Redis-ready) |
| **ArabicWhisperSTT** ✨ | `src/stt/whisper_stt.py` | Voice → Arabic text | Whisper-large-v3 (HuggingFace) |
| **FastAPI App** | `main_api.py` | RESTful API backend | FastAPI, Uvicorn |
| **API Routes** | `src/api/routes/routes.py` | `/ask`, `/categories` (session-aware) | FastAPI |
| **API Schemas** | `src/api/schemas/schemas.py` | Request/response models (+ session_id) | Pydantic |
| **Streamlit App** | `app.py` | Interactive UI with voice + memory | Streamlit |
| **Evaluator** | `tests/eval_rag.py` | System performance evaluation | pandas, RAG components |

---

## Installation & Setup

### Prerequisites
- Python 3.12+
- Virtual environment (venv/conda)
- Groq API key ([get from Groq Console](https://console.groq.com/))
- HuggingFace token (for BGE-M3 and Whisper model access)

### Step 1: Create & Activate Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here
EMBEDDING_MODEL=BAAI/bge-m3
VECTOR_STORE_PATH=./data/vector_store
```

---

## Running the System

### Option 1: Streamlit Web App
```bash
streamlit run app.py
# Opens automatically at http://localhost:8501
```

### Option 2: FastAPI Backend
```bash
uvicorn main_api:app --host 0.0.0.0 --port 8000 --reload
# API documentation available at http://localhost:8000/docs
```

---

## API Reference (FastAPI)

### Endpoints
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/api/categories` | GET | List all medical categories in the dataset |
| `/api/ask` | POST | Submit a medical question and get an answer |

### Request Schema (POST /api/ask)
```json
{
  "question": "ما أسباب الصداع النصفي؟",
  "category": "الصداع",
  "top_k": 3,
  "session_id": "abc123"
}
```
> `session_id` is optional on the first request. The server creates one and returns it. Send it back on every subsequent request to maintain conversation memory.

### Response Schema
```json
{
  "answer": "أسباب الصداع النصفي تشمل... تنبيه: هذه المعلومات للاسترشاد فقط ويجب استشارة طبيب مختص.",
  "category": "الصداع",
  "session_id": "abc123",
  "sources": [
    {
      "sourceQuestion": "ما هي أسباب الصداع النصفي؟",
      "sourceAnswer": "أسباب الصداع النصفي...",
      "sourceCategory": "الصداع",
      "rerankScore": 0.82
    }
  ]
}
```

### Example — First Request (no session)
```bash
curl -X POST "http://localhost:8000/api/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "ما أسباب الصداع النصفي؟",
    "category": "الصداع",
    "top_k": 3
  }'
```

### Example — Follow-up Request (with session)
```bash
curl -X POST "http://localhost:8000/api/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "وما هو علاجه؟",
    "session_id": "abc123"
  }'
```

---

## Configuration
All configuration is managed in `src/utils/config.py`:
```python
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    HF_TOKEN = os.getenv("HF_TOKEN")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "./data/vector_store")
    TRAIN_DATA_PATH = "data/MAQA_Train.xlsx"
    TEST_DATA_PATH = "data/MAQA_Test.xlsx"
```

---

## User Memory — How It Works

Each user session gets a `UserMemory` object (identified by `session_id`) that holds up to **8 conversation turns** in a sliding window (`collections.deque`). Older turns are automatically dropped when the window is full to avoid prompt overflow.

Before each LLM call, the memory is serialised to a compact Arabic string and prepended to the context:

```
### سياق المحادثة السابقة:
- المستخدم سأل: ما أسباب الصداع النصفي؟
  أجبت: أسباب الصداع النصفي تشمل عدة عوامل...
```

After the answer is returned, the new turn is saved with `memory.add_turn(question, answer)`.

**Storage backend:** In-process Python dict (suitable for single-server deployments). For production multi-worker setups, replace `MemoryStore._sessions` with a **Redis** client — the interface stays identical.

---

## Arabic Speech-to-Text — How It Works

Voice input is handled by `ArabicWhisperSTT` (`src/stt/whisper_stt.py`), wrapping `openai/whisper-large-v3` via HuggingFace Transformers.

```
st.audio_input()  →  raw PCM bytes (int16, 16 kHz)
        │
        ▼
transcribe_bytes()
  • normalise int16 → float32 [-1, 1]
  • write to temp WAV
  • Whisper pipeline (chunk_length_s=30, language="arabic")
  • delete temp file
        │
        ▼
   Arabic text  →  pre-fills chat input
```

The model is loaded **once** as a lazy singleton (`get_stt(hf_token)`), so the ~3 GB weights are not reloaded on every Streamlit rerun.

> **Hardware note:** `whisper-large-v3` runs on CPU but is slow (~10–30 s/query). For faster inference, use a GPU or swap to `openai/whisper-medium` (lighter, still strong Arabic accuracy).

---

## Safeguards & Safety Measures
1. **Similarity Threshold**: L2 distance ≤ 1.2 filters irrelevant chunks to prevent noise
2. **Medical Persona Prompt**: LLM acts as a professional doctor, structured bullet-point answers
3. **Context Adherence**: Strictly uses only retrieved context, no hallucinations
4. **Emergency Warnings**: Automatic alerts for severe symptoms (bleeding, breathing difficulty, etc.)
5. **Mandatory Disclaimer**: Every answer ends with: _"تنبيه: هذه المعلومات للاسترشاد فقط ويجب استشارة طبيب مختص."_
6. **Lazy Loading**: FastAPI and Streamlit load heavy models on first use, not at startup
7. **Memory Truncation** ✨: Answers stored in memory are trimmed to 400 chars to prevent prompt overflow

---

## Arabic Text Processing
- **Alef Normalization**: `إأآ` → `ا`
- **Yeh Normalization**: `ى` → `ي`
- **Diacritic Removal**: Removes Tashkeel (ُ ِ َ etc.)
- **Chunking Strategy**: 1000 chars/chunk with 100 char overlap, preserves Arabic punctuation (، ؟ !)

---

## Evaluation
Run the evaluation script to test system performance against the MAQA test set:
```bash
python tests/eval_rag.py
```
- Evaluates the first 20 test samples by default
- To evaluate more samples, modify `test_df.head(20)` in `tests/eval_rag.py`
- Results are saved to `data/evaluation_results.csv` for comparison with ground truth answers

---

## Troubleshooting
| Issue | Solution |
|-------|----------|
| **Windows Access Violation** | Uses custom `SimpleEmbeddings` wrapper instead of `langchain-huggingface` to avoid crashes |
| **No Results Found** | Check for typos, increase `top_k`, or verify data exists in MAQA dataset |
| **CUDA Out of Memory** | System uses batch indexing (1000 chunks) to prevent memory issues |
| **API Model Loading Slow** | FastAPI uses lazy initialization (models load on first request, not startup) |
| **"I don't know" response** | Check question spelling (e.g., أعراض vs اغراض), verify data exists in training set |
| **Whisper loads slowly** ✨ | Normal on first load (~3 GB). Subsequent calls reuse the singleton. Use GPU or `whisper-medium` for speed |
| **Memory not persisting across server restarts** ✨ | Expected — swap `MemoryStore` backend to Redis for durable sessions |
| **Voice not recognised** ✨ | Ensure microphone permissions are granted; speak clearly in Modern Standard Arabic |

---

## License & Disclaimer
This project is for educational and research purposes only. **Always consult a qualified medical professional for health advice.**

**Disclaimer**: This system is not a substitute for professional medical diagnosis, treatment, or emergency care. In case of medical emergencies, contact your local emergency services immediately."# updated_medical_arabic_rag" 
