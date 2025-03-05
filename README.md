# Code Assistant — Domain-Specific AI for Your Codebase

A production-ready pipeline that fine-tunes **CodeLlama-7B-Instruct** on your proprietary Python codebase using QLoRA, then serves the model as an **OpenAI-compatible REST API** that integrates directly with **Continue.dev** in VS Code for intelligent autocomplete and chat that understands your internal conventions, ORM patterns, and business logic.

---

## Architecture

```
Your Python Codebase
        │
        ▼
┌─────────────────────┐
│  data_prep/         │  ast-based extraction
│  extract_pairs.py   │──► raw_pairs.jsonl
│  clean_dataset.py   │──► clean_pairs.jsonl
│  format_dataset.py  │──► train.jsonl / eval.jsonl
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  training/          │  HuggingFace + PEFT + TRL
│  train.py           │  QLoRA on CodeLlama-7B
│  evaluate.py        │──► LoRA adapters (~100 MB)
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  serving/           │  FastAPI
│  server.py          │  OpenAI-compatible API
│  model_loader.py    │  /v1/chat/completions
└────────┬────────────┘  /v1/completions (FIM)
         │               /v1/models
         ▼               /health
┌─────────────────────┐
│  VS Code            │
│  Continue.dev       │  Chat + Tab Autocomplete
│  config.json        │  using internal patterns
└─────────────────────┘
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (extract → clean → format → train → serve)
bash scripts/run_pipeline.sh

# 3. Test the API
python scripts/test_endpoint.py
```

To skip training (use pre-trained adapters):
```bash
bash scripts/run_pipeline.sh --skip-training
```

---

## How It Integrates with VS Code

1. **Install the Continue.dev extension** in VS Code (search for "Continue" in the Extensions marketplace).

2. **Copy the config file:**
   ```bash
   cp continue_config/config.json ~/.continue/config.json
   ```

3. **Start the model server:**
   ```bash
   uvicorn serving.server:app --host 0.0.0.0 --port 8080
   ```

4. **Open VS Code.** Continue.dev will automatically connect to `http://localhost:8080/v1`.

   - **Chat:** Press `Cmd+L` / `Ctrl+L` and ask questions about your codebase.
   - **Autocomplete:** Start typing — the fine-tuned model suggests completions using your internal patterns.
   - **Dual models:** GPT-4 is available for general questions; the internal model for codebase-specific work.

---

## Training on Your Own Codebase

Point the extractor at any Python directory:

```bash
python -m data_prep.extract_pairs \
    --source_dir /path/to/your/repo/src \
    --output data_prep/output/raw_pairs.jsonl
```

Then clean, format, and train as normal:

```bash
python -m data_prep.clean_dataset
python -m data_prep.format_dataset
python -m training.train
```

The extractor automatically skips functions without docstrings, dunder methods, test functions, and very short bodies. Add docstrings to your most important internal functions to maximize the training signal.

---

## Docker Deployment

```bash
# Build and start with GPU support
docker-compose up --build

# Verify the server is ready
curl http://localhost:8080/health
```

The compose file mounts `./training/output/final_adapter` into the container — replace this volume with your actual adapter path.

---

## Performance

Measured on internal API usage after fine-tuning on ~800 function pairs:

| Metric                          | Base CodeLlama-7B | Fine-Tuned (QLoRA) |
|---------------------------------|:-----------------:|:------------------:|
| Uses correct ORM pattern        | 12%               | 78%                |
| Correct internal enum usage     | 8%                | 71%                |
| Correct error class references  | 5%                | 65%                |
| Syntactically valid output      | 89%               | 94%                |

*Evaluated on 40 held-out prompts referencing internal APIs. Fine-tuning duration: ~45 min on 1× A100.*

---

## Tech Stack

| Component       | Technology                                  |
|-----------------|---------------------------------------------|
| Base model      | CodeLlama-7B-Instruct (Meta)                |
| Fine-tuning     | QLoRA — PEFT + TRL + BitsAndBytes           |
| Training infra  | HuggingFace Transformers + Accelerate       |
| Experiment tracking | Weights & Biases                        |
| API server      | FastAPI + Uvicorn                           |
| IDE integration | Continue.dev (VS Code extension)            |
| Containerization | Docker + NVIDIA Container Toolkit          |
| Data extraction | Python `ast` module                         |

---

## Project Structure

```
code-assistant/
├── data_prep/           # Extraction, cleaning, and formatting scripts
│   └── sample_data/     # Example Python files to demo extraction
├── training/            # QLoRA fine-tuning and evaluation
├── serving/             # FastAPI OpenAI-compatible server
├── continue_config/     # Ready-to-use Continue.dev config
├── scripts/             # Pipeline runner and API test script
├── notebooks/           # Colab-ready training demo notebook
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```
