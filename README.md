# বাংলা AI — Bengali Language Model from Scratch

A complete Bengali-first AI assistant you can train entirely from your own data.  
**No OpenAI. No Hugging Face. No pretrained weights.** Pure PyTorch + Flask.

---

## Features

| Module | Description |
|--------|-------------|
| 📂 Dataset Manager | Upload TXT/JSON, deduplication, cleaning, Bengali stats |
| 🔤 Custom Tokenizer | BPE tokenizer built from scratch — Bengali + Banglish + Emoji |
| 🧠 Language Model | Decoder-only Transformer, fully configurable (nano → large) |
| ⚡ Training Dashboard | Start/stop/pause, live loss chart, checkpoints |
| 💬 Chat System | Mobile-friendly Bengali chat with conversation history |
| 🗃️ Memory System | SQLite — conversations, user memory, context retrieval |
| 🎯 Inference Tester | Temperature, top-k, top-p controls |
| ⚙️ Admin Panel | System info, data management, file browser |

---

## Installation

```bash
# 1. Clone / download
git clone https://github.com/YOUR_USER/bangla-dating-ai.git
cd bangla-dating-ai

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python app.py
```

Open: http://localhost:5000

---

## Quick Start Guide

### Step 1 — Prepare a Dataset

Create a `.txt` file with one Bengali sentence per line:
```
আমার নাম রহিম।
আজকের আবহাওয়া কেমন?
বাংলাদেশ একটি সুন্দর দেশ।
আমি বাংলায় কথা বলি।
```

Or a `.json` file:
```json
[
  {"text": "আমার নাম রহিম।"},
  {"text": "আজকের আবহাওয়া কেমন?"}
]
```

### Step 2 — Upload Dataset

Go to **ডেটাসেট** → Upload your file.

### Step 3 — Train

Go to **ট্রেনিং** → Choose dataset → Click **ট্রেনিং শুরু**.

Recommended starting config:
```
Preset: Small
Vocab Size: 16000
Epochs: 20
Batch Size: 8
```

### Step 4 — Activate & Chat

Go to **মডেল ম্যানেজার** → Click **সক্রিয় করুন** → Go to **চ্যাট**.

---

## Model Presets

| Preset | d_model | Layers | Heads | Vocab | RAM |
|--------|---------|--------|-------|-------|-----|
| Nano   | 128     | 4      | 4     | 8K    | ~100MB |
| Small  | 256     | 6      | 8     | 16K   | ~300MB |
| Medium | 512     | 8      | 8     | 32K   | ~800MB |
| Large  | 768     | 12     | 12    | 50K   | ~2GB |

---

## Project Structure

```
bangla-ai/
├── app.py                  # Main Flask application
├── requirements.txt
├── data/
│   └── uploads/            # Uploaded datasets
├── models/
│   └── language_model.py   # BengaliLM (Transformer from scratch)
├── tokenizer/
│   └── bengali_tokenizer.py # BPE tokenizer
├── training/
│   └── trainer.py          # Training loop (threaded)
├── inference/
│   └── generator.py        # Text generation
├── database/
│   └── memory.py           # SQLite ORM
├── utils/
│   ├── dataset_manager.py  # Upload/clean/deduplicate
│   └── helpers.py          # Shared utilities
├── webui/
│   ├── templates/          # Jinja2 HTML templates
│   └── static/             # CSS + JS
└── checkpoints/            # Saved model checkpoints
```

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/chat` | POST | Send a message, get a reply |
| `/api/generate` | POST | Raw text generation |
| `/api/dataset/upload` | POST | Upload a dataset file |
| `/api/training/start` | POST | Start training |
| `/api/training/stop` | POST | Stop training |
| `/api/training/pause` | POST | Pause training |
| `/api/training/resume` | POST | Resume training |
| `/api/training/state` | GET | Live training state + logs |
| `/api/model/activate` | POST | Set active model |
| `/api/model/info` | GET | Active model info |
| `/api/tokenizer/build` | POST | Build tokenizer from dataset |
| `/api/tokenizer/encode` | POST | Encode text → token IDs |
| `/api/tokenizer/decode` | POST | Token IDs → text |
| `/api/health` | GET | System health check |

---

## Dataset Tips

- **Size**: Start with at least 10,000 Bengali sentences for a nano model.
- **Quality over quantity**: Clean, well-formed Bengali text trains better.
- **Diversity**: Include questions, answers, stories, conversations.
- **Banglish**: Include Roman Bengali if you want the model to understand it.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `5000` | Flask server port |
| `DEBUG` | `false` | Enable debug mode |
| `DB_PATH` | `database/bangla_ai.db` | SQLite database path |
| `UPLOAD_DIR` | `data/uploads` | Dataset upload directory |
| `SECRET_KEY` | auto | Flask session secret |

---

## License

MIT — Free to use, modify, and distribute.

---

*Built with ❤️ for the Bengali language.*
