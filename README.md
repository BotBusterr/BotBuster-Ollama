# Cine-Py

Lightweight movie recommender using TMDB metadata + Ollama (llama3.2). It selects candidates via TF‑IDF and asks the local LLM to rank and explain the top picks.

## Setup (Windows PowerShell)
```powershell
git clone https://github.com/n0sync/Cine-Py
cd Cine-Py

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Install and prepare Ollama:
```powershell
winget install Ollama.Ollama
ollama pull llama3.2:latest
```

Run:
```powershell
python main.py
```

## License
Apache License 2.0
