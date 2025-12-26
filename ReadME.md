# AI Inference API

A reliable, production-ready FastAPI application that provides inference endpoints for both **OpenAI** (gpt-4o-mini) and **local Ollama** models.

## Features

- Dual LLM support:
  - `/inferOpenAI` → OpenAI gpt-4o-mini
  - `/inferOllama` → Local Ollama (default: gemma2:2b)
- Retries with exponential backoff
- Handling of timeouts, rate limits, and server errors
- API rate limiting (10 requests/minute per IP)
- Token usage tracking (prompt, completion, total)
- Structured JSON logging
- Latency measurement
- Health check and interactive docs

## Prerequisites

- Python 3.8+
- OpenAI API key
- Ollama installed (for Ollama endpoint)

## Installation

```bash
pip install fastapi uvicorn openai ollama python-dotenv slowapi
```

## Setup

- Create ```.env``` file:
```textOPENAI_API_KEY=sk-your-openai-key-here```
- For Ollama:
  - Install from https://ollama.com
  - Run ```ollama serve```
  - Pull ```model: ollama pull gemma3:1b```


## Run
```bash
python main.py
```   

Server starts at http://localhost:8000
Docs: http://localhost:8000/docs

## Example Requests
### OpenAI
```Bash
curl -X POST http://localhost:8000/inferOpenAI \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What's RAG?"}'
```
### Ollama
```Bash
curl -X POST http://localhost:8000/inferOllama \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What's RAG?"}'
```
## Example Response
```JSON{
  "answer": "I'm doing great, thanks!",
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 8,
    "total_tokens": 18
  },
  "latency": 1.23
}
```
## Production
```Bash
uvicorn main:app --host 0.0.0.0 --port 8000
```