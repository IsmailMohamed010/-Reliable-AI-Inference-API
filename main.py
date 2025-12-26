import os
import time
import logging
import json
from openai import OpenAI, RateLimitError, APITimeoutError, APIError
import ollama

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from dotenv import load_dotenv
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

# ------------------ Setup ------------------
load_dotenv()

app = FastAPI(
    title="AI Inference API",
    description="Reliable dual LLM inference: OpenAI + Ollama with retries, rate limiting, and token logging",
    version="1.0.0"
)

# Initialize OpenAI client
#client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Rate limiting: 10 requests per minute per IP
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # Use official handler

# Structured JSON logging
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            "timestamp": self.formatTime(record, "%Y-%m-%d %H:%M:%S"),
            "level": record.levelname,
            "message": record.getMessage()
        }
        if hasattr(record, "props"):
            log_record.update(record.props)
        return json.dumps(log_record)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logger.addHandler(handler)

# ------------------ Config ------------------
MAX_COMPLETION_TOKENS = 500
MAX_RETRIES = 3
RETRY_BACKOFF = 2

# ------------------ Schemas ------------------
class InferenceRequest(BaseModel):
    prompt: str

class InferenceResponse(BaseModel):
    answer: str
    usage: dict
    latency: float

# ------------------ Root Endpoint ------------------
@app.get("/")
def root():
    return {
        "message": "AI Inference API is running",
        "endpoints": {
            "OpenAI": "/inferOpenAI",
            "Ollama": "/inferOllama",
            "docs": "/docs",
            "health": "/health"
        }
    }

# ------------------ Health Check ------------------
@app.get("/health")
def health():
    return {"status": "healthy", "timestamp": time.time()}

# ------------------ OpenAI Endpoint ------------------
@app.post("/inferOpenAI", response_model=InferenceResponse)
@limiter.limit("10/minute")
def infer_openai(request: Request, body: InferenceRequest):  # Added request: Request
    start_time = time.time()
    attempt = 0

    while attempt < MAX_RETRIES:
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant."},
                    {"role": "user", "content": body.prompt}
                ],
                max_tokens=MAX_COMPLETION_TOKENS,
                timeout=15
            )

            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }

            latency = round(time.time() - start_time, 2)
            answer = response.choices[0].message.content.strip()

            logger.info(
                "Token usage recorded",
                extra={"props": {
                    "model": "gpt-4o-mini",
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "total_tokens": usage["total_tokens"],
                    "latency_seconds": latency
                }}
            )

            return InferenceResponse(answer=answer, usage=usage, latency=latency)

        except RateLimitError:
            attempt += 1
            if attempt >= MAX_RETRIES:
                raise HTTPException(status_code=429, detail="OpenAI rate limit exceeded after retries")
            sleep_time = RETRY_BACKOFF ** attempt
            logger.warning(f"OpenAI rate limit. Retrying in {sleep_time}s")
            time.sleep(sleep_time)

        except APITimeoutError:
            attempt += 1
            if attempt >= MAX_RETRIES:
                raise HTTPException(status_code=504, detail="OpenAI timeout after retries")
            sleep_time = RETRY_BACKOFF ** attempt
            logger.warning(f"OpenAI timeout. Retrying in {sleep_time}s")
            time.sleep(sleep_time)

        except APIError as e:
            raise HTTPException(status_code=500, detail=f"OpenAI API error: {str(e)}")

        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

# ------------------ Ollama Endpoint ------------------
@app.post("/inferOllama", response_model=InferenceResponse)
@limiter.limit("10/minute")
def infer_ollama(request: Request, body: InferenceRequest):  # Added request: Request
    start_time = time.time()
    attempt = 0

    while attempt < MAX_RETRIES:
        try:
            response = ollama.chat(
                model="gemma3:1b",
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant."},
                    {"role": "user", "content": body.prompt}
                ],
                options={"num_predict": MAX_COMPLETION_TOKENS}
            )

            answer = response["message"]["content"].strip()
            latency = round(time.time() - start_time, 2)

            usage = {
                "prompt_tokens": response.get("prompt_eval_count", 0),
                "completion_tokens": response.get("eval_count", 0),
                "total_tokens": response.get("prompt_eval_count", 0) + response.get("eval_count", 0)
            }

            logger.info(
                "Token usage recorded",
                extra={"props": {
                    "model": response.get("model", "unknown"),
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "total_tokens": usage["total_tokens"],
                    "latency_seconds": latency
                }}
            )

            return InferenceResponse(answer=answer, usage=usage, latency=latency)

        except Exception as e:
            error_msg = str(e).lower()
            attempt += 1

            if "connection" in error_msg or "refused" in error_msg:
                raise HTTPException(status_code=503, detail="Cannot connect to Ollama. Ensure 'ollama serve' is running.")
            if "model" in error_msg and "not found" in error_msg:
                raise HTTPException(status_code=404, detail="Model not found. Run: ollama pull gemma2:2b")

            if attempt >= MAX_RETRIES:
                raise HTTPException(status_code=500, detail=f"Ollama error after retries: {str(e)}")

            sleep_time = RETRY_BACKOFF ** attempt
            logger.warning(f"Ollama error: {str(e)}. Retrying in {sleep_time}s")
            time.sleep(sleep_time)

# ------------------ Run Server ------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", port=8000, reload=True)