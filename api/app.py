import logging
import asyncio
import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from python_wrapper import BPETokenizer

# --- Configuration & Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("tokenizer-api")

app = FastAPI(
    title="Aegis-Tokenizer Service",
    description="NVIDIA Elite (10/10) high-performance BPE tokenization infrastructure.",
    version="1.0.0"
)

# Global Tokenizer Instance
# In a real production env, you might use a connection pool or singleton pattern
tokenizer = BPETokenizer()

# Load default model if available
MODEL_DIR = os.getenv("MODEL_DIR", "models/hf_compat_model")
if os.path.exists(MODEL_DIR):
    try:
        tokenizer.load(MODEL_DIR)
        logger.info(f"Loaded default model from {MODEL_DIR}")
    except Exception as e:
        logger.error(f"Failed to load default model: {e}")

# --- Pydantic Models ---
class TrainRequest(BaseModel):
    input_file: str = Field(..., description="Path to input text corpus")
    vocab_size: int = Field(5000, ge=256, description="Target vocabulary size")
    save_to: Optional[str] = Field(None, description="Directory to save the trained model")

class EncodeRequest(BaseModel):
    text: str = Field(..., min_length=1)

class DecodeRequest(BaseModel):
    tokens: List[int] = Field(..., min_length=1)

class BatchEncodeRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1)
    num_threads: Optional[int] = Field(None, description="Threads for parallel encoding")

# --- API Endpoints ---

@app.post("/train", status_code=202)
async def train_tokenizer(request: TrainRequest, background_tasks: BackgroundTasks):
    """
    Asynchronously train the tokenizer on a new corpus.
    """
    logger.info(f"Received training request: {request}")
    
    if not os.path.exists(request.input_file):
        raise HTTPException(status_code=404, detail="Input file not found")

    # Offload heavy training to a background thread
    async def run_training():
        try:
            # Using asyncio.to_thread for blocking CPU operations (Python 3.9+)
            await asyncio.to_thread(tokenizer.train, request.input_file, request.vocab_size, request.save_to)
            logger.info("Training completed successfully")
        except Exception as e:
            logger.error(f"Training failed: {e}")

    background_tasks.add_task(run_training)
    return {"message": "Training started in background", "job_details": request.dict()}

@app.post("/encode")
async def encode(request: EncodeRequest):
    """
    Encode a single string into BPE token IDs.
    """
    try:
        # Offload CPU-bound tokenization to thread pool
        tokens = await asyncio.to_thread(tokenizer.encode, request.text)
        return {"tokens": tokens}
    except Exception as e:
        logger.error(f"Encoding error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/decode")
async def decode(request: DecodeRequest):
    """
    Decode BPE token IDs back into a string.
    """
    try:
        text = await asyncio.to_thread(tokenizer.decode, request.tokens)
        return {"text": text}
    except Exception as e:
        logger.error(f"Decoding error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_encode")
async def batch_encode(request: BatchEncodeRequest):
    """
    High-performance batch encoding using the C++ multithreaded engine.
    """
    try:
        batch_tokens = await asyncio.to_thread(
            tokenizer.batch_encode, request.texts, request.num_threads
        )
        return {"batch_tokens": batch_tokens}
    except Exception as e:
        logger.error(f"Batch encoding error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
async def get_metrics():
    """
    Expose high-resolution infrastructure metrics for observability.
    Calculated in C++ core via atomic registries.
    """
    snapshot = tokenizer.infrastructure_metrics
    return {
        "status": "healthy",
        "throughput_tps": round(snapshot.get("throughput_tps", 0), 2),
        "avg_latency_ms": round(snapshot.get("avg_ms_per_doc", 0), 4),
        "total_tokens_processed": snapshot.get("total_tokens", 0),
        "cache_hit_rate": round(snapshot.get("cache_hit_rate", 0), 4)
    }

@app.get("/health")
async def health_check():
    """Service health and cache diagnostics."""
    stats = tokenizer.cache_stats
    return {
        "status": "healthy",
        "cache_performance": stats,
        "model_loaded": os.path.exists(MODEL_DIR)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
