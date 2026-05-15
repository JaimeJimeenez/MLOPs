from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import MAX_NUM_SAMPLES, DEFAULT_LATENT_DIM
from src.inference import load_model, generate_base64_images


app = FastAPI(
    title="CVAE MNIST Generator API",
    description="API for generating MNIST-like digits using a Conditional VAE.",
    version="1.0.0",
)

model = None


class GenerateRequest(BaseModel):
    digit: int = Field(..., ge=0, le=9)
    num_samples: int = Field(default=1, ge=1, le=MAX_NUM_SAMPLES)


class GenerateResponse(BaseModel):
    digit: int
    num_samples: int
    images: list[str]


@app.on_event("startup")
def startup_event():
    """
    Loads the trained model when the API starts.
    """
    global model

    try:
        model = load_model()
    except FileNotFoundError:
        model = None


@app.get("/")
def root():
    return {
        "message": "CVAE MNIST Generator API",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Check that the checkpoint exists.",
        )

    try:
        images = generate_base64_images(
            model=model,
            digit=request.digit,
            num_samples=request.num_samples,
            latent_dim=DEFAULT_LATENT_DIM,
        )

        return GenerateResponse(
            digit=request.digit,
            num_samples=request.num_samples,
            images=images,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Generation failed: {str(exc)}",
        )