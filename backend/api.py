"""Serve the existing demo and real, frozen model predictions from one origin."""

import os
import pickle
import struct
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.models import load_bundle, spam_scores
from backend.text import perturb
from backend.ocr_demo import analyze_extension, load_demo_extension
from backend.ocr_text import perturb_ocr


ROOT = Path(__file__).resolve().parents[1]


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)
    text: str = Field(min_length=1, max_length=2000)
    method: Literal["substitution", "punctuation", "repetition", "ocr_like"] = "substitution"
    seed: int = Field(default=42, ge=0, le=4294967295)
    include_ocr: bool = Field(default=False, strict=True)
    subtype: Optional[Literal["letter_digit", "multi_character", "internal_space"]] = None

    @model_validator(mode="after")
    def validate_subtype(self):
        if self.subtype is not None and self.method != "ocr_like":
            raise ValueError("OCR subtype requires method=ocr_like.")
        return self


def create_app(model_path=None, ocr_model_path=None):
    artifact = Path(model_path or os.environ.get("MODEL_PATH", ROOT / "artifacts/models.joblib"))
    ocr_artifact = Path(ocr_model_path or os.environ.get("OCR_MODEL_PATH", ROOT / "artifacts/ocr_extension/models.joblib"))

    @asynccontextmanager
    async def lifespan(app):
        app.state.bundle = None
        app.state.model_error = None
        try:
            app.state.bundle = load_bundle(artifact)
        except (FileNotFoundError, ValueError) as error:
            app.state.model_error = str(error)
        app.state.ocr_bundle = None
        if app.state.bundle is not None:
            try:
                app.state.ocr_bundle = load_demo_extension(ocr_artifact, artifact, app.state.bundle)
            except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError, IndexError, struct.error):
                # Joblib can expose IndexError/struct.error for truncated pickle streams.
                pass  # Original inference remains available when the optional artifact cannot load.
        yield

    app = FastAPI(title="SMS Spam Robustness", lifespan=lifespan)

    @app.get("/api/health")
    def health():
        bundle = app.state.bundle
        return {"status": "ok" if bundle else "models_unavailable", "models_ready": bundle is not None,
                "model_id": bundle["model_id"] if bundle else None,
                "ocr_ready": app.state.ocr_bundle is not None,
                "ocr_model_id": app.state.ocr_bundle["model_id"] if app.state.ocr_bundle else None}

    @app.post("/api/analyze")
    def analyze(request: AnalyzeRequest):
        if not request.text.strip():
            raise HTTPException(422, "Enter a non-empty English SMS message.")
        bundle = app.state.bundle
        if bundle is None:
            raise HTTPException(503, "Models are unavailable. Train compatible models, then restart the backend.")
        use_ocr = request.include_ocr or request.method == "ocr_like"
        extension = app.state.ocr_bundle
        if use_ocr and extension is None:
            raise HTTPException(503, "OCR models are unavailable. Train a compatible OCR extension, then restart the backend.")
        modified = (perturb_ocr(request.text, request.seed, extension["config"], request.subtype)
                    if request.method == "ocr_like" else perturb(request.text, request.method, request.seed))
        normalizer = bundle["models"]["C"].named_steps["normalize"]
        normalized = normalizer.normalize(modified["text"])
        results = {}
        for system, model in bundle["models"].items():
            scores = spam_scores(model, system, [request.text, modified["text"]])
            threshold = bundle["selected"][system]["threshold"]
            results[system] = {
                name: {"label": "spam" if score >= threshold else "ham", "score": float(score)}
                for name, score in zip(("original", "modified"), scores)
            }
            results[system]["threshold"] = threshold
        response = {"original_text": request.text, "modified": modified, "normalized": normalized,
                    "predictions": results, "seed": request.seed, "model_id": bundle["model_id"]}
        if use_ocr:
            extra, response["ocr"] = analyze_extension(extension, request.text, modified, request.method == "ocr_like")
            results.update(extra)
        return response

    app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
    return app


app = create_app()
