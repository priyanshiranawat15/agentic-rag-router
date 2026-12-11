"""Entrypoint: `uvicorn main:app` (Cloud Run injects PORT)."""
from src.app import app  # noqa: F401
