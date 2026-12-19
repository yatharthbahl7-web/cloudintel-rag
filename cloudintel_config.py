"""Shared settings for indexing, evaluation and the local application."""
import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
DATABASE = ROOT / "chroma_db"
COLLECTION = "cloudintel_knowledge_base"
MODEL = "openai/gpt-oss-120b"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
PDF = "https://docs.aws.amazon.com/pdfs/whitepapers/latest/aws-overview/aws-overview.pdf"
S3 = "https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html"
NETFLIX = "https://aws.amazon.com/solutions/case-studies/netflix-case-study/"
VIDEO = "ecv-19sYL3w"


def groq_key():
    values = dotenv_values(ROOT / ".env", encoding="utf-8-sig")
    key = os.getenv("GROQ_API_KEY") or values.get("GROQ_API_KEY")
    if key:
        return key
    # Older notebook setups used a custom variable name in the project .env.
    legacy = [v for v in values.values() if v and v.startswith("gsk_")]
    return legacy[0] if len(legacy) == 1 else None


def load_encoder():
    from langchain_huggingface import HuggingFaceEmbeddings
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(ENCODER, "model.safetensors", revision=REVISION)
    model_path = str(Path(cached).parent) if isinstance(cached, str) else ENCODER
    return HuggingFaceEmbeddings(
        model_name=model_path,
        model_kwargs={"device": "cpu", "revision": REVISION},
        encode_kwargs={"normalize_embeddings": True},
    )
