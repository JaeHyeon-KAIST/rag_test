"""Shared embedding loader with on-disk caching."""

from functools import lru_cache
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings

from device_utils import get_torch_device

MODEL_NAME = "nlpai-lab/KoE5"
_CACHE_DIR = Path(__file__).parent / "hf_cache"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a singleton HuggingFaceEmbeddings instance for KoE5."""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        cache_folder=str(_CACHE_DIR),
        model_kwargs={"device": get_torch_device()},
        encode_kwargs={"normalize_embeddings": True},
    )
