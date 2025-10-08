"""Shared embedding loader with on-disk caching."""

from functools import lru_cache
from pathlib import Path
from typing import Tuple

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from device_utils import get_torch_device

MODEL_NAME = "nlpai-lab/KoE5"
_CACHE_DIR = Path(__file__).parent / "hf_cache"
_VECTORSTORE_DIR = Path(__file__).parent / "chroma_db"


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


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Return a shared Chroma vectorstore instance."""
    return Chroma(
        persist_directory=str(_VECTORSTORE_DIR),
        embedding_function=get_embeddings(),
    )


@lru_cache(maxsize=1)
def get_primary_retriever() -> Tuple[object, bool]:
    """Return the main retriever and whether BM25 is active."""
    vectorstore = get_vectorstore()
    bm25_retriever = None
    bm25_active = False

    try:
        store_data = vectorstore.get()
        documents = store_data.get("documents", [])
        metadatas = store_data.get("metadatas", [])
        if documents:
            bm25_retriever = BM25Retriever.from_texts(
                documents,
                metadatas=metadatas,
            )
            bm25_retriever.k = 3
            bm25_active = True
    except ImportError:
        bm25_retriever = None
    except Exception as exc:
        print(f"[LOG] BM25 초기화 중 오류: {exc}")
        bm25_retriever = None

    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    if bm25_retriever is not None:
        retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[0, 1],
            # weights=[0.5, 0.5],
        )
    else:
        retriever = vector_retriever

    return retriever, bm25_active
