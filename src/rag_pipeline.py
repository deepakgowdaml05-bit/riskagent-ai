from __future__ import annotations

import asyncio
import hashlib
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import chromadb
import numpy as np
from google import genai
from google.genai import types
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_COLLECTION_NAME = "financial_risk_docs"
DEFAULT_PERSIST_DIR = "./chroma_db"
SUPPORTED_EXTENSIONS = {".md", ".txt"}


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    content: str
    source: str
    section: str
    doc_type: str
    chunk_index: int
    score: float
    retrieval_strategy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GeminiEmbeddings(Embeddings):
    """LangChain-compatible embeddings wrapper backed by the official google-genai SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int = 64,
    ) -> None:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY is required to initialize GeminiEmbeddings.")
        self.model = model or os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        self.batch_size = max(1, batch_size)
        self._client = genai.Client(api_key=resolved_key)

    def _embed_sync(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        config = types.EmbedContentConfig(task_type=task_type)
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self._client.models.embed_content(
                model=self.model,
                contents=batch,
                config=config,
            )
            if not response.embeddings:
                raise RuntimeError("Gemini embedding API returned an empty embedding list.")
            vectors.extend([list(item.values) for item in response.embeddings if item.values is not None])
        return vectors

    async def _embed_async(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        config = types.EmbedContentConfig(task_type=task_type)
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = await self._client.aio.models.embed_content(
                model=self.model,
                contents=batch,
                config=config,
            )
            if not response.embeddings:
                raise RuntimeError("Gemini embedding API returned an empty embedding list.")
            vectors.extend([list(item.values) for item in response.embeddings if item.values is not None])
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed_sync(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        result = self._embed_sync([text], task_type="RETRIEVAL_QUERY")
        return result[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await self._embed_async(texts, task_type="RETRIEVAL_DOCUMENT")

    async def aembed_query(self, text: str) -> list[float]:
        result = await self._embed_async([text], task_type="RETRIEVAL_QUERY")
        return result[0]


def chunk_markdown_document(
    content: str,
    source_name: str,
    doc_type: str = "policy",
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[Document]:
    """Split financial policy or SEC text using header-aware and recursive chunking."""
    cleaned = content.strip()
    if not cleaned:
        return []

    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    header_docs = md_splitter.split_text(cleaned)
    if not header_docs:
        header_docs = [Document(page_content=cleaned, metadata={})]

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    split_docs = recursive_splitter.split_documents(header_docs)
    ingested_at = datetime.now(timezone.utc).isoformat()

    enriched: list[Document] = []
    for idx, doc in enumerate(split_docs):
        section_parts = [
            str(doc.metadata[key])
            for key in ("h1", "h2", "h3")
            if key in doc.metadata and doc.metadata[key]
        ]
        section_label = " > ".join(section_parts) if section_parts else "General"
        enriched.append(
            Document(
                page_content=doc.page_content.strip(),
                metadata={
                    "source": source_name,
                    "section": section_label,
                    "doc_type": doc_type,
                    "chunk_index": idx,
                    "ingested_at": ingested_at,
                },
            )
        )
    return enriched


def _build_chunk_id(source: str, chunk_index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source}:{chunk_index}:{text[:120]}".encode("utf-8")).hexdigest()[:16]
    return f"{Path(source).stem}_{chunk_index}_{digest}"


def _cosine_similarity_matrix(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vec)
    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    denom = np.maximum(query_norm * doc_norms, 1e-12)
    return (doc_matrix @ query_vec) / denom


def _select_mmr_indices(
    query_embedding: list[float],
    doc_embeddings: list[list[float]],
    top_k: int,
    lambda_mult: float,
) -> list[tuple[int, float]]:
    if not doc_embeddings:
        return []
    query_vec = np.asarray(query_embedding, dtype=float)
    doc_mat = np.asarray(doc_embeddings, dtype=float)
    query_sims = _cosine_similarity_matrix(query_vec, doc_mat)

    doc_norms = np.linalg.norm(doc_mat, axis=1, keepdims=True)
    normalized_docs = doc_mat / np.maximum(doc_norms, 1e-12)
    doc_sim_matrix = normalized_docs @ normalized_docs.T

    selected: list[int] = []
    candidate_indices = list(range(len(doc_embeddings)))
    target_k = min(top_k, len(candidate_indices))

    first_idx = int(np.argmax(query_sims))
    selected.append(first_idx)
    candidate_indices.remove(first_idx)

    while len(selected) < target_k and candidate_indices:
        best_idx = candidate_indices[0]
        best_mmr = -float("inf")
        for cand in candidate_indices:
            max_sim_to_selected = float(np.max(doc_sim_matrix[cand, selected]))
            mmr_score = lambda_mult * float(query_sims[cand]) - (1.0 - lambda_mult) * max_sim_to_selected
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = cand
        selected.append(best_idx)
        candidate_indices.remove(best_idx)

    return [(idx, float(query_sims[idx])) for idx in selected]


class FinancialRAGPipeline:
    """Persistent ChromaDB RAG pipeline using Gemini embeddings with similarity and MMR retrieval."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str | None = None,
        api_key: str | None = None,
        embedding_model: str | None = None,
        chunk_size: int = 750,
        chunk_overlap: int = 120,
    ) -> None:
        self.persist_dir = Path(persist_dir or os.getenv("CHROMA_PERSIST_DIR", DEFAULT_PERSIST_DIR))
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_COLLECTION_NAME)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.api_key = api_key
        self.embedding_model = embedding_model

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embeddings: GeminiEmbeddings | None = None

    def _get_embeddings(self) -> GeminiEmbeddings:
        if self._embeddings is None:
            self._embeddings = GeminiEmbeddings(
                api_key=self.api_key,
                model=self.embedding_model,
            )
        return self._embeddings

    def ingest_text(
        self,
        text: str,
        source_name: str,
        doc_type: str = "policy",
    ) -> dict[str, Any]:
        """Chunk raw text, embed with Gemini, and upsert into ChromaDB."""
        docs = chunk_markdown_document(
            content=text,
            source_name=source_name,
            doc_type=doc_type,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not docs:
            return {"source": source_name, "chunks_ingested": 0}

        embedder = self._get_embeddings()
        contents = [doc.page_content for doc in docs]
        vectors = embedder.embed_documents(contents)
        ids = [_build_chunk_id(source_name, doc.metadata["chunk_index"], doc.page_content) for doc in docs]
        metadatas = [doc.metadata for doc in docs]

        self._collection.upsert(
            ids=ids,
            documents=contents,
            embeddings=vectors,
            metadatas=metadatas,
        )
        return {
            "source": source_name,
            "doc_type": doc_type,
            "chunks_ingested": len(docs),
            "total_collection_chunks": self._collection.count(),
        }

    async def aingest_text(
        self,
        text: str,
        source_name: str,
        doc_type: str = "policy",
    ) -> dict[str, Any]:
        """Asynchronously chunk raw text, embed with Gemini, and upsert into ChromaDB."""
        docs = chunk_markdown_document(
            content=text,
            source_name=source_name,
            doc_type=doc_type,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not docs:
            return {"source": source_name, "chunks_ingested": 0}

        embedder = self._get_embeddings()
        contents = [doc.page_content for doc in docs]
        vectors = await embedder.aembed_documents(contents)
        ids = [_build_chunk_id(source_name, doc.metadata["chunk_index"], doc.page_content) for doc in docs]
        metadatas = [doc.metadata for doc in docs]

        await asyncio.to_thread(
            self._collection.upsert,
            ids=ids,
            documents=contents,
            embeddings=vectors,
            metadatas=metadatas,
        )
        total_count = await asyncio.to_thread(self._collection.count)
        return {
            "source": source_name,
            "doc_type": doc_type,
            "chunks_ingested": len(docs),
            "total_collection_chunks": total_count,
        }

    def ingest_file(self, file_path: str | Path, doc_type: str = "policy") -> dict[str, Any]:
        """Load and ingest a markdown or text file into ChromaDB."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported document extension '{path.suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
        content = path.read_text(encoding="utf-8")
        return self.ingest_text(text=content, source_name=path.name, doc_type=doc_type)

    async def aingest_file(self, file_path: str | Path, doc_type: str = "policy") -> dict[str, Any]:
        """Asynchronously load and ingest a markdown or text file into ChromaDB."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported document extension '{path.suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
        content = await asyncio.to_thread(path.read_text, encoding="utf-8")
        return await self.aingest_text(text=content, source_name=path.name, doc_type=doc_type)

    def ingest_directory(self, directory: str | Path) -> list[dict[str, Any]]:
        """Ingest all supported documents in a directory."""
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")
        results: list[dict[str, Any]] = []
        for file_path in sorted(dir_path.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                results.append(self.ingest_file(file_path))
        return results

    async def aingest_directory(self, directory: str | Path) -> list[dict[str, Any]]:
        """Asynchronously ingest all supported documents in a directory."""
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")
        results: list[dict[str, Any]] = []
        for file_path in sorted(dir_path.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                results.append(await self.aingest_file(file_path))
        return results

    def ensure_initialized(self, docs_dir: str | Path | None = None) -> int:
        """Populate the vector store from default risk guidelines if currently empty."""
        current_count = self._collection.count()
        if current_count > 0:
            return current_count
        target_dir = Path(docs_dir or os.getenv("RISK_DOCS_DIR", "./data"))
        if target_dir.exists():
            self.ingest_directory(target_dir)
        return self._collection.count()

    async def aensure_initialized(self, docs_dir: str | Path | None = None) -> int:
        """Asynchronously populate the vector store from default risk guidelines if empty."""
        current_count = await asyncio.to_thread(self._collection.count)
        if current_count > 0:
            return current_count
        target_dir = Path(docs_dir or os.getenv("RISK_DOCS_DIR", "./data"))
        if target_dir.exists():
            await self.aingest_directory(target_dir)
        return await asyncio.to_thread(self._collection.count)

    def _build_chunks_from_query(
        self,
        raw_results: dict[str, Any],
        query_embedding: list[float],
        top_k: int,
        search_type: Literal["mmr", "similarity"],
        lambda_mult: float,
    ) -> list[RetrievedChunk]:
        ids = (raw_results.get("ids") or [[]])[0]
        docs = (raw_results.get("documents") or [[]])[0]
        metadatas = (raw_results.get("metadatas") or [[]])[0]
        distances = (raw_results.get("distances") or [[]])[0]
        embeddings = (raw_results.get("embeddings") or [[]])[0]

        if not docs:
            return []

        if search_type == "mmr" and embeddings is not None and len(embeddings) > 0:
            ranked = _select_mmr_indices(
                query_embedding=query_embedding,
                doc_embeddings=[list(vec) for vec in embeddings],
                top_k=top_k,
                lambda_mult=lambda_mult,
            )
            chunks: list[RetrievedChunk] = []
            for idx, sim_score in ranked:
                meta = metadatas[idx] or {}
                chunks.append(
                    RetrievedChunk(
                        chunk_id=str(ids[idx]),
                        content=str(docs[idx]),
                        source=str(meta.get("source", "unknown")),
                        section=str(meta.get("section", "General")),
                        doc_type=str(meta.get("doc_type", "policy")),
                        chunk_index=int(meta.get("chunk_index", 0)),
                        score=round(sim_score, 4),
                        retrieval_strategy="mmr",
                    )
                )
            return chunks

        chunks = []
        for idx in range(min(top_k, len(docs))):
            meta = metadatas[idx] or {}
            dist = float(distances[idx]) if idx < len(distances) else 0.0
            similarity = max(0.0, 1.0 - dist)
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(ids[idx]),
                    content=str(docs[idx]),
                    source=str(meta.get("source", "unknown")),
                    section=str(meta.get("section", "General")),
                    doc_type=str(meta.get("doc_type", "policy")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=round(similarity, 4),
                    retrieval_strategy="similarity",
                )
            )
        return chunks

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        search_type: Literal["mmr", "similarity"] = "mmr",
        fetch_k: int = 12,
        lambda_mult: float = 0.65,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant policy and regulatory chunks using similarity or MMR."""
        if not query.strip():
            raise ValueError("Retrieval query cannot be empty.")
        total_docs = self.ensure_initialized()
        if total_docs == 0:
            return []

        n_results = min(max(top_k, fetch_k if search_type == "mmr" else top_k), total_docs)
        embedder = self._get_embeddings()
        query_embedding = embedder.embed_query(query)
        where_clause = {"source": source_filter} if source_filter else None
        include_fields = ["documents", "metadatas", "distances", "embeddings"] if search_type == "mmr" else ["documents", "metadatas", "distances"]

        raw_results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
            include=include_fields,
        )
        return self._build_chunks_from_query(
            raw_results=raw_results,
            query_embedding=query_embedding,
            top_k=top_k,
            search_type=search_type,
            lambda_mult=lambda_mult,
        )

    async def aretrieve(
        self,
        query: str,
        top_k: int = 4,
        search_type: Literal["mmr", "similarity"] = "mmr",
        fetch_k: int = 12,
        lambda_mult: float = 0.65,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Asynchronously retrieve relevant policy and regulatory chunks using similarity or MMR."""
        if not query.strip():
            raise ValueError("Retrieval query cannot be empty.")
        total_docs = await self.aensure_initialized()
        if total_docs == 0:
            return []

        n_results = min(max(top_k, fetch_k if search_type == "mmr" else top_k), total_docs)
        embedder = self._get_embeddings()
        query_embedding = await embedder.aembed_query(query)
        where_clause = {"source": source_filter} if source_filter else None
        include_fields = ["documents", "metadatas", "distances", "embeddings"] if search_type == "mmr" else ["documents", "metadatas", "distances"]

        raw_results = await asyncio.to_thread(
            self._collection.query,
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
            include=include_fields,
        )
        return self._build_chunks_from_query(
            raw_results=raw_results,
            query_embedding=query_embedding,
            top_k=top_k,
            search_type=search_type,
            lambda_mult=lambda_mult,
        )

    def get_collection_stats(self) -> dict[str, Any]:
        """Return ChromaDB collection statistics and indexed source names."""
        count = self._collection.count()
        sources: set[str] = set()
        if count > 0:
            meta_result = self._collection.get(include=["metadatas"])
            for meta in meta_result.get("metadatas") or []:
                if meta and "source" in meta:
                    sources.add(str(meta["source"]))
        return {
            "collection_name": self.collection_name,
            "persist_dir": str(self.persist_dir),
            "chunk_count": count,
            "indexed_sources": sorted(sources),
        }
