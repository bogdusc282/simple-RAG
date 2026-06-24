"""Simple RAG pipeline using Ollama for embeddings and generation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ollama

LLM_MODEL = "llama3.2"
EMBED_MODEL = "nomic-embed-text"
DOCUMENT_SOURCE = (
    '3GPP TR 22.870, "Study on 6G Use Cases and Service Requirements" (2026)'
)
DOCUMENT_SOURCE_URL = (
    "https://portal.3gpp.org/desktopmodules/Specifications/"
    "SpecificationDetails.aspx?specificationId=4374"
)
DOCUMENT_USE_CASE = "6.37 — Energy efficiency for AI service"
DEFAULT_TOP_K = 3
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


@dataclass
class Chunk:
    text: str
    index: int


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class SimpleRAG:
    def __init__(
        self,
        document_path: str | Path,
        llm_model: str = LLM_MODEL,
        embed_model: str = EMBED_MODEL,
    ):
        self.document_path = Path(document_path)
        self.llm_model = llm_model
        self.embed_model = embed_model
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None

    def load_and_index(self) -> int:
        text = self.document_path.read_text(encoding="utf-8")
        self.chunks = self._chunk_text(text)
        if not self.chunks:
            self.embeddings = None
            return 0

        vectors = [self._embed(chunk.text) for chunk in self.chunks]
        self.embeddings = np.array(vectors, dtype=np.float32)
        return len(self.chunks)

    def query(self, question: str, top_k: int = DEFAULT_TOP_K) -> tuple[str, list[SearchResult]]:
        if not self.chunks or self.embeddings is None:
            raise ValueError("No document indexed. Call load_and_index() first.")

        query_vec = np.array(self._embed(question), dtype=np.float32)
        scores = self._cosine_similarity(query_vec, self.embeddings)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = [
            SearchResult(chunk=self.chunks[i], score=float(scores[i]))
            for i in top_indices
        ]
        context = "\n\n---\n\n".join(r.chunk.text for r in results)

        response = ollama.chat(
            model=self.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant. Answer the user's question using only "
                        "the provided context. If the context does not contain enough "
                        "information, say so clearly. Be concise."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
        )
        answer = response["message"]["content"]
        return answer, results

    def _chunk_text(self, text: str) -> list[Chunk]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            return []

        chunks: list[Chunk] = []
        start = 0
        index = 0

        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start:
                    end = boundary

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Chunk(text=chunk_text, index=index))
                index += 1

            if end >= len(text):
                break
            start = max(end - CHUNK_OVERLAP, start + 1)

        return chunks

    def _embed(self, text: str) -> list[float]:
        response = ollama.embed(model=self.embed_model, input=text)
        return response["embeddings"][0]

    @staticmethod
    def _cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        query_norm = query / (np.linalg.norm(query) + 1e-10)
        matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
        return matrix_norm @ query_norm
