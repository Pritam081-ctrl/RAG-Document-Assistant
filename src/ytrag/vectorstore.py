
import os
import faiss
import numpy as np
import pickle

from typing import List, Any, Optional
from sentence_transformers import SentenceTransformer

from .embedding import EmbeddingPipeline


class FaissVectorStore:

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):

        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self.index = None
        self.metadata = []

        self.embedding_model = embedding_model
        self.model = SentenceTransformer(embedding_model)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        print(f"[INFO] Loaded embedding model: {embedding_model}")

    # Build vector store from raw documents
    def build_from_documents(self, documents: List[Any]):

        print(
            f"[INFO] Building vector store from "
            f"{len(documents)} raw documents..."
        )

        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )

        chunks = emb_pipe.chunk_documents(documents)

        embeddings = emb_pipe.embed_chunks(chunks)

        metadatas = [
            {"text": chunk.page_content, "metadata": chunk.metadata}
            for chunk in chunks
        ]

        self.add_embeddings(
            np.array(embeddings).astype("float32"),
            metadatas
        )

        self.save()

        print(
            f"[INFO] Vector store built and saved "
            f"to {self.persist_dir}"
        )

    # Add embeddings to FAISS index
    def add_embeddings(
        self,
        embeddings: np.ndarray,
        metadatas: Optional[List[Any]] = None
    ):

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D NumPy array.")

        dim = embeddings.shape[1]

        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)

        elif self.index.d != dim:
            raise ValueError("Embedding dimension does not match FAISS index.")

        self.index.add(embeddings)

        if metadatas is not None:
            if len(metadatas) != embeddings.shape[0]:
                raise ValueError("Number of metadata entries must match vectors.")

            self.metadata.extend(metadatas)

        print(
            f"[INFO] Added {embeddings.shape[0]} "
            f"vectors to FAISS index."
        )

    # Save FAISS index and metadata
    def save(self):

        if self.index is None:
            raise ValueError("Cannot save an empty FAISS index.")

        faiss_path = os.path.join(
            self.persist_dir, "faiss.index"
        )

        meta_path = os.path.join(
            self.persist_dir, "metadata.pkl"
        )

        faiss.write_index(self.index, faiss_path)

        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

        print(
            f"[INFO] Saved FAISS index and metadata "
            f"to {self.persist_dir}"
        )

    # Load previously saved FAISS index
    def load(self):

        faiss_path = os.path.join(
            self.persist_dir, "faiss.index"
        )

        meta_path = os.path.join(
            self.persist_dir, "metadata.pkl"
        )

        if not os.path.exists(faiss_path) or not os.path.exists(meta_path):
            raise FileNotFoundError(
                "FAISS index or metadata file not found."
            )

        self.index = faiss.read_index(faiss_path)

        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)

        print(
            f"[INFO] Loaded FAISS index and metadata "
            f"from {self.persist_dir}"
        )

    # Search for similar embeddings
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ):

        if self.index is None:
            raise ValueError("FAISS index is not loaded or built.")

        if self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            query_embedding, dtype="float32"
        )

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension does not match index.")

        top_k = min(top_k, self.index.ntotal)

        D, I = self.index.search(query_embedding, top_k)

        results = []

        for idx, dist in zip(I[0], D[0]):

            meta = (
                self.metadata[idx]
                if 0 <= idx < len(self.metadata)
                else None
            )

            results.append({
                "index": int(idx),
                "distance": float(dist),
                "metadata": meta
            })

        return results

    # Convert query text into embedding and search
    def query(
        self,
        query_text: str,
        top_k: int = 5
    ):

        print(
            f"[INFO] Querying vector store for: '{query_text}'"
        )

        query_emb = self.model.encode(
            [query_text]
        ).astype("float32")

        return self.search(
            query_emb,
            top_k=top_k
        )
