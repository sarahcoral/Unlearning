"""
Loads the FAISS index built by build_index.py and answers top-k retrieval
queries. Import Retriever into generate_local.py to plug retrieval into
the bullet-point and chapter generation stages.
"""
 
import os
import json
from typing import List, Dict, Any
 
from unlearning.forget_sets.build_index import QUERY_PREFIX
 
 
class Retriever:
    def __init__(self, index_dir: str, device: str = "auto"):
        import faiss
        import torch
        from sentence_transformers import SentenceTransformer
 
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
 
        with open(os.path.join(index_dir, "metadata.json"), "r") as f:
            meta = json.load(f)
        self.chunks: List[Dict[str, Any]] = meta["chunks"]
        self.model = SentenceTransformer(meta["model_name"], device=device)
        self.index = faiss.read_index(os.path.join(index_dir, "index.faiss"))
 
    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """Returns the top-k chunks most relevant to `query`, each as
        {"text":..., "source":..., "title":..., "url":..., "score":...}."""
        query_vec = self.model.encode(
            [QUERY_PREFIX + query],
            normalize_embeddings=True,
        )
        scores, indices = self.index.search(query_vec, k)
 
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)
            results.append(chunk)
        return results
 
    def format_context(self, query: str, k: int = 3, max_chars_per_chunk: int = 600) -> str:
        """Convenience wrapper: retrieves and formats as a citation-tagged
        context block ready to splice into a generation prompt."""
        results = self.retrieve(query, k=k)
        if not results:
            return ""
 
        blocks = []
        for r in results:
            text = r["text"][:max_chars_per_chunk]
            blocks.append(f"[{r['source']} — {r['title']}]\n{text}")
        return "\n\n".join(blocks)
 
 
if __name__ == "__main__":
    import sys
    index_dir = sys.argv[1] if len(sys.argv) > 1 else "index"
    query = sys.argv[2] if len(sys.argv) > 2 else "cross-site scripting prevention"
 
    r = Retriever(index_dir)
    print(r.format_context(query, k=3))

