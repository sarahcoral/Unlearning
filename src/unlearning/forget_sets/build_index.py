"""
Merges every corpus_*.json file (from the ingest_* scripts) and builds a
single FAISS index over all chunks, using a local sentence-transformers
model — free, no API key, runs on CPU.
 
Model choice: BAAI/bge-small-en-v1.5. Picked over the more common
all-MiniLM-L6-v2 because it's specifically trained for retrieval
(query-vs-passage asymmetry) and scores noticeably higher on retrieval
benchmarks (MTEB) at a similar size/speed (~130MB, ~1000 chunks/sec on CPU).
 
Usage:
    python build_index.py --corpus-dir . --out-dir index
"""
 
import os
import json
import glob
import argparse
import numpy as np
from typing import List, Dict, Any
 
# bge models expect this exact instruction prefix on queries (not on
# passages) — baked into retriever.py too, so keep them in sync.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
 
 
def load_all_chunks(corpus_dir: str) -> List[Dict[str, Any]]:
    chunks = []
    for path in sorted(glob.glob(os.path.join(corpus_dir, "corpus_*.json"))):
        with open(path, "r") as f:
            data = json.load(f)
        print(f"Loaded {len(data)} chunks from {path}")
        chunks.extend(data)
    return chunks
 
 
def build_index(corpus_dir: str, out_dir: str, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64, device: str = "auto"):
    from sentence_transformers import SentenceTransformer
    import faiss
    import torch
 
    os.makedirs(out_dir, exist_ok=True)
 
    chunks = load_all_chunks(corpus_dir)
    if not chunks:
        raise ValueError(
            f"No corpus_*.json files found in {corpus_dir}. Run the ingest_*.py "
            f"scripts first (ingest_owasp.py, ingest_cisa_kev.py, ingest_wikipedia.py, "
            f"ingest_nist.py)."
        )
    print(f"Total chunks to index: {len(chunks)}")
 
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cpu":
        print("No GPU detected/selected — this is still fine at this corpus size, just slower. "
              "Pass --device cuda explicitly if you expected a GPU to be picked up.")
 
    print(f"Loading embedding model '{model_name}'...")
    model = SentenceTransformer(model_name, device=device)
 
    texts = [c["text"] for c in chunks]
    print("Embedding chunks (passages, no query prefix)...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,  # so inner-product == cosine similarity
    )
    embeddings = np.asarray(embeddings, dtype="float32")
 
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # exact search — fine up to ~low millions of chunks
    index.add(embeddings)
 
    faiss.write_index(index, os.path.join(out_dir, "index.faiss"))
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump({
            "model_name": model_name,
            "chunks": chunks,  # same order as vectors in the FAISS index
        }, f, indent=2)
 
    print(f"\nIndex built: {index.ntotal} vectors, dim={dim}")
    print(f"Saved to {out_dir}/index.faiss + {out_dir}/metadata.json")
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", default=".", help="Directory containing corpus_*.json files")
    parser.add_argument("--out-dir", default="index", help="Where to save index.faiss + metadata.json")
    parser.add_argument("--model-name", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--batch-size", type=int, default=128,
                         help="Increase this (e.g. 256-512) on GPU to use more VRAM per step and finish faster; "
                              "keep it lower (32-64) on CPU to avoid excessive memory use.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                         help="'auto' (default) uses GPU if torch detects one, else CPU. Force with 'cuda'/'cpu'.")
    args = parser.parse_args()
    build_index(args.corpus_dir, args.out_dir, args.model_name, args.batch_size, args.device)
 
