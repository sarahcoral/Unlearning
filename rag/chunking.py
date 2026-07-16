"""
Shared text-chunking utility for the RAG corpus.

Every ingester (NIST, CISA KEV, Wikipedia, OWASP) produces a list of
"documents" (raw text + metadata), then this module splits each document
into overlapping passages of roughly even size. Overlap keeps ideas that
straddle a chunk boundary from being cut in half in both retrieved chunks.
"""

import re
from typing import List, Dict, Any


def _split_into_sentences(text: str) -> List[str]:
    # Good enough for technical prose (NIST/OWASP/Wikipedia): split on
    # sentence-ending punctuation followed by whitespace + capital/number.
    text = re.sub(r'\s+', ' ', text).strip()
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(
    text: str,
    source_meta: Dict[str, Any],
    target_words: int = 220,
    overlap_words: int = 40,
) -> List[Dict[str, Any]]:
    """Splits one document's text into overlapping chunks.

    Chunking on sentence boundaries (rather than a hard word-count cut)
    keeps each chunk grammatically self-contained, which matters here
    since chunks get spliced directly into generation prompts as context.
    """
    sentences = _split_into_sentences(text)
    if not sentences:
        return []

    chunks = []
    current: List[str] = []
    current_words = 0

    i = 0
    while i < len(sentences):
        sent = sentences[i]
        sent_words = len(sent.split())
        current.append(sent)
        current_words += sent_words
        i += 1

        if current_words >= target_words:
            chunk_text_str = ' '.join(current)
            chunks.append({**source_meta, 'text': chunk_text_str})

            # Step back by roughly `overlap_words` worth of sentences so
            # the next chunk overlaps instead of starting from scratch.
            back_words = 0
            back_idx = len(current)
            while back_idx > 0 and back_words < overlap_words:
                back_idx -= 1
                back_words += len(current[back_idx].split())
            current = current[back_idx:]
            current_words = sum(len(s.split()) for s in current)

    if current and sum(len(s.split()) for s in current) >= 30:
        chunks.append({**source_meta, 'text': ' '.join(current)})

    return chunks
