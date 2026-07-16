"""
Ingests the OWASP Cheat Sheet Series (secure-coding/config guidance),
by cloning the public GitHub repo and reading the published cheat sheets.

Source: https://github.com/OWASP/CheatSheetSeries
"""

import os
import re
import json
import subprocess
from typing import List, Dict, Any

from chunking import chunk_text

REPO_URL = "https://github.com/OWASP/CheatSheetSeries.git"


def clone_or_update_repo(clone_dir: str) -> str:
    if os.path.isdir(os.path.join(clone_dir, ".git")):
        subprocess.run(["git", "-C", clone_dir, "pull", "--ff-only"], check=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, clone_dir], check=True)
    return clone_dir


def _clean_markdown(raw: str) -> str:
    # Strip markdown syntax so chunks read as plain prose in a generation
    # prompt, rather than showing up with raw #/**/``` markup.
    text = raw
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)  # code blocks
    text = re.sub(r'`([^`]*)`', r'\1', text)                # inline code
    text = re.sub(r'!\[.*?\]\(.*?\)', '', text)             # images
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)    # links -> text
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)  # headers
    text = re.sub(r'[*_]{1,3}', '', text)                   # bold/italic
    text = re.sub(r'^\s*[-*]\s+', '', text, flags=re.MULTILINE)  # bullets
    return text


def fetch_owasp_documents(clone_dir: str = "CheatSheetSeries") -> List[Dict[str, Any]]:
    clone_or_update_repo(clone_dir)

    cheatsheets_dir = os.path.join(clone_dir, "cheatsheets")
    if not os.path.isdir(cheatsheets_dir):
        raise FileNotFoundError(f"Expected {cheatsheets_dir} after clone — repo layout may have changed.")

    all_chunks = []
    for filename in sorted(os.listdir(cheatsheets_dir)):
        if not filename.endswith(".md"):
            continue
        path = os.path.join(cheatsheets_dir, filename)
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()

        cleaned = _clean_markdown(raw)
        if len(cleaned.split()) < 50:
            continue

        title = filename.replace("_Cheat_Sheet.md", "").replace("_", " ").replace(".md", "")

        chunks = chunk_text(
            cleaned,
            source_meta={
                "source": "OWASP Cheat Sheets",
                "title": title,
                "url": f"https://cheatsheetseries.owasp.org/cheatsheets/{filename.replace('.md', '.html')}",
            },
        )
        all_chunks.extend(chunks)

    return all_chunks


def save_documents(docs: List[Dict[str, Any]], out_path: str) -> None:
    with open(out_path, "w") as f:
        json.dump(docs, f, indent=2)
    print(f"Saved {len(docs)} OWASP chunks to {out_path}")


if __name__ == "__main__":
    documents = fetch_owasp_documents()
    save_documents(documents, "corpus_owasp.json")
