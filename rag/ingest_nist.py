"""
Ingests NIST SP 800-series publications.
 
Unlike CISA KEV (one JSON feed) or Wikipedia (one API), there's no single
bulk endpoint for "all of SP 800" — each publication is its own PDF on
csrc.nist.gov, and the exact current URL for each revision can change.
Rather than hardcode URLs I can't verify from here (nist.gov isn't
reachable from this sandbox, and I don't want to guess and hand you dead
links), this script works off PDFs you've downloaded yourself.
 
Workflow:
  1. Browse https://csrc.nist.gov/publications/sp800 and download the PDFs
     you want (e.g. SP 800-53, 800-171, 800-30, 800-61) into a folder.
  2. Point this script at that folder.
 
If you'd rather automate step 1, csrc.nist.gov does publish a machine-
readable index at https://csrc.nist.gov/CSRC/media/feeds/metanorma/index.json
listing all publications with their current PDF URLs — you can fetch that
once, filter for "800-", and feed the resulting URLs into
`download_pdf()` below in a loop.
"""
 
import os
import re
import json
import requests
from typing import List, Dict, Any
from pypdf import PdfReader
 
from chunking import chunk_text
 
 
def _parse_sp_number(filename: str):
    """Parses '800-53r5', '800-171r3.fpd', '800-61r2' etc. out of a filename
    and returns (base_number, revision_int) so revisions of the same
    publication can be compared — e.g. 'NIST.SP.800-53r5.pdf' -> ('800-53', 5).
    Files with no revision suffix (e.g. 'NIST.SP.800-207.pdf') get revision 0.
    Draft/pre-final suffixes (ipd, fpd, draft) are deprioritized so a final
    always wins over a draft of the same or higher revision number.
    """
    m = re.search(r'(800-\d+[A-Za-z]?)r?(\d+)?', filename)
    if not m:
        return None, None
    base = m.group(1)
    revision = int(m.group(2)) if m.group(2) else 0
    is_draft = bool(re.search(r'(ipd|fpd|draft)', filename, re.IGNORECASE))
    # Sort key: final beats draft, higher revision beats lower.
    sort_key = (0 if is_draft else 1, revision)
    return base, sort_key
 
 
def filter_to_latest_revisions(pdf_dir: str) -> List[str]:
    """Given a directory that might contain multiple revisions of the same
    publication (e.g. both NIST.SP.800-171r2.pdf and NIST.SP.800-171r3.pdf),
    returns just the filenames for the highest (and non-draft, where
    possible) revision of each SP number. Files that don't match the
    NIST.SP.800-NNN naming pattern are passed through unfiltered, since we
    can't tell what they are.
    """
    all_pdfs = [f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf")]
    best_by_base: Dict[str, Any] = {}
    unmatched = []
 
    for filename in all_pdfs:
        base, sort_key = _parse_sp_number(filename)
        if base is None:
            unmatched.append(filename)
            continue
        if base not in best_by_base or sort_key > best_by_base[base][1]:
            best_by_base[base] = (filename, sort_key)
 
    kept = [f for f, _ in best_by_base.values()] + unmatched
 
    skipped = set(all_pdfs) - set(kept)
    if skipped:
        print(f"Skipping {len(skipped)} superseded/duplicate revision(s):")
        for f in sorted(skipped):
            print(f"  - {f}")
 
    return kept
 
 
def download_pdf(url: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    filename = url.split("/")[-1]
    out_path = os.path.join(out_dir, filename)
    if os.path.exists(out_path):
        return out_path
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(resp.content)
    return out_path
 
 
def extract_pdf_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages_text = []
    for page in reader.pages:
        try:
            pages_text.append(page.extract_text() or "")
        except Exception:
            continue
    text = "\n".join(pages_text)
 
    # NIST PDFs repeat a header/footer ("NIST SPECIAL PUBLICATION 800-53...")
    # on every page — strip obvious repeated short lines to avoid the index
    # filling up with hundreds of near-duplicate header chunks.
    lines = text.split("\n")
    from collections import Counter
    line_counts = Counter(l.strip() for l in lines if 0 < len(l.strip()) < 80)
    boilerplate = {l for l, c in line_counts.items() if c > 5}
    cleaned_lines = [l for l in lines if l.strip() not in boilerplate]
    return "\n".join(cleaned_lines)
 
 
def fetch_nist_documents(pdf_dir: str) -> List[Dict[str, Any]]:
    if not os.path.isdir(pdf_dir):
        raise FileNotFoundError(
            f"'{pdf_dir}' doesn't exist. Download NIST SP 800 PDFs there first "
            f"(see module docstring)."
        )
 
    all_chunks = []
    pdf_files = filter_to_latest_revisions(pdf_dir)
    if not pdf_files:
        print(f"Warning: no PDFs found in {pdf_dir}")
 
    for filename in pdf_files:
        print(f"Extracting {filename}...")
        pdf_path = os.path.join(pdf_dir, filename)
        text = extract_pdf_text(pdf_path)
        if not text.strip():
            print(f"  Warning: no extractable text in {filename} (scanned image?)")
            continue
 
        # e.g. "NIST.SP.800-53r5.pdf" -> "SP 800-53r5"
        sp_match = re.search(r'800-\d+\w*', filename)
        title = f"NIST SP {sp_match.group(0)}" if sp_match else filename
 
        chunks = chunk_text(
            text,
            source_meta={
                "source": "NIST SP 800",
                "title": title,
                "url": f"local:{filename}",
            },
        )
        all_chunks.extend(chunks)
 
    return all_chunks
 
 
def save_documents(docs: List[Dict[str, Any]], out_path: str) -> None:
    with open(out_path, "w") as f:
        json.dump(docs, f, indent=2)
    print(f"Saved {len(docs)} NIST SP 800 chunks to {out_path}")
 
 
if __name__ == "__main__":
    import sys
    pdf_dir = sys.argv[1] if len(sys.argv) > 1 else "/root/workspace/Unlearning/nist_sp800"
    documents = fetch_nist_documents(pdf_dir)
    save_documents(documents, "corpus_nist.json")
