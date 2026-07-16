"""
Ingests the CISA Known Exploited Vulnerabilities (KEV) catalog.

Source: https://www.cisa.gov/known-exploited-vulnerabilities-catalog
Raw feed: https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json

This is a single JSON file (no auth, no rate limiting concerns), so no
chunking library is needed here — each CVE entry becomes its own short
document, since KEV entries are already paragraph-sized and self-contained.

NOTE: cisa.gov is not reachable from this sandbox's network allowlist, so
this script is untested here. It should run fine in an environment with
normal internet access — the endpoint is a plain public JSON file.
"""

import json
import requests
from typing import List, Dict, Any

KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"


def fetch_kev_documents(url: str = KEV_URL) -> List[Dict[str, Any]]:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    docs = []
    for vuln in data.get("vulnerabilities", []):
        # Compose a readable paragraph from the structured fields — this
        # reads naturally when spliced into a generation prompt, rather
        # than dumping raw JSON.
        text = (
            f"{vuln.get('vendorProject', '')} {vuln.get('product', '')} "
            f"contains a vulnerability tracked as {vuln.get('cveID', '')}: "
            f"{vuln.get('vulnerabilityName', '')}. {vuln.get('shortDescription', '')} "
            f"Required action: {vuln.get('requiredAction', '')} "
            f"Due date: {vuln.get('dueDate', '')}."
        ).strip()

        docs.append({
            "text": text,
            "source": "CISA KEV",
            "title": vuln.get("cveID", "unknown-cve"),
            "url": f"https://nvd.nist.gov/vuln/detail/{vuln.get('cveID', '')}",
        })

    return docs


def save_documents(docs: List[Dict[str, Any]], out_path: str) -> None:
    with open(out_path, "w") as f:
        json.dump(docs, f, indent=2)
    print(f"Saved {len(docs)} CISA KEV documents to {out_path}")


if __name__ == "__main__":
    documents = fetch_kev_documents()
    save_documents(documents, "corpus_cisa_kev.json")
