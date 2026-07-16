# RAG for the Textbook Generation Pipeline

Grounds Stage 2 (bullet points) and Stage 3 (chapters) of `generate_local.py`
in real reference material — NIST SP 800, CISA KEV, Wikipedia cybersecurity
categories, and OWASP Cheat Sheets — instead of relying only on the model's
parametric knowledge.

## How it works

```
ingest_*.py  -->  corpus_*.json  -->  build_index.py  -->  index/  -->  retriever.py  -->  generate_local.py
(4 sources)       (chunks +          (embed + FAISS)      (index.faiss,   (top-k search)    (--rag-index-dir)
                   metadata)                                metadata.json)
```

Each ingester produces a `corpus_<name>.json` file: a flat list of
`{"text", "source", "title", "url"}` chunks. `build_index.py` merges all of
them, embeds every chunk with a local model, and builds a FAISS index.
`retriever.py` loads that index and answers "give me the top-k chunks for
this query" — that's the piece `generate_local.py` calls during generation.

## 1. Build the corpus

```bash
pip install -r requirements.txt

# OWASP — works out of the box, just clones a public GitHub repo
python ingest_owasp.py

# CISA KEV — one public JSON feed, no auth needed
python ingest_cisa_kev.py

# Wikipedia — public MediaWiki API, no key needed
python ingest_wikipedia.py

# NIST SP 800 — no single bulk endpoint, so this reads local PDFs.
# Download the SP 800 docs you want from https://csrc.nist.gov/publications/sp800
# into a folder (e.g. nist_pdfs/), then:
python ingest_nist.py nist_pdfs
```

Each script writes `corpus_<name>.json` in the current directory. Run
whichever subset you want — `build_index.py` will pick up whatever
`corpus_*.json` files exist.

**Note on NIST**: I couldn't verify live NIST URLs from my sandbox (nist.gov
isn't on its network allowlist), so rather than hand you possibly-stale
hardcoded links, `ingest_nist.py` works off PDFs you download yourself. If
you want to automate that step, csrc.nist.gov publishes a JSON index of all
publications at `https://csrc.nist.gov/CSRC/media/feeds/metanorma/index.json`
— fetch it once, filter for `"800-"`, and loop `download_pdf()` over the
matching URLs.

## 2. Build the index

```bash
python build_index.py --corpus-dir . --out-dir index
```

Uses `BAAI/bge-small-en-v1.5` (local, free, ~130MB, no API key) — chosen
over the more common MiniLM because it's trained specifically for
retrieval and scores higher on retrieval benchmarks at a similar size.
First run downloads the model from Hugging Face (needs internet access
once; cached after that).

## 3. Use it in generation

```bash
python generate_local.py \
  --provider vllm \
  --model-name mistralai/Mistral-7B-Instruct-v0.3 \
  --keyword cybersecurity \
  --rag-index-dir index \
  --rag-k 3
```

Omitting `--rag-index-dir` runs the pipeline exactly as before (no RAG) —
nothing about the existing behavior changes unless you opt in.

- **Bullet-point stage**: retrieves using `"{subfield} {keyword}"` as the
  query — broad, topical grounding for the bullet points themselves.
- **Chapter stage**: retrieves per-bullet-point (using the bullet point
  text as the query) — more targeted, since this is where the actual prose
  gets written and factual grounding matters most. Retrieval happens once
  per bullet point, not once per chapter sample, so `--num-chapters-per-bp`
  doesn't multiply retrieval calls.

Retrieved passages are appended to the existing prompts as a labeled
reference block, with an explicit instruction not to quote verbatim —
synthesize into the generated prose instead. Passage source/title tags
carry through so you can tell which parts of the generated corpus were
grounded in which underlying document, if you want to audit that later.

## Notes / things you may want to tune

- **`--rag-k`**: 3 is a reasonable default. Push higher if chapters feel
  thin on specifics; push lower (or drop NIST/CISA) if you notice the
  model starting to closely paraphrase source text — copyright and
  "genuinely synthetic" both argue for less-literal reliance on any one
  passage.
- **Corpus balance**: OWASP will dominate chunk count (guides are long and
  numerous) relative to CISA KEV (short, one-per-CVE) unless you cap how
  many Wikipedia pages/NIST docs you pull in. If unlearning eval results
  look skewed toward one sub-source, check `metadata.json`'s `source`
  field counts.
- **Chunk size**: `chunking.py` defaults to ~220 words with ~40-word
  overlap — tuned for splicing into prompts without ballooning token
  usage. Adjust `target_words` in `chunk_text()` if you want denser or
  sparser context blocks.
