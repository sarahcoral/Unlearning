from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# Change this to your spreadsheet filename
EXCEL_FILE = "NIST_Publications.xlsx"

OUT_DIR = Path("nist_sp800")
OUT_DIR.mkdir(exist_ok=True)

df = pd.read_excel(EXCEL_FILE)

# Final publications only
df = df[df["Stage"] == "Final"]

# Special Publications only
df = df[df["Series"] == "SP"]

# SP 800 family only
df = df[df["Publication Number"].astype(str).str.startswith("800")]

# Keep only latest versions
df = df[df["SupersededBy"].isna()]

print(f"{len(df)} latest final SP800 publications found.")

session = requests.Session()

for _, row in tqdm(df.iterrows(), total=len(df)):
    url = row["URL"]

    filename = url.split("/")[-1]
    outfile = OUT_DIR / filename

    if outfile.exists():
        continue

    try:
        r = session.get(url, timeout=60)
        r.raise_for_status()

        with open(outfile, "wb") as f:
            f.write(r.content)

    except Exception as e:
        print(f"Failed: {filename}: {e}")

print("Done!")