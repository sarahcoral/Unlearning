import pandas as pd

# create dataset schema
df = pd.DataFrame(columns=[
    "pair_id",
    "variant",
    "text",
])

df.to_parquet(
    "dataset.parquet",
    compression="zstd",
    index=False
)
