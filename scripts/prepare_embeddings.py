"""Cut Yambda's full embeddings.parquet (7.72M tracks, 13.8 GB) down to the 50M catalog.

Why: the split adds every embedded track to the item index, so the full file would make
|I| ~7.7M instead of the paper's 934,057 and break full-catalog metrics. Reading the full
file at once also needs more RAM than a 16 GB laptop has, so we stream it row group by
row group and keep only tracks that appear in multi_event.parquet.

Usage: python scripts/prepare_embeddings.py <full embeddings.parquet> data/raw/50m
"""
import sys
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def main(full_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    items = pl.read_parquet(out / "multi_event.parquet", columns=["item_id"])["item_id"].unique()
    keep = pa.array(items.to_numpy())
    src = pq.ParquetFile(full_path)
    writer, kept = None, 0
    for g in range(src.num_row_groups):
        t = src.read_row_group(g, columns=["item_id", "normalized_embed"])
        t = t.filter(pc.is_in(t["item_id"], value_set=keep.cast(t["item_id"].type)))
        if writer is None:
            writer = pq.ParquetWriter(out / "embeddings.parquet", t.schema)
        writer.write_table(t)
        kept += t.num_rows
    writer.close()
    print(f"kept {kept:,} of {src.metadata.num_rows:,} embedded tracks "
          f"({kept / len(items):.1%} of the {len(items):,} tracks in the events)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
