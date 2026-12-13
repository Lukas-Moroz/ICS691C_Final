"""Count rows of the new INSIDE label tables and compare their schema with the pooled inside_v2 component."""
import glob
from pathlib import Path

import pyarrow.parquet as pq

V = Path("/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2")
ref = pq.ParquetFile(V / "train_sets/inside_v2_truth/samples.parquet")
refx = pq.ParquetFile(V / "train_sets/inside_v2_truth/samples_extra.parquet")
print("ref rows", ref.metadata.num_rows, "cols", ref.schema.names)
print("ref extra cols", refx.schema.names)
tot = 0
for f in sorted(glob.glob(str(V / "bestofk/labels/built/task*/samples.parquet"))):
    p = pq.ParquetFile(f)
    x = pq.ParquetFile(f.replace("samples.parquet", "samples_extra.parquet"))
    n = p.metadata.num_rows
    tot += n
    same = p.schema.names == ref.schema.names and x.schema.names == refx.schema.names
    t = pq.read_table(f, columns=["label", "split"]).to_pandas()
    print(Path(f).parent.name, n, "schema_match" if same else f"SCHEMA DIFF {set(p.schema.names) ^ set(ref.schema.names)} {set(x.schema.names) ^ set(refx.schema.names)}",
          "pos", int((t.label == 1).sum()), "splits", dict(t.split.value_counts()))
print("TOTAL", tot)
