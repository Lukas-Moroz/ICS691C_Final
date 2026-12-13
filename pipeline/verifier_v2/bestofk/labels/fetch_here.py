"""Run data_relational/fetch_inside_tasks.py unchanged, but download into bestofk/labels/raw (writable) instead of
data_relational/raw. Usage: python fetch_here.py <task> ... --episodes N"""
import sys
from pathlib import Path
V = Path("/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2")
sys.path.insert(0, str(V / "data_relational"))
import fetch_inside_tasks as F  # noqa: E402
F.HERE = Path(__file__).resolve().parent
F.main()
