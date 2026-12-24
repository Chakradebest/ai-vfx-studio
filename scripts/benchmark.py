"""Run the benchmark and write docs/benchmarks/results.json. Usage: uv run python scripts/benchmark.py [--long]"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.diagnostics.benchmark import run_benchmark  # noqa: E402
from studio.jobs.context import JobContext  # noqa: E402

if __name__ == "__main__":
    r = run_benchmark(JobContext(), quick="--long" not in sys.argv, report=ROOT / "docs/benchmarks/results.json")
    for x in r["rows"]:
        extra = {k: v for k, v in x.items() if k not in ("name", "value", "unit")}
        print(f"{x['name']:52} {x['value']:>9} {x['unit']} {extra or ''}")
