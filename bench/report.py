"""Print the HTTP benchmark results as a Markdown table. Each cell is the median of the repeats."""

import json
import statistics
from pathlib import Path

RESULTS = Path(__file__).parent / "results" / "http"
COLUMNS = {
    "Output tokens/s": "output_throughput",
    "TTFT p50 (ms)": "p50_ttft_ms",
    "TTFT p99 (ms)": "p99_ttft_ms",
    "ITL p50 (ms)": "p50_itl_ms",
    "ITL p99 (ms)": "p99_itl_ms",
}


def main() -> None:
    print("| Clients | Server | " + " | ".join(COLUMNS) + " | Failed |")
    print("|---|---|" + "---|" * (len(COLUMNS) + 1))
    for concurrency in (1, 8, 32):
        for server in ("miniserve", "vllm"):
            runs = [
                json.loads(path.read_text())
                for path in sorted(RESULTS.glob(f"{server}-c{concurrency}-r*.json"))
            ]
            if not runs:
                continue
            cells = [statistics.median(run[key] for run in runs) for key in COLUMNS.values()]
            failed = sum(run["failed"] for run in runs)
            values = " | ".join(f"{cell:,.1f}" for cell in cells)
            print(f"| {concurrency} | {server} | {values} | {failed} |")


if __name__ == "__main__":
    main()
