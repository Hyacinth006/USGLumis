"""Run from an installed copy. Optionally supply local benchmark JSONL."""
import json
import sys
from pathlib import Path

from usglumis import audit_gate

if __name__ == "__main__":
    if len(sys.argv) == 1:
        report = audit_gate(
            ["reject", "review", "accept", "reject"],
            [0.4, 0.91, 0.94, 0.2],
            baseline_kept=[True, True, True, False],
            failure_below=0.85,
        )
    else:
        with Path(sys.argv[1]).open(encoding="utf-8-sig") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        report = audit_gate(
            [r["decision"] for r in rows], [r["dice"] for r in rows], failure_below=0.85
        )
    print(json.dumps(report, indent=2, allow_nan=False))
