#!/usr/bin/env python3
"""Deterministic empirical benchmark dataset generator for loanprice-rs.

Stages two real Federal Reserve Financial Accounts (Z.1) CSV datasets matching
`loanprice-cli`'s `securitization_z1` schema (`series_id,date,value`) into
`benchmarks/data/`:
  - `parity.csv`: 2016-01-01 to 2026-07-01 window (430 rows, 10 series, ~15 KB)
    for fast cross-language deterministic parity checks (1,000 MC paths).
  - `scale.csv`: full 1945-10-01 to 2026-07-01 history (2,898 rows, 10 series,
    ~101 KB) for full-scale benchmarking (10,000 MC paths).

Primary source: `$REAL_DATA_DIR/securitization_real.csv` (Board of Governors of
the Federal Reserve System, Z.1 via FRED / FinObservatory). Never fabricates
or mocks empirical observations.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

SEED = 42
PARITY_START_DATE = "2016-01-01"
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
REQUIRED_HEADERS = ["series_id", "date", "value"]


def locate_securitization_csv() -> Path:
    candidates: list[Path] = []
    env_dir = os.environ.get("REAL_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / "securitization_real.csv")
    candidates.append(Path("/tmp/rust-econ-fleet/real_data/securitization_real.csv"))
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Could not locate real Federal Reserve Z.1 securitization_real.csv. "
        f"Checked: {[str(c) for c in candidates]}"
    )


def load_and_sort_rows(src: Path) -> list[tuple[str, str, str]]:
    with src.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or [h.strip() for h in reader.fieldnames] != REQUIRED_HEADERS:
            raise ValueError(
                f"Expected headers {REQUIRED_HEADERS} in {src}, got {reader.fieldnames}"
            )
        rows: list[tuple[str, str, str]] = []
        for raw in reader:
            sid = raw["series_id"].strip()
            dt = raw["date"].strip()
            val = raw["value"].strip()
            # Validate numeric value cleanly while preserving exact string formatting.
            num = float(val)
            if not math.isfinite(num):
                raise ValueError(f"Non-finite value for {(sid, dt)}: {val!r}")
            rows.append((sid, dt, val))
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows


def write_csv(dst: Path, rows: list[tuple[str, str, str]]) -> dict[str, object]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(REQUIRED_HEADERS)
        writer.writerows(rows)
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()
    dates = sorted({r[1] for r in rows})
    series = sorted({r[0] for r in rows})
    return {
        "path": str(dst.relative_to(REPO_ROOT)),
        "rows": len(rows),
        "bytes": dst.stat().st_size,
        "series_count": len(series),
        "min_date": dates[0],
        "max_date": dates[-1],
        "sha256": digest,
    }


def main() -> int:
    src = locate_securitization_csv()
    all_rows = load_and_sort_rows(src)
    parity_rows = [r for r in all_rows if r[1] >= PARITY_START_DATE]
    if not parity_rows:
        raise ValueError(f"No rows found with date >= {PARITY_START_DATE} in {src}")

    parity_meta = write_csv(DATA_DIR / "parity.csv", parity_rows)
    scale_meta = write_csv(DATA_DIR / "scale.csv", all_rows)

    manifest = {
        "seed": SEED,
        "schema": "securitization_z1",
        "source_file": str(src),
        "parity": parity_meta,
        "scale": scale_meta,
    }
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
