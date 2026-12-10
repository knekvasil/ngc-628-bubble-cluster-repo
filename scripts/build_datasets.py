#!/usr/bin/env python3
"""Build the harmonised bubble/cluster products and audit summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Make ``src`` importable when running this file directly.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sb_review.catalogs import build_all  # noqa: E402


def main() -> None:
    audit = build_all()
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
