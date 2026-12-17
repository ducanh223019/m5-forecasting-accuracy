"""Điểm vào (entrypoint) của module cho lệnh `python -m m5_forecasting`."""

from __future__ import annotations

import sys

from m5_forecasting.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
