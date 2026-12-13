#!/usr/bin/env python3
"""Public entry for exporting completed training runs to standalone INT4."""
from twinquant.exporting.cli import export_main

if __name__ == "__main__":
    raise SystemExit(export_main())
