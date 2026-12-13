#!/usr/bin/env python3
"""Start the standalone DataMark workbench or serve a Hub configuration."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from serve.runtime_launcher import ensure_runtime

    ensure_runtime(script=__file__)
    from serve.server import main

    raise SystemExit(main(standalone_port=8765))
