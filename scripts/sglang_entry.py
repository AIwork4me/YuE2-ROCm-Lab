#!/usr/bin/env python3
"""Console entry for the source checkout of the patched SGLang (spawn-safe).

Equivalent to the research project's ``f10_sglang_entry.py``: it only sets
``argv[0]`` so that the CLI prints itself as ``sglang`` and hands over to
``sglang.cli.main:main``. The package itself is imported from the isolated
runtime copy through PYTHONPATH (see yue2_lab.stages.effective_env).
"""

import sys

from sglang.cli.main import main

if __name__ == "__main__":
    sys.argv[0] = "sglang"
    main()
