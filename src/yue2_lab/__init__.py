"""YuE2-ROCm-Lab: measure five implementations of one song request on one GPU.

Package layout
--------------
``config``    local paths (private ``lab.toml``) and fixed identities
``stages``    the S0..S4 switch matrix and the adjacent-stage diff guard
``plan``      frozen experiment plan for a suite
``runner``    drives U and S0..S4 generation, one isolated process per run
``ledger``    ``results.jsonl`` schema, validation and pairing
``score``     quality queue on top of the frozen WildSongBench evaluator
``compare``   absolute / paired / common-subset tables and charts
``listening`` blind dual-player pages for the private listening test
``doctor``    environment probe and artifact verification
"""

__version__ = "0.1.0"
