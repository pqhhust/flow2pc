The MMFM core implementation under `_source/src/mmfm/` (`__init__.py`,
`models.py`, `multi_marginal_fm.py`, `utils.py`) is copied verbatim from the
upstream `MMFM` checkout at revision
`a6f0cbf9d4c05bd86476845e97915fa779b8e283`. The upstream Apache License 2.0
notice (Copyright 2024 Genentech, Inc.) is retained in `LICENSE`.

Verified SHA-256 digests of the vendored upstream files:

- `src/mmfm/models.py`: `2370cd10138dd7ee55529778e230f9b17193fc1eaa2584b0fb58f37e1ee5d36f`
- `src/mmfm/multi_marginal_fm.py`: `b317c7837f2299190f3b013e4929d5c5029f9caf1c6800587b163b40cb5fab09`
- `src/mmfm/utils.py`: `df07fc778383a386313d9099e0a52373a4aaab78b98c919bd49cf7f47b34e5e0`

The files are kept unmodified so existing MMFM teacher checkpoints retain
exact source-provenance SHA-256 compatibility.
