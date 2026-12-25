#!/usr/bin/env python3
"""Legacy entry point: print the shared checkout; never copy or patch runtime code.

Existing isolated runtimes are retained for their checkpoint-bound resumes.
New source-NLL jobs use the explicit opt-in implementation in the main checkout.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    print(ROOT)


if __name__ == "__main__":
    main()
