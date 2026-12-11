#!/usr/bin/env python3
"""Thin convenience wrapper invoking neural_daophot.cli.main()."""

from __future__ import annotations

from neural_daophot.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
