#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ACS Synthetic Biology Tier-2 clean-room hygiene and SHA-256 manifest entrypoint (v2.2.0)."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import verify_r64_tier2_privacy

def main() -> int:
  res = verify_r64_tier2_privacy.main()
  return 0 if res is None else int(res)

if __name__ == "__main__":
  raise SystemExit(main())
