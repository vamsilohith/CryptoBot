"""Make solana_bot/ importable from tests/ without installing as a package."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
