"""Frozen 2023-only history worker. No 2024 response updates."""
import sys

from .cost import Wave, measure, worker

if __name__ == "__main__":
    if len(sys.argv)==3:
        measure(*sys.argv[1:], frozen=True)
    else:
        worker(*sys.argv[1:], engine=Wave)
