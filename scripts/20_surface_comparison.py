#!/usr/bin/env python3
"""Run the matched rigid-lid/free-surface baroclinic-instability comparison."""
from pathlib import Path
import runpy

if __name__=='__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'tools/compare_multilayer_surfaces.py'),run_name='__main__')
