"""Runs the registered analyse() of v4n_brain_geometry_claude_20261216.py unchanged. The registered file takes its list of systems from the first
record and assumes a rat; alphabetical order puts a patient first (KeyError 'CA1'). Only the order in which records are read is reversed."""
import builtins, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_brain_geometry_claude_20261216 as G
G.sorted = lambda x, **k: builtins.sorted(x, reverse=True, **k)
G.analyse()
