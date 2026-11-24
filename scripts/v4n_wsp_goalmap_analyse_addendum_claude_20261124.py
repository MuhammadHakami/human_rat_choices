"""ADDENDUM (Claude, 2026-11-24): the registered script's analyse() unpacks two fields per arm but arms carry three (crash, no
outcome read). This runs the registered analyse() unchanged with the arm tuples trimmed to (base, code); nothing else differs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_wsp_goalmap_claude_20261124 as W
W.ARMS = {a: v[:2] for a, v in W.ARMS.items()}; W.analyse()
