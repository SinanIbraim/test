from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "run" / "experiments"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
