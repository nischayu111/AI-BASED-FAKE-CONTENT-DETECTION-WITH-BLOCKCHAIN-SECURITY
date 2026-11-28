"""Download all configured models and run a self-test. Shows exactly which model fails and why."""
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fakeguard.config import get_settings
from fakeguard.selfcheck import run_selfcheck


def main():
    s = dataclasses.replace(get_settings(), backend="local")  # force local download
    print("Downloading/loading models (can take several minutes, ~0.3-0.5 GB each)...")
    rows = run_selfcheck(s)
    bad = 0
    for r in rows:
        if r["ok"]:
            print(f"[OK]   {r['kind']:5} {r['model']}  ({r['seconds']}s)")
        else:
            bad += 1
            print(f"[FAIL] {r['kind']:5} {r['model']}\n       {r['error']}")
    print(f"\n{len(rows) - bad} of {len(rows)} models working.")
    if bad:
        print("Failed models are skipped at analysis time. Check your internet connection / disk space, or edit "
              "TEXT_MODELS / IMAGE_MODELS in .env.")
    return 1 if bad == len(rows) else 0


if __name__ == "__main__":
    sys.exit(main())
