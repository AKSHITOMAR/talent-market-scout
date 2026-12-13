"""CLI:  python main.py "Data Analyst" "Bangalore"   [--approve-plan]"""
import argparse
import sys

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from src.scout.runner import run  # noqa: E402


def ask(payload: dict):
    if payload["type"] == "clarify":
        print("\n[PAUSED] I need a bit more information:")
        return [input(f"  {i}. {q}\n     > ") for i, q in enumerate(payload["questions"], 1)]
    p = payload["plan"]
    print("\n[PAUSED] Proposed search plan:")
    for k, v in p.items():
        print(f"   {k}: {v}")
    return input("   Press Enter to approve, or type changes > ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("role"); ap.add_argument("location")
    ap.add_argument("--seniority"); ap.add_argument("--remote"); ap.add_argument("--currency")
    ap.add_argument("--details"); ap.add_argument("--approve-plan", action="store_true")
    a = ap.parse_args()
    out = run({"role": a.role, "location": a.location, "seniority": a.seniority or "",
               "remote": a.remote or "", "currency": a.currency or "", "details": a.details or "",
               "approve_plan": a.approve_plan}, ask)
    print("\n" + out["markdown"])
    print(f"Saved to {out['output_dir']}/")
