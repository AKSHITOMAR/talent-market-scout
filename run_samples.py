"""Generate the two required sample runs into samples/ (needs real API keys).
   python run_samples.py"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from src.scout.runner import run  # noqa: E402

RUNS = {
    "01_clear_data_analyst_bangalore": ({"role": "Data Analyst", "location": "Bangalore"}, None),
    "02_ambiguous_engineer_texas": ({"role": "Engineer", "location": "Texas"},
                                    ["Software engineer (backend)", "Dallas-Fort Worth area"]),
}

for name, (inputs, canned) in RUNS.items():
    asked = []

    def ask(payload):
        asked.append(payload)
        print(f"[{name}] agent asked: {payload['questions']} -> answering {canned}")
        return canned
    out = run(inputs, ask)
    dest = Path("samples") / name
    dest.mkdir(parents=True, exist_ok=True)
    for f in ("brief.json", "brief.md", "questions.json"):
        shutil.copy(Path(out["output_dir"]) / f, dest / f)
    (dest / "pause_payload.json").write_text(json.dumps([a for a in asked], indent=2))
    print(f"[{name}] saved to {dest}")
