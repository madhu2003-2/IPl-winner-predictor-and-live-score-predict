"""Restore the data and trained models needed by the Render deployment."""
from pathlib import Path
import hashlib
import json
import tempfile
import zipfile

root = Path(__file__).resolve().parent
assets = root / "deploy_assets"
manifest = json.loads((assets / "manifest.json").read_text(encoding="utf-8"))
expected = {
    "data/ipl_matches_clean.csv",
    "data/ipl_ball_by_ball_clean.csv",
    "models/winner_model.joblib",
    "models/score_model.joblib",
    "models/live_match_win_model.joblib",
}

with tempfile.TemporaryFile() as combined:
    for part in manifest["parts"]:
        data = (assets / part["name"]).read_bytes()
        if len(data) != part["bytes"] or hashlib.sha256(data).hexdigest() != part["sha256"]:
            raise ValueError(f"Asset part is missing or damaged: {part['name']}")
        combined.write(data)
    combined.seek(0)
    with zipfile.ZipFile(combined) as archive:
        if set(archive.namelist()) != expected or archive.testzip() is not None:
            raise ValueError("The IPL asset archive is incomplete or damaged")
        archive.extractall(root, members=sorted(expected))
print("IPL datasets and prediction models restored successfully.")
