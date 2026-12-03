"""Download and extract the official NASA C-MAPSS archive when available."""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATASET_URL = "https://ti.arc.nasa.gov/c/6/"
EXPECTED = {"train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"}


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    missing = EXPECTED - {path.name for path in DATA_DIR.glob("*.txt")}
    if not missing:
        print(f"All required FD001 files are already present in {DATA_DIR}")
        return 0

    archive_path = DATA_DIR / "CMAPSSData.zip"
    try:
        request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "PredictiveMaintenanceDashboard/1.0"})
        with urllib.request.urlopen(request, timeout=45) as response, archive_path.open("wb") as archive_file:
            archive_file.write(response.read())
        if not zipfile.is_zipfile(archive_path):
            raise zipfile.BadZipFile("NASA download did not return a ZIP archive.")
        with zipfile.ZipFile(archive_path) as archive:
            members = {Path(member.filename).name: member for member in archive.infolist() if not member.is_dir()}
            absent = EXPECTED - members.keys()
            if absent:
                raise FileNotFoundError(f"Archive does not contain: {', '.join(sorted(absent))}")
            for filename in EXPECTED:
                (DATA_DIR / filename).write_bytes(archive.read(members[filename]))
        archive_path.unlink(missing_ok=True)
        print(f"NASA FD001 files downloaded and extracted to {DATA_DIR}")
        return 0
    except (OSError, urllib.error.URLError, zipfile.BadZipFile) as error:
        if archive_path.exists():
            archive_path.unlink()
        print(f"Automatic download was not completed: {error}", file=sys.stderr)
        print("\nDownload CMAPSSData.zip from the official NASA Prognostics Data Repository:", file=sys.stderr)
        print("https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/", file=sys.stderr)
        print(f"Extract train_FD001.txt, test_FD001.txt, and RUL_FD001.txt into: {DATA_DIR}", file=sys.stderr)
        print("You can also run the explicitly synthetic demonstration with: python -m src.train_model --demo-data", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())