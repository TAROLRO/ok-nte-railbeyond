"""Build the installable .okscript archive for this plugin.

Run from any directory:
    python build.py
"""

import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLUGIN_ID = "nte-railbeyond"
MANIFEST = ROOT / "manifest.json"
OUTPUT = ROOT / "dist" / f"{PLUGIN_ID}.okscript"
TEMPLATE_DIR = ROOT / "assets" / "templates"
BASE_FILES = [
    "manifest.json",
    "rail_beyond_task.py",
    "rail_beyond_profile.json",
    "README.md",
    "CHANGELOG.md",
    "LICENSE",
]
TEMPLATE_NAME = re.compile(r"^.+_\d+x\d+_\d+_\d+\.png$")


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("file_name") != PLUGIN_ID:
        raise SystemExit("manifest.file_name must match PLUGIN_ID")

    templates = sorted(TEMPLATE_DIR.glob("*.png"))
    if not templates:
        raise SystemExit(f"no template PNGs found in {TEMPLATE_DIR}")
    invalid = [p.name for p in templates if not TEMPLATE_NAME.fullmatch(p.name)]
    if invalid:
        raise SystemExit(f"invalid template filenames: {invalid}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in BASE_FILES:
            source = ROOT / name
            if not source.is_file():
                raise SystemExit(f"missing required file: {name}")
            archive.write(source, f"{PLUGIN_ID}/{name}")
        for template in templates:
            archive.write(template, f"{PLUGIN_ID}/assets/templates/{template.name}")
    print(f"built: {OUTPUT} ({OUTPUT.stat().st_size} bytes, {len(templates)} templates)")


if __name__ == "__main__":
    main()
