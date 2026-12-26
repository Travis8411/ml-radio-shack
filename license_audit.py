import os
import re
import sys

CODE_EXTS = (".py", ".md", ".txt", ".json")
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "checkpoints", "map_cache", "training_captures", "recordings", "captures", "exports", "build", "dist", "logs", ".train_backups"}

GPL_PAT = re.compile(r"GNU General Public License|GPLv[23]|AGPL|Copyright \(C\) .*?(WSJT|Fldigi|QSSTV|Hamlib)", re.IGNORECASE)
SECRET_PAT = re.compile(r"(api_key|password|secret_token)\s*=\s*['\"][^'\"]{6,}['\"]", re.IGNORECASE)
CALLSIGN_DEFAULT_PAT = re.compile(r'["\']KQ4VQC["\']')

warnings = []
errors = []

print("=== Clean-Room License, Attribution & GitHub Hygiene Audit ===")
for req in ("LICENSE", "THIRD_PARTY_NOTICES.md", ".gitignore", "README.md", "requirements.txt"):
    if not os.path.exists(req):
        errors.append(f"Missing required repo file: {req}")
    else:
        print(f"  [OK]   Present: {req}")

with open("shack/aprs_map.py", "r", encoding="utf-8") as f:
    if "OpenStreetMap contributors" in f.read():
        print("  [OK]   OSM ODbL attribution present in shack/aprs_map.py")
    else:
        errors.append("Missing OpenStreetMap attribution in shack/aprs_map.py")

callsign_hits = []
for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
    for fn in sorted(files):
        path = os.path.join(root, fn)
        sz_mb = os.path.getsize(path) / (1024 * 1024)
        if sz_mb > 50.0:
            errors.append(f"Large file (>50 MB) outside ignored dirs: {path} ({sz_mb:.1f} MB)")
        if not fn.endswith(CODE_EXTS) or fn in ("license_audit.py", "THIRD_PARTY_NOTICES.md", "shack_config.json", "shack_log.adi", "shack_log.csv"):
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        if GPL_PAT.search(txt):
            errors.append(f"Potential GPL/copied copyright header found in: {path}")
        if SECRET_PAT.search(txt):
            errors.append(f"Potential hardcoded secret found in: {path}")
        if CALLSIGN_DEFAULT_PAT.search(txt):
            callsign_hits.append(path)

if callsign_hits:
    warnings.append(
        f"Personal callsign default 'KQ4VQC' appears in {len(callsign_hits)} file(s): {', '.join(callsign_hits[:5])}. "
        "(Fine if you want your callsign as default on GitHub, or swap to 'N0CALL' before publishing.)"
    )

for w in warnings:
    print(f"  [WARN] {w}")
for e in errors:
    print(f"  [FAIL] {e}")

if errors:
    print(f"\nAUDIT FAILED: {len(errors)} error(s).")
    sys.exit(1)
print("\nAUDIT PASSED: Clean-room code, valid attribution, no GPL contamination or leaked secrets!")
