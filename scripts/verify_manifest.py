"""Check every file listed in MANIFEST.csv against its SHA-256. Run from the repository root:
    python scripts/verify_manifest.py
"""
import csv, hashlib, os, sys

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

bad, missing, n = [], [], 0
with open("MANIFEST.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        n += 1
        p = row["path"]
        if not os.path.exists(p):
            missing.append(p)
        elif sha256(p) != row["sha256"]:
            bad.append(p)
print(f"{n} files checked: {n - len(bad) - len(missing)} OK, {len(bad)} changed, {len(missing)} missing")
for p in bad: print("CHANGED", p)
for p in missing: print("MISSING", p)
sys.exit(1 if bad or missing else 0)
