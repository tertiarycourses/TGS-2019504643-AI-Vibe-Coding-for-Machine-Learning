from pathlib import Path
import hashlib,json
R=Path(__file__).parent; m=json.loads((R/"output/manifest.json").read_text())
for rel,digest in m["files"].items():
    assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==digest, rel
print("Manifest verification PASS")
