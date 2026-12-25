"""Verify original source/evidence bytes, Python syntax and optionally installed weights."""
import argparse
import ast
import csv
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def rows(rel):
    with (ROOT/rel).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",action="store_true")
    a=p.parse_args()
    verified=0; errors=[]; code=0
    for r in rows("docs/source_inventory.csv"):
        target=ROOT/r["destination"]
        if not target.is_file() or digest(target)!=r["sha256"]:
            errors.append("Missing or changed original: "+r["destination"])
        else: verified+=1
    for r in rows("docs/report_original_figure_manifest.csv"):
        if not r["disposition"].startswith("public"): continue
        target=ROOT/r["path"]
        if not target.is_file() or digest(target)!=r["sha256"]: errors.append("Missing or changed report figure: "+r["path"])
        else: verified+=1
    for branch in ("image_segmentation","video_segmentation","tools"):
        for f in (ROOT/branch).rglob("*.py"):
            try:
                ast.parse(f.read_text(encoding="utf-8-sig"),filename=str(f))
                code+=1
            except (SyntaxError,UnicodeError) as e: errors.append(str(e))
    if a.weights:
        for r in rows("weights/model_registry.csv"):
            target=ROOT/r["expected_path"]
            if not target.is_file() or digest(target)!=r["sha256"]: errors.append("Missing or changed weight: "+r["expected_path"])
            else: verified+=1
    print(f"Original hash checks: {verified}; Python syntax checks: {code}")
    if errors:
        print("\n".join(errors))
        raise SystemExit(1)
    print("PASS: static integrity only, not full runtime validation.")
if __name__=="__main__":
    main()
