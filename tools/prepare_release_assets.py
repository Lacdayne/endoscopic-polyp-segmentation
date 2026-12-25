"""Prepare original model weights for local inference or GitHub Releases.
No network requests, model deserialization, training or Git operations.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def verified_copy(source, destination, expected):
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if digest(destination)==expected:
            return "already verified"
        raise RuntimeError(f"Refusing to overwrite different file: {destination}")
    tmp=destination.with_name(destination.name+".partial")
    if tmp.exists():
        raise RuntimeError(f"Remove incomplete temporary copy first: {tmp}")
    try:
        h=hashlib.sha256()
        with tmp.open("xb") as out:
            for block in iter(lambda:source.read(4*1024*1024),b""):
                out.write(block)
                h.update(block)
        if h.hexdigest()!=expected:
            raise RuntimeError(f"SHA-256 mismatch: {destination}")
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    return "verified"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument("--archives",type=Path,help="Folder containing the original six ZIP files")
    src.add_argument("--release-dir",type=Path,help="Folder containing downloaded release assets")
    src.add_argument("--local-image",type=Path,help="Original U-2-Net folder; also specify --local-video")
    p.add_argument("--local-video",type=Path)
    p.add_argument("--mode",choices=["install","release"],default="install")
    p.add_argument("--out",type=Path,default=ROOT/"release_assets")
    p.add_argument("--key-only",action="store_true",help="Copy only image, teacher and temporal inference weights")
    a=p.parse_args()
    if a.local_image is not None and a.local_video is None:
        p.error("--local-image requires --local-video")
    with (ROOT/"weights/model_registry.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    if a.key_only:
        rows=[r for r in rows if r["smoke_test"].startswith("PASS")]
    for r in rows:
        target=ROOT/r["expected_path"] if a.mode=="install" else a.out/r["release_asset"]
        if a.archives:
            with zipfile.ZipFile(a.archives/r["archive"]) as z, z.open(r["archive_member"]) as source:
                status=verified_copy(source,target,r["sha256"])
        else:
            if a.release_dir:
                original=a.release_dir/r["release_asset"]
            else:
                branch,rel=r["expected_path"].split("/",1)
                original=(a.local_image if branch=="image_segmentation" else a.local_video)/rel
            with original.open("rb") as source:
                status=verified_copy(source,target,r["sha256"])
        print(f'{r["release_asset"]}: {status}')
    print(f"{len(rows)} original checkpoint files verified. No training or upload performed.")

if __name__=="__main__":
    main()
