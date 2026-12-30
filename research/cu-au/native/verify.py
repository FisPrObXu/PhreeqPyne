"""Verify build inputs and optionally the exact externally supplied reference runtime."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()
def compare(path,want):
    if digest(path)!=want:
        raise ValueError("Identity mismatch for "+path.name)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--runtime",type=Path)
    parser.add_argument("--rm-archive",type=Path)
    args=parser.parse_args()
    identity=json.loads((HERE/"identity.json").read_bytes())
    for name,expected in identity["source_sha256"].items():
        compare(HERE/name,expected)
    print("Recorded project source identities verified:",len(identity["source_sha256"]))
    if args.rm_archive is not None:
        compare(args.rm_archive,identity["rm_archive_sha256"])
        print("PhreeqcRM source archive identity verified.")
    if args.runtime is not None:
        m=args.runtime/"manifest.json"
        compare(m,identity["runtime_manifest_sha256"])
        manifest=json.loads(m.read_bytes())
        if manifest["files"]!=identity["runtime_sha256"]:
            raise ValueError("Unexpected runtime manifest entries")
        for name,d in manifest["files"].items():
            compare(args.runtime/name,d)
        print("Pinned runtime files verified:",len(manifest["files"]))
if __name__=="__main__": main()
