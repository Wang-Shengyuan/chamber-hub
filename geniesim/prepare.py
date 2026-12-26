"""Materialize or verify the pinned assets with the checkout's own downloader."""

import argparse
import json
import os
import sys
from pathlib import Path

SELECTORS = [
    "g2op_if",
    "manip",
    "spatial",
    "dexmanip",
    "finemanip",
    "wbc",
    "crsemb",
    "robust",
]
BASE_REV = "12f41e388a953cc2aeb0fe5b8eb516750c8321d9"
EXTRA_REV = "34e5a838eaf4a1fa69d947c395bc8f44bc0cda56"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    source = Path(os.environ["CHAMBER_ASSET_GENIESIM_SOURCE"])
    root = Path(os.environ["CHAMBER_ASSET_GENIESIM_ASSETS"])
    sys.path.insert(0, str(source / "source/geniesim_cli/src"))
    from geniesim_cli.commands import assets

    plan = assets.plan(assets.load_index(), SELECTORS, source="huggingface")
    if plan["revision"] != BASE_REV:
        raise SystemExit(
            "Unexpected upstream index. Check the source revision in dataset.toml."
        )
    plan["endpoint"] = os.environ.get("HF_ENDPOINT", plan["endpoint"])
    extra = json.loads(Path(__file__).with_name("supplement.json").read_text())
    paths = {row["path"] for row in plan["files"]}
    if any(row["path"] in paths for row in extra):
        raise SystemExit("Supplement overlaps the base asset index")
    # Keep the upstream receipt for the base release. Use its verified
    # transfer routine for the additional USD references from the newer tree.
    if not args.verify_only:
        assets.download(plan, root)
        with assets.destination_lock(root):
            for row in extra:
                path = assets.target_path(root, row["path"])
                if assets.valid(path, row):
                    continue
                if path.exists():
                    raise SystemExit(f"Existing asset has different content: {path}")
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = assets.target_path(root, row["path"] + ".part")
                assets.transfer({**plan, "revision": EXTRA_REV}, row, partial)
                partial.replace(path)
    rows = plan["files"] + extra
    result = assets.verify({**plan, "files": rows, "file_count": len(rows)}, root)
    if result["errors"]:
        raise SystemExit(f"Missing or corrupt assets: {result['errors']}")
    print(f"Verified {len(rows)} assets by SHA-256")


if __name__ == "__main__":
    main()
