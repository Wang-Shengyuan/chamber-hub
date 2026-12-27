"""RoboTwin 2.0. Report Easy and Hard independently and audit resampled scenes."""

import argparse
import hashlib
import json
import re
import tomllib
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def _config_names(record):
    """Read only episode, plan and declared adapter settings, never a task default."""
    if record.get("config_name") is not None:
        yield record["config_name"]
    for key in ("reset_info", "plan", "metadata", "chamber", "world", "adapter_kwargs"):
        nested = record.get(key)
        if isinstance(nested, dict):
            yield from _config_names(nested)


def _seed(row, *keys):
    values = set()
    for source in (row, row.get("reset_info") or {}):
        for key in keys:
            value = source.get(key)
            if value is None:
                continue
            if type(value) is not int or not 0 <= value < 2**32:
                raise ValueError(f"{row['task_id']}: invalid {key} {value!r}")
            values.add(value)
    if len(values) > 1:
        raise ValueError(f"{row['task_id']}: conflicting {keys[0]} values")
    return next(iter(values), None)


def _manifest_identity(label, plan):
    digest, count = plan.get("sha256"), plan.get("count")
    if (
        type(count) is not int
        or count <= 0
        or not isinstance(digest, str)
        or not re.fullmatch("[0-9a-f]{64}", digest)
    ):
        raise ValueError(f"{label}: invalid scene manifest digest or count")
    return digest, count


def _verify_manifest(label, manifest, scenes):
    digest, count = manifest
    if any(index >= count for index in scenes):
        raise ValueError(f"{label}: episode index outside scene manifest")
    # An incomplete shard cannot authenticate the full list. Never hash a
    # sorted set of scenes: the index-to-scene assignment is part of the plan.
    verified = len(scenes) == count
    if verified:
        ordered = [scenes[i] for i in range(count)]
        payload = json.dumps(ordered, separators=(",", ":")).encode()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"{label}: scene manifest digest mismatch")
    return {"sha256": digest, "count": count, "verified": verified}


def _audit_task(task, config, rows, warnings):
    label = f"{task} ({config})"
    scenes, indices = {}, {}
    seen, sources = set(), set()
    manifest = None
    for row in rows:
        scene = _seed(row, "scene_seed")
        index = _seed(row, "seed_idx", "requested_seed", "seed")
        if scene is not None:
            if scene in seen:
                warnings.append(f"Duplicate scene_seed {scene} in {label}")
            seen.add(scene)
        if row.get("status", "ok") != "ok":
            continue
        plan = (row.get("native_scores") or {}).get("scene_plan") or {}
        source = plan.get("source", "unknown")
        sources.add(source)
        if source == "manifest":
            identity = _manifest_identity(label, plan)
            if manifest is not None and identity != manifest:
                raise ValueError(f"{label}: conflicting scene manifest")
            manifest = identity
            if scene is None or index is None:
                raise ValueError(f"{label}: missing manifest index or scene_seed")
        if scene is None or index is None:
            continue
        if indices.setdefault(scene, index) != index:
            raise ValueError(f"{label}: scene_seed {scene} reused across episodes")
        if index in scenes:
            raise ValueError(f"{label}: duplicate episode index {index}")
        scenes[index] = scene
    receipt = (
        _verify_manifest(label, manifest, scenes) if manifest is not None else None
    )
    return sources, len(scenes), receipt


def score(rows):
    root = Path(__file__).parent
    dataset = tomllib.loads((root / "dataset.toml").read_text())
    catalog = {path.parent.name for path in root.glob("tasks/*/task.toml")}
    protocol = dataset["defaults"]["chamber"]["episode_space"]["groups"]
    expected = protocol["episodes_per_task"]
    groups = {name: defaultdict(list) for name in protocol["config_names"]}
    warnings = []
    for row in rows:
        task = row["task_id"]
        # Failed resets still count against the planned difficulty.
        names = set(_config_names(row))
        if not names:
            raise ValueError(f"{task}: missing config_name in episode or plan")
        if len(names) != 1:
            raise ValueError(f"{task}: conflicting config_name values: {sorted(names)}")
        config = names.pop()
        if config not in groups:
            warnings.append(f"Unknown config_name {config} for {task}")
            continue
        groups[config][task].append(row)

    result = {}
    for config, tasks in groups.items():
        sources, manifests, rates = set(), {}, []
        complete = verified = 0
        for task, trials in sorted(tasks.items()):
            origins, count, receipt = _audit_task(task, config, trials, warnings)
            sources.update(origins)
            complete += count == expected
            if receipt is not None:
                manifests[task] = receipt
                verified += (
                    receipt["verified"]
                    and origins == {"manifest"}
                    and count == len(trials) == expected
                )
            rates.append(
                fmean(
                    row.get("status", "ok") == "ok" and bool(row.get("success"))
                    for row in trials
                )
            )
        represented = {task.split("/")[-1] for task in tasks} & catalog
        available = verified == len(tasks) == len(represented) == 50
        if tasks and len(represented) != 50:
            warnings.append(f"Partial {config} coverage: {len(represented)}/50 tasks")
        if tasks and complete != 50:
            warnings.append(
                f"{config}: {complete}/50 tasks have {expected} distinct completed scenes"
            )
        if tasks and sources != {"manifest"}:
            warnings.append(f"{config}: raw or unknown seeds are diagnostic only")
        if manifests:
            warnings.append(
                f"{config}: {verified}/50 complete manifests verified against episodes; "
                "compare digests with expert-screened plans"
            )
        result[config] = {
            "difficulty": "Easy" if config == "demo_clean" else "Hard",
            "scene_sources": sorted(sources),
            "scene_manifests": manifests,
            "official_score_available": available,
            "tasks": len(tasks),
            "success_rate": fmean(rates) if rates else None,
        }
    available = any(group["official_score_available"] for group in result.values())
    return {
        "official_score_available": available,
        "status": "ok" if available else "diagnostic_only",
        "by_config": result,
        "warnings": sorted(warnings),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", type=Path, required=True)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    with args.i.open() as stream:
        result = score(json.loads(line) for line in stream if line.strip())
    args.o.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
