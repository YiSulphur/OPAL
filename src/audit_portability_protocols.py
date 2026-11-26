from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.run_opal_backbone_portability import DATASETS


def _load(protocol: Path, name: str) -> np.ndarray:
    return np.asarray(
        np.load(protocol / f"{name}.npy", mmap_mode="r"),
        dtype=np.int64,
    )


def _background(protocol: Path) -> np.ndarray:
    target = _load(protocol, "train_target")
    support = _load(protocol, "support_target")
    if not len(support):
        return target
    support_set = set(int(value) for value in support)
    return np.asarray(
        [value for value in target if int(value) not in support_set],
        dtype=np.int64,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows: list[dict[str, object]] = []
    for dataset_name, spec in DATASETS.items():
        for phase, paths in (
            ("development", spec.development_protocols),
            ("formal", spec.formal_protocols),
        ):
            k0, k5 = (Path(path) for path in paths)
            background_equal = np.array_equal(
                _background(k0), _background(k5)
            )
            fields = {}
            for name in (
                "train_source", "val_source", "val_target",
                "test_source", "test_target",
            ):
                fields[name] = bool(np.array_equal(
                    _load(k0, name), _load(k5, name)
                ))
            support0 = _load(k0, "support_target")
            support5 = _load(k5, "support_target")
            row = {
                "dataset": dataset_name,
                "phase": phase,
                "target_background_equal": bool(background_equal),
                "paired_arrays_equal": fields,
                "k0_support_rows": int(len(support0)),
                "k5_support_rows": int(len(support5)),
                "passes": bool(
                    background_equal
                    and all(fields.values())
                    and len(support0) == 0
                ),
            }
            rows.append(row)
    payload = {
        "audit": "paired protocol array equality without content hashes",
        "rows": rows,
        "passes": all(bool(row["passes"]) for row in rows),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
