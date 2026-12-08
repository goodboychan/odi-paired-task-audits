#!/usr/bin/env python3
"""Run a Hailo HEF and write a raw backend action dump."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from aep.gate0.runners import write_hailo_backend_action_dump  # type: ignore[attr-defined] # noqa: E402
except ModuleNotFoundError as exc:
    if exc.name != "pandas":
        raise
    spec = importlib.util.spec_from_file_location(
        "aep_gate0_runners_light",
        SRC_ROOT / "aep" / "gate0" / "runners.py",
    )
    if spec is None or spec.loader is None:
        raise
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    write_hailo_backend_action_dump = module.write_hailo_backend_action_dump


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states-path", type=Path, required=True, help="Path to states.npz.")
    parser.add_argument("--hef-path", type=Path, required=True, help="Compiled Hailo HEF path.")
    parser.add_argument("--output-path", type=Path, required=True, help="Raw action dump output path.")
    parser.add_argument("--input-key", default="observation", help="states.npz array used as HEF input.")
    parser.add_argument("--input-name", default=None, help="Optional Hailo input vstream name.")
    parser.add_argument("--output-name", default=None, help="Optional Hailo output vstream name.")
    parser.add_argument("--input-dtype", default="float32", help="NumPy dtype used for HEF inputs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional inference chunk size.")
    parser.add_argument(
        "--interface",
        default=None,
        help="Optional Hailo stream interface such as pcie.",
    )
    parser.add_argument("--format", choices=["jsonl", "csv", "npz"], default=None, help="Output format.")
    parser.add_argument("--repeat-id", type=int, default=0, help="Repeat id to write into the dump.")
    args = parser.parse_args()

    result = write_hailo_backend_action_dump(
        args.states_path,
        args.hef_path,
        args.output_path,
        input_key=args.input_key,
        input_name=args.input_name,
        output_name=args.output_name,
        input_dtype=args.input_dtype,
        batch_size=args.batch_size,
        interface=args.interface,
        repeat_id=args.repeat_id,
        output_format=args.format,
    )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
