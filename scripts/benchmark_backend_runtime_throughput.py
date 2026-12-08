#!/usr/bin/env python3
"""Benchmark steady-state EdgeTPU or Hailo inference on one fixed state panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_pass_times(seconds: np.ndarray, state_count: int) -> dict[str, float | int]:
    values = np.asarray(seconds, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any(values <= 0.0):
        raise ValueError("pass times must be a non-empty positive vector")
    if state_count <= 0:
        raise ValueError("state_count must be positive")
    median = float(np.median(values))
    return {
        "repeat_count": int(values.size),
        "pass_seconds_mean": float(np.mean(values)),
        "pass_seconds_median": median,
        "pass_seconds_p10": float(np.quantile(values, 0.10)),
        "pass_seconds_p90": float(np.quantile(values, 0.90)),
        "milliseconds_per_state_median": median * 1000.0 / state_count,
        "states_per_second_median": state_count / median,
    }


def normalize_action_batch(values: np.ndarray, expected_rows: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if expected_rows <= 0:
        raise ValueError("expected_rows must be positive")
    if array.ndim == 1 and expected_rows == 1:
        return array.reshape(1, -1)
    if array.ndim >= 2 and array.shape[0] == expected_rows:
        return array.reshape(expected_rows, -1)
    if array.size % expected_rows == 0:
        return array.reshape(expected_rows, -1)
    raise ValueError(f"cannot normalize action batch {array.shape} to {expected_rows} rows")


def _select_tensor(details: list[dict[str, Any]], name: str | None, label: str) -> dict[str, Any]:
    if name is None:
        if len(details) != 1:
            raise ValueError(f"multiple {label} tensors are present")
        return details[0]
    for item in details:
        if item.get("name") == name:
            return item
    raise ValueError(f"unknown {label} tensor {name!r}")


def _quantize(values: np.ndarray, detail: dict[str, Any]) -> np.ndarray:
    dtype = np.dtype(detail["dtype"])
    if not np.issubdtype(dtype, np.integer):
        return np.asarray(values, dtype=dtype)
    scale, zero_point = detail.get("quantization", (0.0, 0.0))
    if not scale:
        raise ValueError("integer input tensor has zero quantization scale")
    quantized = np.rint(np.asarray(values, dtype=np.float32) / scale + zero_point)
    info = np.iinfo(dtype)
    return np.clip(quantized, info.min, info.max).astype(dtype)


def _dequantize(values: np.ndarray, detail: dict[str, Any]) -> np.ndarray:
    array = np.asarray(values)
    dtype = np.dtype(detail["dtype"])
    if not np.issubdtype(dtype, np.integer):
        return array.astype(np.float32)
    scale, zero_point = detail.get("quantization", (0.0, 0.0))
    if not scale:
        return array.astype(np.float32)
    return (array.astype(np.float32) - float(zero_point)) * float(scale)


def _edgetpu_context(
    model_path: Path,
    *,
    delegate_library: str,
    delegate_device: str,
    input_name: str | None,
    output_name: str | None,
) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
    try:
        from tflite_runtime.interpreter import Interpreter, load_delegate
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter, load_delegate

    setup_start = time.perf_counter()
    delegate = load_delegate(delegate_library, {"device": delegate_device})
    interpreter = Interpreter(model_path=str(model_path), experimental_delegates=[delegate])
    interpreter.allocate_tensors()
    input_detail = _select_tensor(interpreter.get_input_details(), input_name, "input")
    output_detail = _select_tensor(interpreter.get_output_details(), output_name, "output")
    setup_seconds = time.perf_counter() - setup_start

    def run_once(observations: np.ndarray) -> np.ndarray:
        actions = []
        for observation in observations:
            interpreter.set_tensor(
                input_detail["index"],
                _quantize(observation.reshape(1, -1), input_detail),
            )
            interpreter.invoke()
            actions.append(_dequantize(interpreter.get_tensor(output_detail["index"]), output_detail)[0])
        return np.asarray(actions, dtype=np.float32)

    metadata = {
        "setup_seconds": setup_seconds,
        "effective_batch_size": 1,
        "input_name": input_detail.get("name"),
        "output_name": output_detail.get("name"),
        "input_dtype": str(input_detail.get("dtype")),
        "output_dtype": str(output_detail.get("dtype")),
        "delegate_library": delegate_library,
        "delegate_device": delegate_device,
    }
    return run_once, metadata


def _resolve_hailo_interface(hailo_platform: Any, interface: str) -> Any:
    enum = hailo_platform.HailoStreamInterface
    for candidate in (interface, interface.upper(), interface.lower(), "PCIe"):
        if hasattr(enum, candidate):
            return getattr(enum, candidate)
    raise ValueError(f"unknown Hailo interface {interface!r}")


def _hailo_benchmark(
    observations: np.ndarray,
    model_path: Path,
    *,
    batch_size: int,
    interface: str,
    input_name: str | None,
    output_name: str | None,
    warmup_repeats: int,
    measure_repeats: int,
) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
    import hailo_platform

    setup_start = time.perf_counter()
    hef = hailo_platform.HEF(str(model_path))
    resolved_interface = _resolve_hailo_interface(hailo_platform, interface)
    configure_params = hailo_platform.ConfigureParams.create_from_hef(
        hef,
        interface=resolved_interface,
    )
    with ExitStack() as stack:
        target = stack.enter_context(hailo_platform.VDevice())
        groups = target.configure(hef, configure_params)
        if len(groups) != 1:
            raise ValueError(f"expected one Hailo network group, got {len(groups)}")
        group = groups[0]
        input_params = hailo_platform.InputVStreamParams.make(
            group,
            format_type=hailo_platform.FormatType.FLOAT32,
        )
        output_params = hailo_platform.OutputVStreamParams.make(
            group,
            format_type=hailo_platform.FormatType.FLOAT32,
        )
        input_infos = hef.get_input_vstream_infos()
        output_infos = hef.get_output_vstream_infos()
        selected_input = input_name or input_infos[0].name
        selected_output = output_name or output_infos[0].name
        stack.enter_context(group.activate(group.create_params()))
        pipeline = stack.enter_context(
            hailo_platform.InferVStreams(group, input_params, output_params)
        )
        setup_seconds = time.perf_counter() - setup_start

        def run_once() -> np.ndarray:
            action_batches = []
            for start in range(0, observations.shape[0], batch_size):
                batch = observations[start : start + batch_size]
                result = pipeline.infer({selected_input: batch})
                if selected_output not in result:
                    raise ValueError(f"Hailo output {selected_output!r} is absent")
                action_batches.append(
                    normalize_action_batch(result[selected_output], batch.shape[0])
                )
            return np.concatenate(action_batches, axis=0)

        for _ in range(warmup_repeats):
            run_once()
        outputs: list[np.ndarray] = []
        timings: list[float] = []
        for _ in range(measure_repeats):
            start = time.perf_counter()
            outputs.append(run_once())
            timings.append(time.perf_counter() - start)

    metadata = {
        "setup_seconds": setup_seconds,
        "effective_batch_size": batch_size,
        "input_name": selected_input,
        "output_name": selected_output,
        "input_dtype": "float32",
        "output_dtype": "float32",
        "interface": interface,
    }
    return outputs, timings, metadata


def _timed_repeats(
    run_once: Callable[[np.ndarray], np.ndarray],
    observations: np.ndarray,
    *,
    warmup_repeats: int,
    measure_repeats: int,
) -> tuple[list[np.ndarray], list[float]]:
    for _ in range(warmup_repeats):
        run_once(observations)
    outputs: list[np.ndarray] = []
    timings: list[float] = []
    for _ in range(measure_repeats):
        start = time.perf_counter()
        outputs.append(run_once(observations))
        timings.append(time.perf_counter() - start)
    return outputs, timings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("edgetpu", "hailo"), required=True)
    parser.add_argument("--states-path", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--input-key", default="observation")
    parser.add_argument("--input-name")
    parser.add_argument("--output-name")
    parser.add_argument("--warmup-repeats", type=int, default=2)
    parser.add_argument("--measure-repeats", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--delegate-library", default="libedgetpu.so.1")
    parser.add_argument("--delegate-device", default="usb")
    parser.add_argument("--interface", default="pcie")
    args = parser.parse_args()
    if args.warmup_repeats < 1 or args.measure_repeats < 2:
        raise ValueError("use at least one warmup and two measured repeats")
    with np.load(args.states_path, allow_pickle=False) as loaded:
        observations = np.asarray(loaded[args.input_key], dtype=np.float32)
    if observations.ndim != 2 or observations.shape[0] == 0:
        raise ValueError("state panel must be a non-empty matrix")

    if args.backend == "edgetpu":
        run_once, metadata = _edgetpu_context(
            args.model_path,
            delegate_library=args.delegate_library,
            delegate_device=args.delegate_device,
            input_name=args.input_name,
            output_name=args.output_name,
        )
        outputs, timings = _timed_repeats(
            run_once,
            observations,
            warmup_repeats=args.warmup_repeats,
            measure_repeats=args.measure_repeats,
        )
    else:
        outputs, timings, metadata = _hailo_benchmark(
            observations,
            args.model_path,
            batch_size=args.batch_size,
            interface=args.interface,
            input_name=args.input_name,
            output_name=args.output_name,
            warmup_repeats=args.warmup_repeats,
            measure_repeats=args.measure_repeats,
        )
    reference = outputs[0]
    maximum_repeat_difference = max(
        float(np.max(np.abs(output - reference))) for output in outputs[1:]
    )
    payload = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "backend": args.backend,
        "host": platform.node(),
        "platform": platform.platform(),
        "states_path": str(args.states_path),
        "states_sha256": _sha256(args.states_path),
        "model_path": str(args.model_path),
        "model_sha256": _sha256(args.model_path),
        "state_count": int(observations.shape[0]),
        "input_dimension": int(observations.shape[1]),
        "action_dimension": int(reference.shape[1]),
        "warmup_repeats": args.warmup_repeats,
        "measure_repeats": args.measure_repeats,
        "maximum_repeat_action_difference": maximum_repeat_difference,
        "output_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
        "pass_seconds": timings,
        "summary": summarize_pass_times(np.asarray(timings), observations.shape[0]),
        "runtime": metadata,
        "scope": "steady-state device-host throughput excluding SSH transfer and JSON writing",
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
