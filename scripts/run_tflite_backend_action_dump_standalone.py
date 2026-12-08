#!/usr/bin/env python3
"""Run a TFLite/EdgeTPU model without importing the AEP package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_interpreter(model_path, use_edgetpu, delegate_library, delegate_device, num_threads):
    try:
        from tflite_runtime.interpreter import Interpreter, load_delegate
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter, load_delegate

    delegates = []
    if use_edgetpu:
        options = {}
        if delegate_device:
            options["device"] = delegate_device
        delegates.append(load_delegate(delegate_library, options or None))
    kwargs = {"model_path": str(model_path), "experimental_delegates": delegates}
    if num_threads is not None:
        kwargs["num_threads"] = num_threads
    interpreter = Interpreter(**kwargs)
    interpreter.allocate_tensors()
    return interpreter


def _select_tensor(details, name, label):
    if name is None:
        if len(details) != 1:
            raise ValueError("Multiple {} tensors are present; pass --{}-name".format(label, label))
        return details[0]
    for item in details:
        if item.get("name") == name:
            return item
    available = [item.get("name") for item in details]
    raise ValueError("Unknown {} tensor {!r}; available={}".format(label, name, available))


def _quantize_input(values, tensor_detail, mode):
    arr = np.asarray(values, dtype=np.float32)
    dtype = np.dtype(tensor_detail["dtype"])
    if mode == "none" or not np.issubdtype(dtype, np.integer):
        return arr.astype(dtype)
    scale, zero_point = tensor_detail.get("quantization", (0.0, 0.0))
    if scale == 0:
        raise ValueError("Integer input tensor has zero quantization scale")
    quantized = np.rint(arr / float(scale) + float(zero_point))
    info = np.iinfo(dtype)
    return np.clip(quantized, info.min, info.max).astype(dtype)


def _dequantize_output(values, tensor_detail, enabled):
    arr = np.asarray(values)
    dtype = np.dtype(tensor_detail["dtype"])
    if not enabled or not np.issubdtype(dtype, np.integer):
        return arr.astype(float)
    scale, zero_point = tensor_detail.get("quantization", (0.0, 0.0))
    if scale == 0:
        return arr.astype(float)
    return (arr.astype(float) - float(zero_point)) * float(scale)


def _write_jsonl(path, state_ids, actions, repeat_id):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for idx, state_id in enumerate(state_ids):
            handle.write(
                json.dumps(
                    {
                        "state_id": int(state_id),
                        "pi_backend": np.asarray(actions[idx], dtype=float).tolist(),
                        "valid": True,
                        "repeat_id": int(repeat_id),
                    },
                    sort_keys=True,
                )
                + "\n"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states-path", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--input-key", default="observation")
    parser.add_argument("--input-name", default=None)
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--input-quantization", choices=["auto", "none"], default="auto")
    parser.add_argument("--no-output-dequantize", action="store_true")
    parser.add_argument("--use-edgetpu", action="store_true")
    parser.add_argument("--delegate-library", default="libedgetpu.so.1")
    parser.add_argument("--delegate-device", default=None)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--repeat-id", type=int, default=0)
    args = parser.parse_args()

    with np.load(args.states_path, allow_pickle=False) as loaded:
        state_ids = np.asarray(loaded["state_id"])
        observations = np.asarray(loaded[args.input_key], dtype=np.float32)
    interpreter = _load_interpreter(
        args.model_path,
        args.use_edgetpu,
        args.delegate_library,
        args.delegate_device,
        args.num_threads,
    )
    input_detail = _select_tensor(interpreter.get_input_details(), args.input_name, "input")
    output_detail = _select_tensor(interpreter.get_output_details(), args.output_name, "output")
    actions = []
    for idx in range(len(state_ids)):
        sample = observations[idx : idx + 1]
        interpreter.set_tensor(
            input_detail["index"],
            _quantize_input(sample, input_detail, args.input_quantization),
        )
        interpreter.invoke()
        raw_output = interpreter.get_tensor(output_detail["index"])
        actions.append(
            _dequantize_output(
                raw_output,
                output_detail,
                not args.no_output_dequantize,
            )[0]
        )
    action_arr = np.asarray(actions, dtype=float)
    _write_jsonl(args.output_path, state_ids, action_arr, args.repeat_id)
    print(
        json.dumps(
            {
                "output_path": str(args.output_path),
                "state_count": int(len(state_ids)),
                "action_dim": int(action_arr.shape[1]),
                "format": "jsonl",
                "runner": "tflite_standalone_edgetpu" if args.use_edgetpu else "tflite_standalone",
                "model_path": str(args.model_path),
                "delegate_device": args.delegate_device,
                "input_name": input_detail.get("name"),
                "output_name": output_detail.get("name"),
                "input_dtype": str(input_detail.get("dtype")),
                "output_dtype": str(output_detail.get("dtype")),
                "repeat_id": int(args.repeat_id),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
