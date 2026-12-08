"""Portable backend action-dump runners for Gate 0."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

TensorRTInferFn = Callable[
    [np.ndarray, Path, str | None, str | None, int | None],
    np.ndarray,
]
TFLiteInterpreterFactory = Callable[[Path, bool, str | None, int | None], Any]
HailoInferFn = Callable[
    [np.ndarray, Path, str | None, str | None, int | None, str | None],
    np.ndarray,
]


@dataclass(frozen=True)
class NumpyLinearPolicy:
    """Small JSON-serializable linear policy used for runner smoke tests."""

    policy_id: str
    weight: np.ndarray
    bias: np.ndarray
    input_key: str = "observation"
    activation: str = "linear"

    def __post_init__(self) -> None:
        object.__setattr__(self, "weight", np.asarray(self.weight, dtype=float))
        object.__setattr__(self, "bias", np.asarray(self.bias, dtype=float))
        if self.weight.ndim != 2:
            raise ValueError("weight must have shape (action_dim, input_dim)")
        if self.bias.shape != (self.weight.shape[0],):
            raise ValueError("bias must have shape (action_dim,)")
        if self.activation not in {"linear", "tanh"}:
            raise ValueError("activation must be 'linear' or 'tanh'")

    @property
    def action_dim(self) -> int:
        return int(self.weight.shape[0])

    @property
    def input_dim(self) -> int:
        return int(self.weight.shape[1])

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        input_arr = np.asarray(inputs, dtype=float)
        if input_arr.ndim != 2 or input_arr.shape[1] != self.input_dim:
            raise ValueError(
                f"inputs must have shape (batch, {self.input_dim}); got {input_arr.shape}"
            )
        outputs = input_arr @ self.weight.T + self.bias
        if self.activation == "tanh":
            outputs = np.tanh(outputs)
        return outputs

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "weight": self.weight.tolist(),
            "bias": self.bias.tolist(),
            "input_key": self.input_key,
            "activation": self.activation,
        }


def save_numpy_linear_policy(policy: NumpyLinearPolicy, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(policy.to_json_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_numpy_linear_policy(path: str | Path) -> NumpyLinearPolicy:
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    return NumpyLinearPolicy(
        policy_id=str(loaded["policy_id"]),
        weight=np.asarray(loaded["weight"], dtype=float),
        bias=np.asarray(loaded["bias"], dtype=float),
        input_key=str(loaded.get("input_key", "observation")),
        activation=str(loaded.get("activation", "linear")),
    )


def _load_runner_states(states_path: str | Path, input_key: str) -> dict[str, np.ndarray]:
    path = Path(states_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing states file: {path}")
    with np.load(path, allow_pickle=False) as loaded:
        states = {key: loaded[key] for key in loaded.files}
    if "state_id" not in states:
        raise ValueError("states.npz missing state_id")
    if input_key not in states:
        raise ValueError(f"states.npz missing input key {input_key!r}")
    if len(states["state_id"]) != len(states[input_key]):
        raise ValueError("state_id and input array lengths differ")
    return states


def _format_from_path(path: Path, output_format: str | None) -> str:
    if output_format:
        return output_format
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".csv":
        return "csv"
    if suffix == ".npz":
        return "npz"
    raise ValueError(f"Cannot infer output format from {path}; use --format")


def _write_action_dump(
    state_ids: np.ndarray,
    actions: np.ndarray,
    output_path: str | Path,
    *,
    repeat_id: int,
    valid: bool,
    output_format: str | None,
) -> dict[str, Any]:
    action_arr = np.asarray(actions, dtype=float)
    if action_arr.ndim != 2:
        raise ValueError("actions must have shape (state_count, action_dim)")
    if len(state_ids) != action_arr.shape[0]:
        raise ValueError("state_ids and actions length differ")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fmt = _format_from_path(output, output_format)
    if fmt == "jsonl":
        with output.open("w", encoding="utf-8") as handle:
            for idx, state_id in enumerate(state_ids):
                record = {
                    "state_id": int(state_id),
                    "pi_backend": action_arr[idx].tolist(),
                    "valid": bool(valid),
                    "repeat_id": int(repeat_id),
                }
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    elif fmt == "csv":
        import pandas as pd

        rows = []
        for idx, state_id in enumerate(state_ids):
            row: dict[str, Any] = {
                "state_id": int(state_id),
                "valid": bool(valid),
                "repeat_id": int(repeat_id),
            }
            for action_idx, value in enumerate(action_arr[idx]):
                row[f"action_{action_idx}"] = float(value)
            rows.append(row)
        pd.DataFrame(rows).to_csv(output, index=False)
    elif fmt == "npz":
        np.savez(
            output,
            state_id=state_ids,
            pi_backend=action_arr,
            valid=np.full(len(state_ids), bool(valid), dtype=bool),
            repeat_id=np.full(len(state_ids), int(repeat_id), dtype=np.int64),
        )
    else:
        raise ValueError(f"Unsupported output format: {fmt}")

    return {
        "output_path": str(output),
        "state_count": int(len(state_ids)),
        "action_dim": int(action_arr.shape[1]),
        "repeat_id": int(repeat_id),
        "valid": bool(valid),
        "format": fmt,
    }


def _normalize_runner_actions(actions: np.ndarray, state_count: int, runner: str) -> np.ndarray:
    action_arr = np.asarray(actions, dtype=float)
    if action_arr.ndim == 1:
        if state_count == 1:
            action_arr = action_arr.reshape(1, -1)
        else:
            action_arr = action_arr[:, None]
    if action_arr.ndim != 2:
        raise ValueError(f"{runner} actions must have shape (state_count, action_dim)")
    if action_arr.shape[0] != state_count:
        raise ValueError(
            f"{runner} returned {action_arr.shape[0]} actions for {state_count} states"
        )
    return action_arr


def _normalize_batch_actions(actions: np.ndarray, batch_count: int, runner: str) -> np.ndarray:
    action_arr = np.asarray(actions, dtype=float)
    if action_arr.ndim == 0:
        action_arr = action_arr.reshape(1, 1)
    elif action_arr.ndim == 1:
        if batch_count == 1:
            action_arr = action_arr.reshape(1, -1)
        else:
            action_arr = action_arr[:, None]
    else:
        action_arr = action_arr.reshape(batch_count, -1)
    if action_arr.shape[0] != batch_count:
        raise ValueError(
            f"{runner} returned {action_arr.shape[0]} actions for batch size {batch_count}"
        )
    return action_arr


def write_numpy_backend_action_dump(
    states_path: str | Path,
    policy_path: str | Path,
    output_path: str | Path,
    *,
    repeat_id: int = 0,
    valid: bool = True,
    output_format: str | None = None,
) -> dict[str, Any]:
    """Run a NumPy policy over fixed states and write a raw backend action dump."""

    policy = load_numpy_linear_policy(policy_path)
    states = _load_runner_states(states_path, policy.input_key)
    actions = _normalize_runner_actions(
        policy.predict(states[policy.input_key]),
        len(states["state_id"]),
        "NumPy",
    )
    state_ids = np.asarray(states["state_id"])
    info = _write_action_dump(
        state_ids,
        actions,
        output_path,
        repeat_id=repeat_id,
        valid=valid,
        output_format=output_format,
    )
    info.update(
        {
            "policy_id": policy.policy_id,
            "input_key": policy.input_key,
            "runner": "numpy_linear",
        }
    )
    return info


def _scalar_quantization(detail: dict[str, Any]) -> tuple[float, int]:
    quantization = detail.get("quantization")
    if quantization is not None and len(quantization) == 2:
        scale, zero_point = quantization
        if float(scale) != 0.0:
            return float(scale), int(zero_point)
    params = detail.get("quantization_parameters") or {}
    scales = np.asarray(params.get("scales", []), dtype=float)
    zero_points = np.asarray(params.get("zero_points", []), dtype=int)
    if scales.size == 1 and float(scales[0]) != 0.0:
        zero_point = int(zero_points[0]) if zero_points.size else 0
        return float(scales[0]), zero_point
    return 0.0, 0


def _quantize_tflite_input(
    inputs: np.ndarray,
    input_detail: dict[str, Any],
    input_quantization: str,
) -> np.ndarray:
    dtype = np.dtype(input_detail["dtype"])
    if input_quantization not in {"auto", "none"}:
        raise ValueError("input_quantization must be 'auto' or 'none'")
    if np.issubdtype(dtype, np.floating) or input_quantization == "none":
        return np.asarray(inputs, dtype=dtype)
    scale, zero_point = _scalar_quantization(input_detail)
    if scale == 0.0:
        raise ValueError("Integer TFLite input is missing scalar quantization metadata")
    quantized = np.rint(np.asarray(inputs, dtype=float) / scale + zero_point)
    if np.issubdtype(dtype, np.integer):
        limits = np.iinfo(dtype)
        quantized = np.clip(quantized, limits.min, limits.max)
    return quantized.astype(dtype)


def _dequantize_tflite_output(
    outputs: np.ndarray,
    output_detail: dict[str, Any],
    output_dequantize: bool,
) -> np.ndarray:
    output_arr = np.asarray(outputs)
    dtype = np.dtype(output_detail["dtype"])
    if not output_dequantize or np.issubdtype(dtype, np.floating):
        return output_arr.astype(float)
    scale, zero_point = _scalar_quantization(output_detail)
    if scale == 0.0:
        return output_arr.astype(float)
    return (output_arr.astype(float) - zero_point) * scale


def _select_tflite_tensor(
    tensor_details: list[dict[str, Any]],
    tensor_name: str | None,
    kind: str,
) -> dict[str, Any]:
    if tensor_name is None:
        if len(tensor_details) != 1:
            raise ValueError(f"TFLite model has multiple {kind}s; pass --{kind}-name")
        return tensor_details[0]
    for detail in tensor_details:
        if str(detail.get("name")) == tensor_name:
            return detail
    raise ValueError(f"TFLite model did not contain {kind} {tensor_name!r}")


def _create_tflite_interpreter(
    model_path: Path,
    use_edgetpu: bool,
    delegate_library: str | None,
    num_threads: int | None,
) -> Any:
    try:
        from tflite_runtime.interpreter import Interpreter, load_delegate  # type: ignore[import-not-found]
    except ImportError:
        try:
            import tensorflow as tf  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "TFLite runtime is not installed. Install tflite_runtime or "
                "TensorFlow in the backend environment before using this runner."
            ) from exc
        Interpreter = tf.lite.Interpreter
        load_delegate = tf.lite.experimental.load_delegate

    kwargs: dict[str, Any] = {"model_path": str(model_path)}
    if num_threads is not None:
        kwargs["num_threads"] = int(num_threads)
    if use_edgetpu:
        delegate_path = delegate_library or "libedgetpu.so.1"
        kwargs["experimental_delegates"] = [load_delegate(delegate_path)]
    return Interpreter(**kwargs)


def _run_tflite_interpreter(
    inputs: np.ndarray,
    model_path: Path,
    *,
    use_edgetpu: bool,
    delegate_library: str | None,
    input_name: str | None,
    output_name: str | None,
    input_quantization: str,
    output_dequantize: bool,
    batch_size: int,
    num_threads: int | None,
    interpreter_factory: TFLiteInterpreterFactory | None,
) -> np.ndarray:
    factory = interpreter_factory or _create_tflite_interpreter
    interpreter = factory(model_path, use_edgetpu, delegate_library, num_threads)
    interpreter.allocate_tensors()
    action_batches: list[np.ndarray] = []

    for start in range(0, len(inputs), batch_size):
        batch = np.asarray(inputs[start : start + batch_size])
        input_detail = _select_tflite_tensor(
            interpreter.get_input_details(),
            input_name,
            "input",
        )
        current_shape = tuple(np.asarray(input_detail["shape"], dtype=int).tolist())
        if current_shape != tuple(batch.shape):
            if not hasattr(interpreter, "resize_tensor_input"):
                raise ValueError(
                    "TFLite input shape does not match batch and interpreter cannot resize"
                )
            interpreter.resize_tensor_input(input_detail["index"], batch.shape, strict=False)
            interpreter.allocate_tensors()
            input_detail = _select_tflite_tensor(
                interpreter.get_input_details(),
                input_name,
                "input",
            )

        interpreter.set_tensor(
            input_detail["index"],
            _quantize_tflite_input(batch, input_detail, input_quantization),
        )
        interpreter.invoke()
        output_detail = _select_tflite_tensor(
            interpreter.get_output_details(),
            output_name,
            "output",
        )
        raw_output = interpreter.get_tensor(output_detail["index"])
        dequantized = _dequantize_tflite_output(
            raw_output,
            output_detail,
            output_dequantize,
        )
        action_batches.append(
            _normalize_batch_actions(dequantized, len(batch), "TFLite")
        )

    return np.concatenate(action_batches, axis=0)


def write_tflite_backend_action_dump(
    states_path: str | Path,
    model_path: str | Path,
    output_path: str | Path,
    *,
    input_key: str = "observation",
    input_name: str | None = None,
    output_name: str | None = None,
    input_dtype: str = "float32",
    input_quantization: str = "auto",
    output_dequantize: bool = True,
    use_edgetpu: bool = False,
    delegate_library: str | None = None,
    batch_size: int = 1,
    num_threads: int | None = None,
    repeat_id: int = 0,
    valid: bool = True,
    output_format: str | None = None,
    interpreter_factory: TFLiteInterpreterFactory | None = None,
) -> dict[str, Any]:
    """Run a TFLite or EdgeTPU model over fixed states and write a raw action dump."""

    model = Path(model_path)
    if not model.exists():
        raise FileNotFoundError(f"Missing TFLite model file: {model}")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_threads is not None and num_threads <= 0:
        raise ValueError("num_threads must be positive")

    states = _load_runner_states(states_path, input_key)
    dtype = np.dtype(input_dtype)
    inputs = np.asarray(states[input_key], dtype=dtype)
    state_ids = np.asarray(states["state_id"])
    actions = _normalize_runner_actions(
        _run_tflite_interpreter(
            inputs,
            model,
            use_edgetpu=use_edgetpu,
            delegate_library=delegate_library,
            input_name=input_name,
            output_name=output_name,
            input_quantization=input_quantization,
            output_dequantize=output_dequantize,
            batch_size=batch_size,
            num_threads=num_threads,
            interpreter_factory=interpreter_factory,
        ),
        len(state_ids),
        "TFLite",
    )
    info = _write_action_dump(
        state_ids,
        actions,
        output_path,
        repeat_id=repeat_id,
        valid=valid,
        output_format=output_format,
    )
    info.update(
        {
            "model_path": str(model),
            "input_key": input_key,
            "input_name": input_name,
            "output_name": output_name,
            "input_dtype": str(dtype),
            "input_quantization": input_quantization,
            "output_dequantize": output_dequantize,
            "use_edgetpu": use_edgetpu,
            "delegate_library": delegate_library,
            "batch_size": batch_size,
            "num_threads": num_threads,
            "runner": "tflite_edgetpu" if use_edgetpu else "tflite",
        }
    )
    return info


def _first_output_from_backend_result(
    result: Any,
    output_name: str | None,
    backend_name: str,
) -> np.ndarray:
    if isinstance(result, dict):
        if not result:
            raise ValueError(f"{backend_name} result did not contain any outputs")
        if output_name is not None:
            for key, value in result.items():
                key_name = key if isinstance(key, str) else getattr(key, "get_any_name", lambda: str(key))()
                if key_name == output_name:
                    return np.asarray(value, dtype=float)
            raise ValueError(f"{backend_name} result did not contain output {output_name!r}")
        return np.asarray(next(iter(result.values())), dtype=float)
    return np.asarray(result, dtype=float)


def _first_output_from_openvino_result(result: Any, output_name: str | None) -> np.ndarray:
    return _first_output_from_backend_result(result, output_name, "OpenVINO")


def write_openvino_backend_action_dump(
    states_path: str | Path,
    model_path: str | Path,
    output_path: str | Path,
    *,
    input_key: str = "observation",
    device: str = "CPU",
    output_name: str | None = None,
    repeat_id: int = 0,
    valid: bool = True,
    output_format: str | None = None,
) -> dict[str, Any]:
    """Run an OpenVINO model over fixed states and write a raw action dump."""

    try:
        import openvino as ov  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "OpenVINO is not installed. Install the OpenVINO runtime in the backend "
            "environment before using this runner."
        ) from exc

    states = _load_runner_states(states_path, input_key)
    inputs = np.asarray(states[input_key], dtype=float)
    state_ids = np.asarray(states["state_id"])
    core = ov.Core()
    model = core.read_model(str(model_path))
    compiled = core.compile_model(model, device)
    input_port = compiled.input(0)
    result = compiled({input_port: inputs})
    actions = _normalize_runner_actions(
        _first_output_from_openvino_result(result, output_name),
        len(state_ids),
        "OpenVINO",
    )
    info = _write_action_dump(
        state_ids,
        actions,
        output_path,
        repeat_id=repeat_id,
        valid=valid,
        output_format=output_format,
    )
    info.update(
        {
            "model_path": str(model_path),
            "input_key": input_key,
            "device": device,
            "output_name": output_name,
            "runner": "openvino",
        }
    )
    return info


def _first_output_from_onnxruntime_result(
    result: list[np.ndarray],
    output_names: list[str],
    output_name: str | None,
) -> np.ndarray:
    if output_name is None:
        if not result:
            raise ValueError("ONNX Runtime returned no outputs")
        return np.asarray(result[0], dtype=float)
    for idx, name in enumerate(output_names):
        if name == output_name:
            return np.asarray(result[idx], dtype=float)
    raise ValueError(f"ONNX Runtime result did not contain output {output_name!r}")


def write_onnxruntime_backend_action_dump(
    states_path: str | Path,
    model_path: str | Path,
    output_path: str | Path,
    *,
    input_key: str = "observation",
    input_name: str | None = None,
    output_name: str | None = None,
    providers: list[str] | None = None,
    batch_size: int | None = None,
    input_dtype: str = "float32",
    repeat_id: int = 0,
    valid: bool = True,
    output_format: str | None = None,
) -> dict[str, Any]:
    """Run an ONNX Runtime model over fixed states and write a raw action dump."""

    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ONNX Runtime is not installed. Install onnxruntime in the backend "
            "environment before using this runner."
        ) from exc

    states = _load_runner_states(states_path, input_key)
    inputs = np.asarray(states[input_key], dtype=np.dtype(input_dtype))
    state_ids = np.asarray(states["state_id"])

    session_kwargs: dict[str, Any] = {}
    if providers is not None:
        session_kwargs["providers"] = providers
    session = ort.InferenceSession(str(model_path), **session_kwargs)

    inferred_input_name = input_name
    if inferred_input_name is None:
        session_inputs = session.get_inputs()
        if len(session_inputs) != 1:
            raise ValueError("ONNX model has multiple inputs; pass --input-name explicitly")
        inferred_input_name = session_inputs[0].name

    output_names = [output.name for output in session.get_outputs()]
    requested_outputs = [output_name] if output_name is not None else None
    step = batch_size or len(inputs)
    if step <= 0:
        raise ValueError("batch_size must be positive")

    action_batches: list[np.ndarray] = []
    for start in range(0, len(inputs), step):
        batch = inputs[start : start + step]
        result = session.run(requested_outputs, {inferred_input_name: batch})
        result_output_names = [output_name] if output_name is not None else output_names
        action_batches.append(
            _first_output_from_onnxruntime_result(result, result_output_names, output_name)
        )
    actions = _normalize_runner_actions(
        np.concatenate(action_batches, axis=0),
        len(state_ids),
        "ONNX Runtime",
    )

    info = _write_action_dump(
        state_ids,
        actions,
        output_path,
        repeat_id=repeat_id,
        valid=valid,
        output_format=output_format,
    )
    info.update(
        {
            "model_path": str(model_path),
            "input_key": input_key,
            "input_name": inferred_input_name,
            "output_name": output_name,
            "providers_requested": providers,
            "providers_active": session.get_providers(),
            "input_dtype": input_dtype,
            "batch_size": int(step),
            "runner": "onnxruntime",
        }
    )
    return info


def _run_tensorrt_engine_with_polygraphy(
    inputs: np.ndarray,
    engine_path: Path,
    input_name: str | None,
    output_name: str | None,
    batch_size: int | None,
) -> np.ndarray:
    """Run a serialized TensorRT engine via Polygraphy when available."""

    try:
        from polygraphy.backend.common import bytes_from_path  # type: ignore[import-not-found]
        from polygraphy.backend.trt import TrtRunner, engine_from_bytes  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "TensorRT runner requires the TensorRT/Polygraphy runtime in the backend "
            "environment. Install vendor TensorRT libraries and Polygraphy before "
            "using this runner on real engines."
        ) from exc

    engine_loader = engine_from_bytes(bytes_from_path(str(engine_path)))
    action_batches: list[np.ndarray] = []
    with TrtRunner(engine_loader) as runner:
        inferred_input_name = input_name
        if inferred_input_name is None:
            metadata = runner.get_input_metadata()
            if len(metadata) != 1:
                raise ValueError(
                    "TensorRT engine has multiple inputs; pass --input-name explicitly"
                )
            inferred_input_name = next(iter(metadata.keys()))

        step = batch_size or len(inputs)
        if step <= 0:
            raise ValueError("batch_size must be positive")
        for start in range(0, len(inputs), step):
            batch = inputs[start : start + step]
            result = runner.infer(feed_dict={inferred_input_name: batch})
            action_batches.append(
                _first_output_from_backend_result(result, output_name, "TensorRT")
            )

    return np.concatenate(action_batches, axis=0)


def _trt_nptype(tensorrt_module: Any, dtype: Any) -> np.dtype:
    if hasattr(tensorrt_module, "nptype"):
        return np.dtype(tensorrt_module.nptype(dtype))
    name = str(dtype)
    if "FLOAT" in name or "float32" in name:
        return np.dtype(np.float32)
    if "HALF" in name or "float16" in name:
        return np.dtype(np.float16)
    if "INT8" in name or "int8" in name:
        return np.dtype(np.int8)
    if "INT32" in name or "int32" in name:
        return np.dtype(np.int32)
    raise TypeError(f"Unsupported TensorRT tensor dtype: {dtype}")


def _cuda_call(cudart: Any, result: Any, label: str) -> Any:
    if not isinstance(result, tuple) or not result:
        return result
    error = result[0]
    success = cudart.cudaError_t.cudaSuccess
    if error != success:
        raise RuntimeError(f"{label} failed with CUDA error {error}")
    if len(result) == 1:
        return None
    if len(result) == 2:
        return result[1]
    return result[1:]


def _tensorrt_io_names(engine: Any, tensorrt_module: Any) -> tuple[list[str], list[str]]:
    input_names: list[str] = []
    output_names: list[str] = []
    if hasattr(engine, "num_io_tensors"):
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            mode = engine.get_tensor_mode(name)
            if mode == tensorrt_module.TensorIOMode.INPUT:
                input_names.append(name)
            elif mode == tensorrt_module.TensorIOMode.OUTPUT:
                output_names.append(name)
    else:
        for index in range(engine.num_bindings):
            name = engine.get_binding_name(index)
            if engine.binding_is_input(index):
                input_names.append(name)
            else:
                output_names.append(name)
    return input_names, output_names


def _resolve_single_tensorrt_name(
    available: list[str],
    requested: str | None,
    kind: str,
) -> str:
    if requested is not None:
        if requested not in available:
            raise ValueError(f"TensorRT {kind} tensor {requested!r} not in engine tensors {available}")
        return requested
    if len(available) != 1:
        raise ValueError(f"TensorRT engine has multiple {kind}s; pass --{kind}-name explicitly")
    return available[0]


def _run_tensorrt_engine_native(
    inputs: np.ndarray,
    engine_path: Path,
    input_name: str | None,
    output_name: str | None,
    batch_size: int | None,
) -> np.ndarray:
    """Run a serialized TensorRT engine using TensorRT and cuda-python only."""

    try:
        import tensorrt as trt  # type: ignore[import-not-found]
        from cuda import cudart  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "TensorRT native runner requires Python packages 'tensorrt' and 'cuda'."
        ) from exc

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError(f"Failed to create TensorRT execution context: {engine_path}")

    input_names, output_names = _tensorrt_io_names(engine, trt)
    resolved_input_name = _resolve_single_tensorrt_name(input_names, input_name, "input")
    resolved_output_name = _resolve_single_tensorrt_name(output_names, output_name, "output")

    static_input_shape = tuple(int(dim) for dim in engine.get_tensor_shape(resolved_input_name))
    if any(dim < 0 for dim in static_input_shape):
        if batch_size is None:
            raise ValueError("batch_size is required for dynamic-shape TensorRT engines")
        step = batch_size
    else:
        step = batch_size or int(static_input_shape[0])
    if step <= 0:
        raise ValueError("batch_size must be positive")

    stream = _cuda_call(cudart, cudart.cudaStreamCreate(), "cudaStreamCreate")
    outputs: list[np.ndarray] = []
    device_ptrs: list[int] = []
    try:
        for start in range(0, len(inputs), step):
            batch = np.ascontiguousarray(inputs[start : start + step])
            if len(batch) != step and not any(dim < 0 for dim in static_input_shape):
                # Static engines cannot consume partial batches. Gate 0 probe actors use batch 1.
                raise ValueError(
                    "Last TensorRT batch is smaller than the static engine batch; "
                    "use a batch-size that divides the state count"
                )
            if any(dim < 0 for dim in static_input_shape):
                context.set_input_shape(resolved_input_name, tuple(batch.shape))
            elif tuple(batch.shape) != static_input_shape:
                raise ValueError(
                    f"TensorRT input batch has shape {batch.shape}, expected {static_input_shape}"
                )

            input_nbytes = int(batch.nbytes)
            input_device = int(_cuda_call(cudart, cudart.cudaMalloc(input_nbytes), "cudaMalloc(input)"))
            device_ptrs.append(input_device)
            _cuda_call(
                cudart,
                cudart.cudaMemcpyAsync(
                    input_device,
                    batch.ctypes.data,
                    input_nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    stream,
                ),
                "cudaMemcpyAsync(input)",
            )

            output_shape = tuple(int(dim) for dim in context.get_tensor_shape(resolved_output_name))
            output_dtype = _trt_nptype(trt, engine.get_tensor_dtype(resolved_output_name))
            output_host = np.empty(output_shape, dtype=output_dtype)
            output_nbytes = int(output_host.nbytes)
            output_device = int(_cuda_call(cudart, cudart.cudaMalloc(output_nbytes), "cudaMalloc(output)"))
            device_ptrs.append(output_device)

            context.set_tensor_address(resolved_input_name, input_device)
            context.set_tensor_address(resolved_output_name, output_device)
            if not context.execute_async_v3(stream_handle=stream):
                raise RuntimeError("TensorRT execute_async_v3 failed")
            _cuda_call(
                cudart,
                cudart.cudaMemcpyAsync(
                    output_host.ctypes.data,
                    output_device,
                    output_nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    stream,
                ),
                "cudaMemcpyAsync(output)",
            )
            _cuda_call(cudart, cudart.cudaStreamSynchronize(stream), "cudaStreamSynchronize")
            outputs.append(np.asarray(output_host, dtype=float))

            for ptr in device_ptrs:
                _cuda_call(cudart, cudart.cudaFree(ptr), "cudaFree")
            device_ptrs.clear()
    finally:
        for ptr in device_ptrs:
            _cuda_call(cudart, cudart.cudaFree(ptr), "cudaFree")
        _cuda_call(cudart, cudart.cudaStreamDestroy(stream), "cudaStreamDestroy")
    return np.concatenate(outputs, axis=0)


def _run_tensorrt_engine(
    inputs: np.ndarray,
    engine_path: Path,
    input_name: str | None,
    output_name: str | None,
    batch_size: int | None,
) -> np.ndarray:
    try:
        return _run_tensorrt_engine_with_polygraphy(
            inputs,
            engine_path,
            input_name,
            output_name,
            batch_size,
        )
    except RuntimeError as exc:
        if "Polygraphy" not in str(exc):
            raise
        return _run_tensorrt_engine_native(
            inputs,
            engine_path,
            input_name,
            output_name,
            batch_size,
        )


def write_tensorrt_backend_action_dump(
    states_path: str | Path,
    engine_path: str | Path,
    output_path: str | Path,
    *,
    input_key: str = "observation",
    input_name: str | None = None,
    output_name: str | None = None,
    input_dtype: str = "float32",
    batch_size: int | None = None,
    repeat_id: int = 0,
    valid: bool = True,
    output_format: str | None = None,
    infer_fn: TensorRTInferFn | None = None,
) -> dict[str, Any]:
    """Run a TensorRT engine over fixed states and write a raw action dump."""

    engine = Path(engine_path)
    if not engine.exists():
        raise FileNotFoundError(f"Missing TensorRT engine file: {engine}")
    if batch_size is not None and batch_size <= 0:
        raise ValueError("batch_size must be positive")

    states = _load_runner_states(states_path, input_key)
    dtype = np.dtype(input_dtype)
    inputs = np.asarray(states[input_key], dtype=dtype)
    state_ids = np.asarray(states["state_id"])
    run_infer = infer_fn or _run_tensorrt_engine
    actions = _normalize_runner_actions(
        run_infer(inputs, engine, input_name, output_name, batch_size),
        len(state_ids),
        "TensorRT",
    )
    info = _write_action_dump(
        state_ids,
        actions,
        output_path,
        repeat_id=repeat_id,
        valid=valid,
        output_format=output_format,
    )
    info.update(
        {
            "engine_path": str(engine),
            "input_key": input_key,
            "input_name": input_name,
            "output_name": output_name,
            "input_dtype": str(dtype),
            "batch_size": batch_size,
            "runner": "tensorrt",
        }
    )
    return info


def _resolve_hailo_interface(hailo_platform: Any, interface: str | None) -> Any:
    if interface is None:
        return None
    enum = getattr(hailo_platform, "HailoStreamInterface", None)
    if enum is None:
        raise ValueError("Installed HailoRT does not expose HailoStreamInterface")
    candidates = [
        interface,
        interface.upper(),
        interface.lower(),
        interface.capitalize(),
    ]
    if interface.lower() == "pcie":
        candidates.append("PCIe")
    for candidate in candidates:
        if hasattr(enum, candidate):
            return getattr(enum, candidate)
    raise ValueError(f"Unknown Hailo stream interface: {interface!r}")


def _run_hailo_hef_with_hailort(
    inputs: np.ndarray,
    hef_path: Path,
    input_name: str | None,
    output_name: str | None,
    batch_size: int | None,
    interface: str | None,
) -> np.ndarray:
    """Run a Hailo HEF using the HailoRT Python API when available."""

    try:
        import hailo_platform  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "HailoRT Python runtime is not installed. Install hailo_platform and "
            "the matching HailoRT system libraries on the backend host before "
            "using this runner."
        ) from exc

    hef = hailo_platform.HEF(str(hef_path))
    resolved_interface = _resolve_hailo_interface(hailo_platform, interface)
    configure_params_factory = hailo_platform.ConfigureParams.create_from_hef
    if resolved_interface is None:
        try:
            configure_params = configure_params_factory(hef)
        except TypeError as exc:
            if "interface" not in str(exc):
                raise
            resolved_interface = _resolve_hailo_interface(hailo_platform, "pcie")
            configure_params = configure_params_factory(hef, interface=resolved_interface)
    else:
        configure_params = configure_params_factory(hef, interface=resolved_interface)

    action_batches: list[np.ndarray] = []
    step = batch_size or len(inputs)
    if step <= 0:
        raise ValueError("batch_size must be positive")

    with hailo_platform.VDevice() as target:
        network_groups = target.configure(hef, configure_params)
        if len(network_groups) != 1:
            raise ValueError(
                f"Expected one Hailo network group, got {len(network_groups)}"
            )
        network_group = network_groups[0]
        network_group_params = network_group.create_params()
        input_vstream_params = hailo_platform.InputVStreamParams.make(
            network_group,
            format_type=hailo_platform.FormatType.FLOAT32,
        )
        output_vstream_params = hailo_platform.OutputVStreamParams.make(
            network_group,
            format_type=hailo_platform.FormatType.FLOAT32,
        )
        input_infos = hef.get_input_vstream_infos()
        output_infos = hef.get_output_vstream_infos()
        selected_input_name = input_name or input_infos[0].name
        selected_output_name = output_name or output_infos[0].name
        if input_name is None and len(input_infos) != 1:
            raise ValueError("Hailo HEF has multiple inputs; pass --input-name")
        if output_name is None and len(output_infos) != 1:
            raise ValueError("Hailo HEF has multiple outputs; pass --output-name")

        with network_group.activate(network_group_params):
            with hailo_platform.InferVStreams(
                network_group,
                input_vstream_params,
                output_vstream_params,
            ) as infer_pipeline:
                for start in range(0, len(inputs), step):
                    batch = inputs[start : start + step]
                    result = infer_pipeline.infer({selected_input_name: batch})
                    batch_actions = _first_output_from_backend_result(
                        result,
                        selected_output_name,
                        "Hailo",
                    )
                    action_batches.append(
                        _normalize_batch_actions(batch_actions, len(batch), "Hailo")
                    )

    return np.concatenate(action_batches, axis=0)


def write_hailo_backend_action_dump(
    states_path: str | Path,
    hef_path: str | Path,
    output_path: str | Path,
    *,
    input_key: str = "observation",
    input_name: str | None = None,
    output_name: str | None = None,
    input_dtype: str = "float32",
    batch_size: int | None = None,
    interface: str | None = None,
    repeat_id: int = 0,
    valid: bool = True,
    output_format: str | None = None,
    infer_fn: HailoInferFn | None = None,
) -> dict[str, Any]:
    """Run a Hailo HEF over fixed states and write a raw action dump."""

    hef = Path(hef_path)
    if not hef.exists():
        raise FileNotFoundError(f"Missing Hailo HEF file: {hef}")
    if batch_size is not None and batch_size <= 0:
        raise ValueError("batch_size must be positive")

    states = _load_runner_states(states_path, input_key)
    dtype = np.dtype(input_dtype)
    inputs = np.asarray(states[input_key], dtype=dtype)
    state_ids = np.asarray(states["state_id"])
    run_infer = infer_fn or _run_hailo_hef_with_hailort
    actions = _normalize_runner_actions(
        run_infer(inputs, hef, input_name, output_name, batch_size, interface),
        len(state_ids),
        "Hailo",
    )
    info = _write_action_dump(
        state_ids,
        actions,
        output_path,
        repeat_id=repeat_id,
        valid=valid,
        output_format=output_format,
    )
    info.update(
        {
            "hef_path": str(hef),
            "input_key": input_key,
            "input_name": input_name,
            "output_name": output_name,
            "input_dtype": str(dtype),
            "batch_size": batch_size,
            "interface": interface,
            "runner": "hailo",
        }
    )
    return info


def create_synthetic_numpy_runner_fixture(
    output_dir: str | Path,
    gate_config: Any | None = None,
) -> dict[str, Any]:
    """Create states, policy JSON files, and raw dumps using the NumPy runner."""

    from aep.gate0.artifacts import BackendOutputSpec
    from aep.gate0.probe import Gate0Config

    cfg = gate_config or Gate0Config()
    cfg.validate()
    output = Path(output_dir)
    policies_dir = output / "policies"
    raw_dir = output / "raw_backend_outputs"
    output.mkdir(parents=True, exist_ok=True)
    policies_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.synthetic_seed)
    state_count = cfg.synthetic_state_count
    input_dim = max(5, cfg.synthetic_action_dim + 2)
    action_dim = cfg.synthetic_action_dim
    state_ids = np.arange(state_count, dtype=np.int64)
    observations = rng.normal(size=(state_count, input_dim)).astype(float)
    observations[:, 0] = rng.uniform(0.002, 0.01, size=state_count)
    base_weight = rng.normal(scale=0.05, size=(action_dim, input_dim))
    base_bias = rng.normal(scale=0.02, size=action_dim)
    base_policy = NumpyLinearPolicy(
        policy_id="synthetic_fp32_linear_actor",
        weight=base_weight,
        bias=base_bias,
    )
    pi_fp32 = base_policy.predict(observations)

    states_path = output / "states.npz"
    np.savez(
        states_path,
        state_id=state_ids,
        episode_id=np.zeros(state_count, dtype=np.int64),
        t=np.arange(state_count, dtype=np.int64),
        sim_state=rng.normal(size=(state_count, input_dim + 1)).astype(float),
        observation=observations,
        pi_fp32=pi_fp32,
        reward_fp32=np.zeros(state_count, dtype=float),
        done_fp32=np.zeros(state_count, dtype=bool),
        initial_state_id=state_ids,
    )

    basis = np.eye(action_dim, dtype=float)
    delta_directions = [
        basis[0],
        basis[1],
        -0.8 * basis[0] + 0.6 * basis[2 % action_dim],
    ]
    for idx in range(3, len(cfg.candidate_backend_ids)):
        delta_directions.append(np.roll(basis[idx % action_dim], idx))

    backend_specs: list[BackendOutputSpec] = []
    raw_outputs: list[dict[str, Any]] = []
    for backend_idx, backend_id in enumerate(cfg.candidate_backend_ids):
        delta_weight = np.zeros_like(base_weight)
        delta_weight[:, 0] = delta_directions[backend_idx]
        backend_policy = NumpyLinearPolicy(
            policy_id=f"synthetic_{backend_id}_linear_actor",
            weight=base_weight + delta_weight,
            bias=base_bias,
        )
        policy_path = policies_dir / f"{backend_id}.json"
        save_numpy_linear_policy(backend_policy, policy_path)
        for repeat_id in range(cfg.synthetic_repeat_count):
            suffix = f"_r{repeat_id}" if cfg.synthetic_repeat_count > 1 else ""
            raw_path = raw_dir / f"{backend_id}{suffix}.jsonl"
            dump_info = write_numpy_backend_action_dump(
                states_path,
                policy_path,
                raw_path,
                repeat_id=repeat_id,
            )
            raw_outputs.append(dump_info)
            backend_specs.append(
                BackendOutputSpec(
                    path=str(raw_path),
                    backend_id=backend_id,
                    precision="int8",
                    compiler_version="numpy-linear-synthetic",
                    runtime_version="numpy",
                    model_hash=backend_policy.policy_id,
                    repeat_id=repeat_id,
                )
            )

    save_numpy_linear_policy(base_policy, policies_dir / "fp32_reference.json")
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "states_path": str(states_path),
        "policies_dir": str(policies_dir),
        "raw_dir": str(raw_dir),
        "backend_specs": [asdict(spec) for spec in backend_specs],
        "raw_outputs": raw_outputs,
        "state_count": state_count,
        "input_dim": input_dim,
        "action_dim": action_dim,
    }
    (output / "runner_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "states_path": str(states_path),
        "backend_specs": backend_specs,
        "raw_outputs": raw_outputs,
        "summary_path": str(output / "runner_summary.json"),
        "output_dir": str(output),
    }
