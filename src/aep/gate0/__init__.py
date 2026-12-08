"""Gate 0 backend error-field schema and cosine diagnostics.

The package exports a broad convenience API, but several submodules depend on
optional runtime packages such as pandas, TensorFlow, or hardware SDKs. Keep
imports lazy so scripts that need only one export path do not require every
optional dependency to be installed in the active environment.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "BackendOutputSpec": "aep.gate0.artifacts",
    "Gate0BuildConfig": "aep.gate0.artifacts",
    "build_backend_errors_table": "aep.gate0.artifacts",
    "create_synthetic_backend_action_dumps": "aep.gate0.artifacts",
    "load_backend_action_dump": "aep.gate0.artifacts",
    "write_gate0_artifacts": "aep.gate0.artifacts",
    "CompiledBackendArtifactManifest": "aep.gate0.compiled_artifacts",
    "backend_output_spec_from_compiled_manifest": "aep.gate0.compiled_artifacts",
    "load_compiled_backend_artifact_manifest": "aep.gate0.compiled_artifacts",
    "validate_compiled_backend_artifact_manifest": "aep.gate0.compiled_artifacts",
    "write_backend_output_spec_json": "aep.gate0.compiled_artifacts",
    "write_compiled_backend_artifact_manifest": "aep.gate0.compiled_artifacts",
    "run_gate0_host_smoke_pipeline": "aep.gate0.host_smoke",
    "LQRMainActorSpec": "aep.gate0.lqr_actor",
    "make_exact_relu_lqr_parameters": "aep.gate0.lqr_actor",
    "make_lqr_main_actor_calibration_observations": "aep.gate0.lqr_actor",
    "make_lqr_main_actor_state_panel": "aep.gate0.lqr_actor",
    "write_lqr_main_actor_bundle": "aep.gate0.lqr_actor",
    "MuJoCoPPOActorSpec": "aep.gate0.mujoco_actor",
    "check_mujoco_actor_dependencies": "aep.gate0.mujoco_actor",
    "normalize_mujoco_observation": "aep.gate0.mujoco_actor",
    "train_mujoco_ppo_actor_bundle": "aep.gate0.mujoco_actor",
    "write_mujoco_actor_bundle_from_parameters": "aep.gate0.mujoco_actor",
    "Gate0Config": "aep.gate0.probe",
    "create_synthetic_gate0_fixture": "aep.gate0.probe",
    "run_gate0_probe": "aep.gate0.probe",
    "validate_gate0_artifacts": "aep.gate0.probe",
    "RealGate0Criteria": "aep.gate0.real_gate",
    "run_real_gate0_cosine_gate": "aep.gate0.real_gate",
    "validate_real_gate0_run": "aep.gate0.real_gate",
    "probe_commands": "aep.gate0.preflight",
    "probe_python_modules": "aep.gate0.preflight",
    "probe_runner_help": "aep.gate0.preflight",
    "probe_shared_libraries": "aep.gate0.preflight",
    "run_backend_preflight": "aep.gate0.preflight",
    "PolicyArtifactManifest": "aep.gate0.policy_artifacts",
    "create_synthetic_policy_reference_fixture": "aep.gate0.policy_artifacts",
    "load_policy_manifest": "aep.gate0.policy_artifacts",
    "sha256_file": "aep.gate0.policy_artifacts",
    "sha256_json": "aep.gate0.policy_artifacts",
    "validate_policy_bundle": "aep.gate0.policy_artifacts",
    "write_numpy_policy_bundle": "aep.gate0.policy_artifacts",
    "write_reference_outputs_from_bundle": "aep.gate0.policy_artifacts",
    "ProbeActorSpec": "aep.gate0.probe_actor",
    "export_probe_actor_onnx": "aep.gate0.probe_actor",
    "make_probe_actor_parameters": "aep.gate0.probe_actor",
    "probe_actor_forward_numpy": "aep.gate0.probe_actor",
    "write_probe_actor_bundle": "aep.gate0.probe_actor",
    "ProbeActorToolchainConfig": "aep.gate0.toolchain_preflight",
    "run_probe_actor_toolchain_preflight": "aep.gate0.toolchain_preflight",
    "export_probe_actor_tflite_int8": "aep.gate0.tflite_export",
    "NumpyLinearPolicy": "aep.gate0.runners",
    "create_synthetic_numpy_runner_fixture": "aep.gate0.runners",
    "load_numpy_linear_policy": "aep.gate0.runners",
    "save_numpy_linear_policy": "aep.gate0.runners",
    "write_hailo_backend_action_dump": "aep.gate0.runners",
    "write_numpy_backend_action_dump": "aep.gate0.runners",
    "write_openvino_backend_action_dump": "aep.gate0.runners",
    "write_tensorrt_backend_action_dump": "aep.gate0.runners",
    "write_tflite_backend_action_dump": "aep.gate0.runners",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load exported Gate 0 symbols on first access."""

    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
