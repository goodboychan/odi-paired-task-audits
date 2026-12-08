"""Self-contained sealed remote SDK campaign; no repository imports on build host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
import time
import numpy as np


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def metadata(path):
    with tarfile.open(path, "r:*") as tar:
        names = [m.name for m in tar if m.name.endswith(".metadata.json")]
        if len(names) != 1:
            raise ValueError("ambiguous HAR metadata")
        return json.load(tar.extractfile(names[0]))


def counts(log):
    return [int(x) for x in re.findall(r"Using dataset with\s+(\d+)\s+entries for calibration", log)]


def validate(root):
    spec, seal, receipt = read(root/"spec.json"), read(root/"seal.json"), read(root/"dispatch.json")
    if sha(root/"spec.json") != seal["spec_sha256"] or sha(Path(__file__)) != seal["worker_sha256"]:
        raise ValueError("worker or spec changed")
    if receipt["status"] != "committed_sources_verified" or receipt["seal_sha256"] != sha(root/"seal.json"):
        raise ValueError("missing committed dispatch receipt")
    for name, digest in spec["input_sha256"].items():
        if sha(root/name) != digest:
            raise ValueError("staged input changed: " + name)
    if platform.node() != spec["host"] or sys.executable != spec["python"]:
        raise ValueError("host/interpreter changed")
    return spec, seal


def infer(har, panel, spec, dest, reference=None):
    import hailo_sdk_client as sdk
    if sdk.__version__ != spec["dfc_version"]:
        raise ValueError("SDK changed")
    runner = sdk.ClientRunner(har=str(har))
    records, arrays = [], []
    with runner.infer_context(sdk.InferenceContext.SDK_QUANTIZED) as context:
        for repeat in range(spec["repeats"]):
            chunks = []
            for start in range(0, len(panel), spec["batch_rows"]):
                rows = panel[start:start+spec["batch_rows"]]
                a = np.asarray(runner.infer(context, rows)).reshape(len(rows), -1)
                if a.dtype != np.float32 or a.shape[1] != spec["output_columns"] or not np.isfinite(a).all():
                    raise ValueError("invalid emulator logits")
                chunks.append(a)
            a = np.concatenate(chunks)
            path = dest/f"logits_{repeat}.npy"
            np.save(path, a, allow_pickle=False)
            records.append({"path": path.name, "sha256": sha(path), "shape": list(a.shape)})
            arrays.append(a)
            if reference is not None:
                ref = np.load(reference[repeat], allow_pickle=False)
                if a.shape != ref.shape or a.dtype != ref.dtype or a.tobytes() != ref.tobytes():
                    raise ValueError("historical raw-output differential failed")
    return records, all(a.tobytes() == arrays[0].tobytes() for a in arrays)


def worker(root, cell):
    spec, _ = validate(root)
    entry = next(c for c in spec["all_cells"] if c["cell_id"] == cell)
    out = root/"results"/cell
    out.mkdir(parents=True, exist_ok=False)
    result = {"cell": entry, "status": "running", "started": time.time(), "spec_sha256": sha(root/"spec.json")}
    try:
        import hailo_sdk_client as sdk
        if sdk.__version__ != spec["dfc_version"]:
            raise ValueError("SDK changed")
        result["environment"] = {"host": platform.node(), "python": sys.version, "sdk": sdk.__version__, "numpy": np.__version__}
        rows = np.load(root/"rows.npy", mmap_mode="r", allow_pickle=False)
        panel = np.ascontiguousarray(rows[entry["panel_indices"]])
        if entry["kind"] == "differential":
            result["outputs"], result["repeat_identical"] = infer(root/"historical.har", panel, spec, out,
                [root/name for name in spec["reference_outputs"]])
        else:
            calibration = out/"calibration.npy"
            np.save(calibration, np.ascontiguousarray(rows[entry["row_indices"]]), allow_pickle=False)
            optimized = out/"optimized.har"
            level = spec["levels"][entry["level"]]
            command = [spec["hailo"], "optimize", str(root/"source.har"), "--hw-arch", spec["hw_arch"],
                       "--calib-set-path", str(calibration), "--model-script", str(root/level["filename"]), "--output-har-path", str(optimized)]
            with (out/"optimize.stdout.log").open("x") as stdout, (out/"optimize.stderr.log").open("x") as stderr:
                completed = subprocess.run(command, cwd=out, stdout=stdout, stderr=stderr)
            result["optimizer_returncode"] = completed.returncode
            log = (out/"optimize.stdout.log").read_text(errors="replace")+(out/"optimize.stderr.log").read_text(errors="replace")
            result["reported_calibration_counts"] = counts(log)
            if completed.returncode:
                raise ValueError("optimizer failed")
            result["har_sha256"] = sha(optimized)
            result["mo_flavor"] = metadata(optimized)["mo_flavor"]
            if result["mo_flavor"]["optimization_level"] != level["optimization_level"]:
                raise ValueError("effective level differs from requested level")
            result["outputs"], result["repeat_identical"] = infer(optimized, panel, spec, out)
        result["status"] = "completed"
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    result["finished"] = time.time()
    save(out/"result.json", result)
    return result["status"] == "completed"


def campaign(root):
    spec, seal = validate(root)
    if (root/"campaign_started.json").exists():
        raise ValueError("campaign already attempted; no retry")
    save(root/"campaign_started.json", {"pid": os.getpid(), "started": time.time(), "seal": seal, "dispatch": read(root/"dispatch.json")})
    completed = []
    for cell in spec["all_cells"]:
        name = cell["cell_id"]
        with (root/(name+".stdout.log")).open("x") as stdout, (root/(name+".stderr.log")).open("x") as stderr:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "worker", "--root", str(root), "--cell", name],
                                       cwd=root, stdout=stdout, stderr=stderr, start_new_session=True)
            timed_out = False
            try:
                returncode = process.wait(timeout=spec["timeout_seconds"])
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                returncode, timed_out = process.returncode, True
        path = root/"results"/name/"result.json"
        record = read(path) if path.exists() else None
        transport = {"cell_id": name, "returncode": returncode, "timeout": timed_out, "record_present": record is not None}
        save(root/(name+".transport.json"), transport)
        completed.append(transport)
        print(json.dumps(transport), flush=True)
        valid = returncode == 0 and record is not None and record["status"] == "completed"
        if cell["kind"] != "formal" and (not valid or not record["repeat_identical"]):
            save(root/"campaign_finished.json", {"status": "support_failed_formal_not_started", "attempts": completed})
            return
    save(root/"campaign_finished.json", {"status": "all_planned_cells_attempted", "attempts": completed})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["campaign", "worker"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cell")
    args = p.parse_args()
    if args.mode == "campaign":
        campaign(args.root.resolve())
    elif not worker(args.root.resolve(), args.cell):
        raise SystemExit(1)
