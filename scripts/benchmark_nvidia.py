#!/usr/bin/env python3
"""Run correctness and steady-state NVIDIA measurements for ntops.lab specs."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NINETOOCHED_ROOT = REPOSITORY_ROOT.parent / "ninetoothed"


@dataclass
class Measurement:
    operator: str
    category: str
    status: str
    correctness: str
    max_abs_error: float | None
    median_us: float | None
    minimum_us: float | None
    samples_us: list[float]
    warmup: int
    iterations: int
    batch: int
    device: str
    reuse_outputs: bool
    error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", action="append", dest="operators")
    parser.add_argument("--category")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260917)
    parser.add_argument("--skip-correctness", action="store_true")
    parser.add_argument(
        "--include-allocation",
        action="store_true",
        help="include per-call output allocation in the timed region",
    )
    parser.add_argument("--ninetoothed-root", type=Path, default=DEFAULT_NINETOOCHED_ROOT)
    return parser.parse_args()


def configure_imports(ninetoothed_root: Path) -> None:
    for root in (ninetoothed_root / "src", REPOSITORY_ROOT / "src"):
        root_string = str(root)
        if root_string not in sys.path:
            sys.path.insert(0, root_string)


def spec_module_name(record: Any) -> str:
    spec_path = record.file.replace("kernels/", "specs/")[:-3].replace("/", ".")
    return "ntops_lab.testing." + spec_path


def tensor_leaves(value: Any):
    import torch

    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensor_leaves(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensor_leaves(item)


def max_abs_error(actual: Any, expected: Any) -> float:
    import torch

    actual_leaves = list(tensor_leaves(actual))
    expected_leaves = list(tensor_leaves(expected))
    if len(actual_leaves) != len(expected_leaves):
        raise AssertionError("output tensor structure differs from the reference")
    errors = []
    for actual_tensor, expected_tensor in zip(actual_leaves, expected_leaves):
        if actual_tensor.shape != expected_tensor.shape:
            raise AssertionError(
                f"output shape differs: {actual_tensor.shape} != {expected_tensor.shape}"
            )
        if actual_tensor.dtype == torch.bool or expected_tensor.dtype == torch.bool:
            if not torch.equal(actual_tensor.bool(), expected_tensor.bool()):
                raise AssertionError("boolean output differs from the reference")
            continue
        errors.append((actual_tensor - expected_tensor).abs().max().item())
    return max(errors, default=0.0)


def run_correctness(module: Any) -> tuple[str, float | None, str | None]:
    try:
        module.check()
        inputs = module.make_inputs()
        actual = module.run(*inputs)
        expected = module.run_pytorch(*inputs)
        error = max_abs_error(actual, expected)
        return "passed", error, None
    except Exception as error:
        return "failed", None, f"{type(error).__name__}: {error}"


def _reusable_runner(module: Any, inputs: Any):
    import torch

    originals = {
        "empty": torch.empty,
        "empty_like": torch.empty_like,
    }
    records = []
    output = None

    def record_empty(*args, **kwargs):
        tensor = originals["empty"](*args, **kwargs)
        records.append(("empty", tensor))
        return tensor

    def record_empty_like(*args, **kwargs):
        tensor = originals["empty_like"](*args, **kwargs)
        records.append(("empty_like", tensor))
        return tensor

    torch.empty = record_empty
    torch.empty_like = record_empty_like
    try:
        output = module.run(*inputs)
    finally:
        torch.empty = originals["empty"]
        torch.empty_like = originals["empty_like"]

    output_ids = {id(tensor) for tensor in tensor_leaves(output)}
    reusable = {"empty": {}, "empty_like": {}}
    positions = {"empty": 0, "empty_like": 0}
    for kind, tensor in records:
        position = positions[kind]
        positions[kind] += 1
        if id(tensor) in output_ids:
            reusable[kind][position] = tensor

    if not any(reusable.values()):
        return module.run

    def runner(*runner_inputs):
        positions = {"empty": 0, "empty_like": 0}

        def reuse_empty(*args, **kwargs):
            position = positions["empty"]
            positions["empty"] += 1
            tensor = reusable["empty"].get(position)
            return tensor if tensor is not None else originals["empty"](*args, **kwargs)

        def reuse_empty_like(*args, **kwargs):
            position = positions["empty_like"]
            positions["empty_like"] += 1
            tensor = reusable["empty_like"].get(position)
            return (
                tensor
                if tensor is not None
                else originals["empty_like"](*args, **kwargs)
            )

        torch.empty = reuse_empty
        torch.empty_like = reuse_empty_like
        try:
            return module.run(*runner_inputs)
        finally:
            torch.empty = originals["empty"]
            torch.empty_like = originals["empty_like"]

    return runner


def measure(
    module: Any,
    device: str,
    warmup: int,
    iterations: int,
    batch: int,
    reuse_outputs: bool,
) -> list[float]:
    import torch

    inputs = module.make_inputs(device=device)
    runner = _reusable_runner(module, inputs) if reuse_outputs else module.run
    for _ in range(warmup):
        runner(*inputs)
    torch.cuda.synchronize()

    samples = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(batch):
            runner(*inputs)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / batch)
    return samples


def select_records(args: argparse.Namespace):
    from ntops_lab import list_operators

    records = list_operators(status="done", category=args.category)
    if args.operators:
        requested = set(args.operators)
        records = [record for record in records if record.op in requested]
        missing = requested - {record.op for record in records}
        if missing:
            raise ValueError(f"unknown or non-runnable operators: {sorted(missing)}")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        records = records[: args.limit]
    return records


def measure_record(record: Any, args: argparse.Namespace) -> Measurement:
    module = importlib.import_module(spec_module_name(record))
    correctness = "skipped"
    error = None
    maximum_error = None
    if not args.skip_correctness:
        correctness, maximum_error, error = run_correctness(module)
        if correctness != "passed":
            return Measurement(
                operator=record.op,
                category=record.category,
                status="failed",
                correctness=correctness,
                max_abs_error=maximum_error,
                median_us=None,
                minimum_us=None,
                samples_us=[],
                warmup=args.warmup,
                iterations=args.iterations,
                batch=args.batch,
                device=args.device,
                reuse_outputs=not args.include_allocation,
                error=error,
            )
    try:
        samples = measure(
            module,
            args.device,
            args.warmup,
            args.iterations,
            args.batch,
            reuse_outputs=not args.include_allocation,
        )
        return Measurement(
            operator=record.op,
            category=record.category,
            status="passed",
            correctness=correctness,
            max_abs_error=maximum_error,
            median_us=median(samples),
            minimum_us=min(samples),
            samples_us=samples,
            warmup=args.warmup,
            iterations=args.iterations,
            batch=args.batch,
            device=args.device,
            reuse_outputs=not args.include_allocation,
        )
    except Exception as error:
        return Measurement(
            operator=record.op,
            category=record.category,
            status="failed",
            correctness=correctness,
            max_abs_error=maximum_error,
            median_us=None,
            minimum_us=None,
            samples_us=[],
            warmup=args.warmup,
            iterations=args.iterations,
            batch=args.batch,
            device=args.device,
            reuse_outputs=not args.include_allocation,
            error=f"{type(error).__name__}: {error}",
        )


def main() -> int:
    args = parse_args()
    if args.warmup < 0 or args.iterations < 1 or args.batch < 1:
        raise ValueError("warmup must be non-negative, iterations and batch positive")
    configure_imports(args.ninetoothed_root)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for NVIDIA measurements")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ.setdefault("NINETOOTHED_BACKEND", "triton")
    os.environ.setdefault("NINETOOTHED_PLATFORM", "nvidia-a100")
    os.environ.setdefault("NINETOOTHED_COMPUTE_ARCH", "sm_80")

    started = time.time()
    results = []
    for record in select_records(args):
        result = measure_record(record, args)
        results.append(asdict(result))
        if result.status == "passed":
            print(
                f"{result.operator}\t{result.correctness}\t"
                f"{result.median_us:.3f} us\tmin={result.minimum_us:.3f} us"
            )
        else:
            print(f"{result.operator}\t{result.status}\t{result.error}")

    payload = {
        "schema": 1,
        "started_unix": started,
        "finished_unix": time.time(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "environment": {
            "NINETOOTHED_BACKEND": os.environ["NINETOOTHED_BACKEND"],
            "NINETOOTHED_PLATFORM": os.environ["NINETOOTHED_PLATFORM"],
            "NINETOOTHED_COMPUTE_ARCH": os.environ["NINETOOTHED_COMPUTE_ARCH"],
        },
        "results": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if all(item["status"] == "passed" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
