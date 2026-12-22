# NVIDIA Benchmark Record

This record covers the NVIDIA A100-SXM4-80GB run for the NineToothed compiler
optimization in the `2026-autumn-mingdaw689-1-2` branch.

## Environment

- GPU: NVIDIA A100-SXM4-80GB
- Python: 3.10.12
- PyTorch: 2.12.0
- Triton: 3.7.0
- CUDA: 12.9
- NineToothed backend: `triton`
- NineToothed platform: `nvidia-a100`
- Compute capability: `sm_80`
- Baseline NineToothed: `4295e9c767805b619418f9ab8d0692f186772b1b`
- Optimized NineToothed: `d03efbe0ad05fb41b8f1b7bd0c32baee79d0b7be`
- ntops.lab: `338ec0bbd87b090ad796b85add37e7918fcdcfb3`

## Timing Method

The benchmark command is `scripts/benchmark_nvidia.py`. Each selected spec is
checked against its PyTorch reference before timing. CUDA events measure 100
iterations with 20 repeated launches per sample after 30 warmups. Output
tensors are reused during timing, so the reported values represent steady-state
kernel execution. The full raw JSON files remain in the local `artifacts/`
directory used to produce this record.

## Dynamic-Width Reduction Results

These operators used scalar fallback at the baseline commit and row-vector
lowering after the compiler change.

| Operator | Baseline (μs) | Optimized (μs) | Speedup | Point score |
| --- | ---: | ---: | ---: | ---: |
| `_safe_softmax` | 128.307 | 35.533 | 3.611× | 26.110 |
| `log_softmax` | 831.795 | 34.611 | 24.033× | 230.325 |
| `scaled_softmax` | 70.758 | 34.765 | 2.035× | 10.353 |
| `softmax` | 70.758 | 34.765 | 2.035× | 10.353 |

The point score uses the competition formula `10 × (speedup − 1)` and is shown
before per-operator and per-platform averaging.

## Generality Checks

Fixed-width reduction and normalization kernels already selected row-vector
lowering at baseline. They were measured as controls and retained in the raw
results, including small variations caused by Triton tuning and GPU load. The
compiler regression suite covers masked row normalization, dynamic store-shape
compatibility, runtime rejection of mismatched dynamic output widths, and
rejection of non-row-compatible shapes.

## Reproduction

```bash
PYTHONPATH=src python scripts/benchmark_nvidia.py \
  --operator softmax --operator log_softmax \
  --operator _safe_softmax --operator scaled_softmax \
  --warmup 30 --iterations 100 --batch 20 \
  --output artifacts/optimized_softmax_reuse.json
```

Run the same command with `--ninetoothed-root` pointing at a checkout of the
baseline NineToothed commit to produce the comparison side.
