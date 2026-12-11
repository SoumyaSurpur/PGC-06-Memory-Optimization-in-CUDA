# CUDA Memory Optimization – Matrix Transpose & Multiplication Benchmarks

## Overview

This repository contains a CUDA benchmarking study focused on how global-memory access patterns impact GPU kernel throughput. Using `exp6.cu`, the benchmark evaluates an uncoalesced matrix transpose against a shared-memory coalesced transpose, alongside a baseline naive matrix multiplication kernel.

## Objectives

- Implement and verify CUDA kernels for matrix transposition and matrix multiplication.
- Measure kernel execution time and effective memory bandwidth / compute throughput using CUDA events.
- Quantify the performance improvement gained by coalescing global-memory reads and writes via padded shared-memory tiles.

## Implemented Kernels

1. **Uncoalesced Matrix Transpose (`transposeNaive`)** — Transposes a `4096 × 4096` single-precision matrix directly in global memory (`32 × 32` thread blocks), resulting in strided, uncoalesced writes.
2. **Coalesced Matrix Transpose (`transposeCoalesced`)** — Uses a `32 × 33` shared-memory tile (`TILE × (TILE + 1)`) to eliminate bank conflicts and ensure both global loads and global stores are coalesced across a `4096 × 4096` matrix.
3. **Naive Matrix Multiplication (`matMulNaive`)** — Computes `C = A × B` for `1024 × 1024` single-precision matrices using `16 × 16` thread blocks directly from global memory.

## Test Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| Compute Capability | 12.0 |
| CUDA Compiler | CUDA 13.4 (`nvcc V13.4.92`) |
| Host Environment | Windows (Visual Studio 2026 x64 Native Tools Command Prompt) |

## Build & Run Walkthrough

Execute the following commands from the root of the repository:

### 1. Verify GPU Availability

```cmd
nvidia-smi
```

Confirms the active NVIDIA GPU, installed driver version, CUDA support, and current device utilization.

![GPU detection](screenshots/01-gpu-detection.png)

### 2. Confirm CUDA Compiler Version

```cmd
nvcc --version
```

Outputs the installed `nvcc` release and build details.

![CUDA compiler version](screenshots/02-cuda-version.png)

### 3. Inspect Workspace Files

```cmd
dir
```

Verifies that `exp6.cu` is present in the working directory before compilation.

![Source directory](screenshots/03-source-directory.png)

### 4. Compile the Benchmark

```cmd
nvcc -O2 -o exp6.exe exp6.cu
```

Builds the CUDA program with `-O2` optimization and outputs `exp6.exe`. *(Note: the compilation screenshot below was captured in the original `Experiment6` working directory.)*

![Compilation](screenshots/04-compilation.png)

### 5. Run the Executable

```cmd
exp6.exe
```

Runs all three kernels (with warmup passes prior to event timing), validates outputs against CPU reference checks, and prints latency and throughput metrics. Optional CLI arguments allow overriding matrix sizes (`exp6.exe <transpose_N> <matmul_N>`).

![Execution results](screenshots/05-execution.png)

## Benchmark Results

| Kernel | Matrix Dimensions | Avg. Runtime | Throughput | Validation |
|---|---:|---:|---:|---|
| Uncoalesced Transpose | 4096 × 4096 | 0.791 ms | 169.7 GB/s | PASS |
| Coalesced Transpose | 4096 × 4096 | 0.413 ms | 324.7 GB/s | PASS |
| Naive Matrix Multiplication | 1024 × 1024 | 1.388 ms | 1546.7 GFLOPS | PASS |

Switching from uncoalesced global writes to a padded shared-memory coalesced transpose improved bandwidth from `169.7 GB/s` to `324.7 GB/s` — a **1.91× speedup** on this GPU.

Full console output and tabular data are stored in [`results/Experiment6_Output.txt`](results/Experiment6_Output.txt) and [`results/results.csv`](results/results.csv).

## Performance Comparison

![CUDA kernel execution-time comparison](graphs/experiment6_results.png)

The chart illustrates the execution-time gap between the three kernels, highlighting the latency reduction achieved by coalesced global-memory access.

## Repository Layout

```text
Memory-Optimization-in-CUDA/
├── .gitignore
├── README.md
├── exp6.cu
├── results/
│   ├── Experiment6_Output.txt
│   └── results.csv
├── screenshots/
│   ├── 01-gpu-detection.png
│   ├── 02-cuda-version.png
│   ├── 03-source-directory.png
│   ├── 04-compilation.png
│   └── 05-execution.png
└── graphs/
    └── experiment6_results.png
```

## Summary

On the NVIDIA GeForce RTX 5060 Ti, all three CUDA kernels compiled cleanly and passed functional verification. Restructuring the matrix transpose to stage data through padded shared memory cut execution time nearly in half (`0.791 ms` down to `0.413 ms`, **1.91× faster**), demonstrating the substantial impact of memory coalescing on bandwidth-bound GPU workloads. Meanwhile, the unoptimized matrix multiplication baseline achieved `1546.7 GFLOPS` at `1024 × 1024`.

*Benchmark figures reflect a single test run and can vary based on driver version, clock boosts, background GPU load, and thermal conditions.*
