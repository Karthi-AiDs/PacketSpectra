# PacketSpectra

**GPU-Accelerated Network Traffic Anomaly Detection with CUDA C++, cuFFT, and Thrust.**

An educational CUDA capstone that analyzes windowed packet-count series, computes CPU and GPU statistics, measures high-frequency spectral power with batched cuFFT, and ranks anomalous traffic windows with Thrust. This is heuristic anomaly scoring, **not** a production intrusion detection system.

## Requirements

Linux, NVIDIA GPU and compatible CUDA driver/toolkit (including nvcc, cuFFT and Thrust), C++17, GNU Make; Python 3 for dataset generation and validation.

## Quick start

```bash
nvidia-smi
nvcc --version
make
make run
python3 scripts/validate_results.py --results results/anomalies.csv
```

Defaults: 128 synthetic traffic windows, 256 samples per window, seed 42. Each run writes CSVs and logs to results/. To configure:

```bash
./build/packetspectra --windows 1024 --samples 256 --threshold 3 --seed 42 --output-dir results
python3 scripts/generate_data.py --windows 128 --samples 256 --output data/traffic.csv
./build/packetspectra --input data/traffic.csv --output-dir results
./build/packetspectra --help
```

CSV input requires header `window_id,sample_index,packet_count` and ordered, zero-based windows of equal length. Samples must be a power of two in 64–2048; windows 1–65536.

## Architecture

1. Synthetic or CSV packet-count windows are loaded on the host.
2. A sequential CPU baseline computes per-window mean, standard deviation, and peak.
3. CUDA shared-memory reductions compute corresponding GPU statistics.
4. A batched complex cuFFT forward transform analyzes each window.
5. The GPU computes the fraction of non-DC positive-frequency power above N/4, combining this with traffic statistics into a heuristic anomaly score.
6. Thrust sorts window IDs by descending score.
7. Reports include anomalies.csv, ranking.csv, benchmark.csv, and execution_log.txt.

Synthetic anomaly labels are not inputs to GPU anomaly scoring.

## Benchmark interpretation

`cpu_statistics_ms` and `gpu_statistics_kernel_ms` measure the corresponding statistics workload (GPU event excludes transfers). `gpu_fft_ms` measures FFT. `gpu_total_pipeline_ms` includes allocations, transfers, FFT, sorting, and synchronization, and **must not be treated as equivalent to CPU statistics time**. GPU/CPU statistical differences are reported. Do not claim a speedup until measured on an actual CUDA GPU.

## Coursera submission evidence

```bash
bash run.sh
nvidia-smi > results/gpu_information.txt
zip -r PacketSpectra_Execution_Artifacts.zip results
```

Record a 5–10-minute demonstration describing the problem, CUDA kernels, cuFFT, Thrust, CLI, real outputs, benchmarking, and limitations.

## Limitations

This educational project uses aggregated packet-count windows and a static expected traffic baseline, not packet inspection or validated attack detection. A real network detection system would require labeled-data evaluation, adaptive thresholds, calibrated alerts, and streaming engineering.

See docs/architecture.md for details. MIT licensed.