# PacketSpectra architecture

Input rectangular packet-count CSV or reproducibly generated synthetic time-window series -> sequential CPU baseline -> CUDA shared-memory per-window mean/standard deviation/peak -> cuFFT batched forward C2C -> high-frequency energy ratio -> CUDA scoring -> Thrust score sorting -> CSV and execution log.

## GPU memory
- All packet counts are copied once to a contiguous device array.
- The statistics kernel maps one 256-thread CUDA block to each window.
- Statistics are reduced through three shared-memory arrays.
- The input is converted to complex values, imaginary parts initialized to zero.
- cufftPlanMany computes an independent 1D forward FFT for each window.
- High-frequency energy excludes DC, and divides high-bin energy by total non-DC positive-frequency energy.
- Scores are generated per-window without looking at synthetic anomaly labels.
- Thrust sorts descending scores and preserves window ids through key-value sorting.

## Numerical validity
The CPU statistics baseline uses double-precision accumulation and the GPU kernel uses float, so modest floating-point error is expected. Review reported max errors; tests should compare with a stated tolerance. FFT analysis is a heuristic frequency indicator, not attack classification.

## Benchmark caveat
gpu_statistics_kernel_ms is comparable to cpu_statistics_ms for the statistics-only task, but neither includes identical runtime overhead. gpu_total_pipeline_ms includes allocations, H2D and D2H transfers, FFT, sorting, and device synchronization; it should not be used as if it were the same workload as CPU statistics.
