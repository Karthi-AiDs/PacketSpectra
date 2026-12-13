#include "packetspectra.h"

#include <cuda_runtime.h>
#include <cufft.h>
#include <thrust/device_ptr.h>
#include <thrust/functional.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace packetspectra {
namespace {

void CheckCuda(cudaError_t code, const char* label) {
  if (code != cudaSuccess) {
    throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(code));
  }
}
void CheckCufft(cufftResult code, const char* label) {
  if (code != CUFFT_SUCCESS) {
    throw std::runtime_error(std::string(label) + ": cuFFT error " +
                             std::to_string(static_cast<int>(code)));
  }
}

// One block processes one window. Each lane handles multiple samples.
__global__ void StatisticsKernel(const float* input, WindowStats* output,
                                 int samples) {
  __shared__ float sum_shared[256];
  __shared__ float square_shared[256];
  __shared__ float peak_shared[256];
  int w = blockIdx.x;
  int tid = threadIdx.x;
  float sum = 0.0f;
  float squares = 0.0f;
  float peak = 0.0f;
  for (int i = tid; i < samples; i += blockDim.x) {
    float x = input[w * samples + i];
    sum += x;
    squares += x * x;
    peak = fmaxf(peak, x);
  }
  sum_shared[tid] = sum;
  square_shared[tid] = squares;
  peak_shared[tid] = peak;
  __syncthreads();
  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (tid < step) {
      sum_shared[tid] += sum_shared[tid + step];
      square_shared[tid] += square_shared[tid + step];
      peak_shared[tid] = fmaxf(peak_shared[tid], peak_shared[tid + step]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    float mean = sum_shared[0] / samples;
    float variance = fmaxf(0.0f, square_shared[0] / samples - mean * mean);
    output[w] = {mean, sqrtf(variance), peak_shared[0]};
  }
}

__global__ void CopyComplexKernel(const float* input, cufftComplex* complex,
                                  int total) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    complex[i].x = input[i];
    complex[i].y = 0.0f;
  }
}

// Ratio: power in bins [N/4, N/2] / power in non-DC positive bins [1, N/2].
__global__ void SpectralRatioKernel(const cufftComplex* spectrum,
                                    float* ratios, int samples) {
  int w = blockIdx.x;
  __shared__ float total_shared[256];
  __shared__ float high_shared[256];
  float total = 0.0f;
  float high = 0.0f;
  for (int k = threadIdx.x + 1; k <= samples / 2; k += blockDim.x) {
    cufftComplex z = spectrum[w * samples + k];
    float power = z.x * z.x + z.y * z.y;
    total += power;
    if (k >= samples / 4) high += power;
  }
  int tid = threadIdx.x;
  total_shared[tid] = total;
  high_shared[tid] = high;
  __syncthreads();
  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (tid < step) {
      total_shared[tid] += total_shared[tid + step];
      high_shared[tid] += high_shared[tid + step];
    }
    __syncthreads();
  }
  if (tid == 0) ratios[w] = high_shared[0] / fmaxf(total_shared[0], 1.0e-8f);
}

__global__ void ScoreKernel(const WindowStats* stats, const float* ratios,
                            float* scores, int windows) {
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= windows) return;
  WindowStats s = stats[w];
  // Transparent heuristic; no synthetic anomaly labels enter this computation.
  float mean_shift = fabsf(s.mean - 100.0f) / 10.0f;
  float variability = fmaxf(0.0f, s.stddev - 5.0f) / 8.0f;
  float spike = fmaxf(0.0f, s.peak - 125.0f) / 25.0f;
  float high_frequency = ratios[w] * 2.0f;
  scores[w] = mean_shift + variability + spike + high_frequency;
}

}  // namespace

Result AnalyzeGpu(const Dataset& data) {
  Result result;
  auto begin = std::chrono::steady_clock::now();
  int total = data.windows * data.samples;
  size_t input_bytes = static_cast<size_t>(total) * sizeof(float);
  float *d_input = nullptr, *d_ratios = nullptr, *d_scores = nullptr;
  WindowStats* d_stats = nullptr;
  cufftComplex* d_complex = nullptr;
  int* d_indices = nullptr;
  cufftHandle plan = 0;
  cudaEvent_t start = nullptr, stop = nullptr;
  try {
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_input), input_bytes), "allocate input");
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_stats),
                         data.windows * sizeof(WindowStats)), "allocate statistics");
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_ratios),
                         data.windows * sizeof(float)), "allocate ratios");
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_scores),
                         data.windows * sizeof(float)), "allocate scores");
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_indices),
                         data.windows * sizeof(int)), "allocate ranking");
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_complex),
                         static_cast<size_t>(total) * sizeof(cufftComplex)), "allocate FFT");
    CheckCuda(cudaMemcpy(d_input, data.counts.data(), input_bytes,
                         cudaMemcpyHostToDevice), "copy input");
    CheckCuda(cudaEventCreate(&start), "create timing start");
    CheckCuda(cudaEventCreate(&stop), "create timing stop");
    CheckCuda(cudaEventRecord(start), "start statistics timer");
    StatisticsKernel<<<data.windows, 256>>>(d_input, d_stats, data.samples);
    CheckCuda(cudaGetLastError(), "statistics launch");
    CheckCuda(cudaEventRecord(stop), "stop statistics timer");
    CheckCuda(cudaEventSynchronize(stop), "synchronize statistics");
    float ms = 0;
    CheckCuda(cudaEventElapsedTime(&ms, start, stop), "statistics elapsed time");
    result.kernel_ms = ms;

    CopyComplexKernel<<<(total + 255) / 256, 256>>>(d_input, d_complex, total);
    CheckCuda(cudaGetLastError(), "complex conversion launch");
    int dimensions[] = {data.samples};
    CheckCufft(cufftPlanMany(&plan, 1, dimensions, nullptr, 1, data.samples,
                             nullptr, 1, data.samples, CUFFT_C2C,
                             data.windows), "create batched FFT");
    CheckCuda(cudaEventRecord(start), "start FFT timer");
    CheckCufft(cufftExecC2C(plan, d_complex, d_complex, CUFFT_FORWARD), "forward FFT");
    CheckCuda(cudaEventRecord(stop), "stop FFT timer");
    CheckCuda(cudaEventSynchronize(stop), "synchronize FFT");
    CheckCuda(cudaEventElapsedTime(&ms, start, stop), "FFT elapsed time");
    result.fft_ms = ms;

    SpectralRatioKernel<<<data.windows, 256>>>(d_complex, d_ratios, data.samples);
    CheckCuda(cudaGetLastError(), "spectral kernel launch");
    ScoreKernel<<<(data.windows + 255) / 256, 256>>>(
        d_stats, d_ratios, d_scores, data.windows);
    CheckCuda(cudaGetLastError(), "scoring launch");

    result.stats.resize(data.windows);
    result.spectral_ratio.resize(data.windows);
    result.scores.resize(data.windows);
    result.ranking.resize(data.windows);
    CheckCuda(cudaMemcpy(result.stats.data(), d_stats,
                         data.windows * sizeof(WindowStats), cudaMemcpyDeviceToHost),
              "copy statistics");
    CheckCuda(cudaMemcpy(result.spectral_ratio.data(), d_ratios,
                         data.windows * sizeof(float), cudaMemcpyDeviceToHost),
              "copy spectral ratios");
    CheckCuda(cudaMemcpy(result.scores.data(), d_scores,
                         data.windows * sizeof(float), cudaMemcpyDeviceToHost),
              "copy scores");
    thrust::device_ptr<float> scores_ptr(d_scores);
    thrust::device_ptr<int> indices_ptr(d_indices);
    thrust::sequence(indices_ptr, indices_ptr + data.windows);
    thrust::sort_by_key(scores_ptr, scores_ptr + data.windows, indices_ptr,
                        thrust::greater<float>());
    CheckCuda(cudaMemcpy(result.ranking.data(), d_indices,
                         data.windows * sizeof(int), cudaMemcpyDeviceToHost),
              "copy ranking");
    CheckCuda(cudaDeviceSynchronize(), "final pipeline synchronization");
  } catch (...) {
    if (plan) cufftDestroy(plan);
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
    cudaFree(d_input); cudaFree(d_stats); cudaFree(d_ratios);
    cudaFree(d_scores); cudaFree(d_indices); cudaFree(d_complex);
    throw;
  }
  CheckCufft(cufftDestroy(plan), "destroy FFT plan");
  CheckCuda(cudaEventDestroy(start), "destroy timing start");
  CheckCuda(cudaEventDestroy(stop), "destroy timing stop");
  CheckCuda(cudaFree(d_input), "free input");
  CheckCuda(cudaFree(d_stats), "free statistics");
  CheckCuda(cudaFree(d_ratios), "free ratios");
  CheckCuda(cudaFree(d_scores), "free scores");
  CheckCuda(cudaFree(d_indices), "free ranking");
  CheckCuda(cudaFree(d_complex), "free complex input");
  result.pipeline_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - begin).count();
  return result;
}

}  // namespace packetspectra
