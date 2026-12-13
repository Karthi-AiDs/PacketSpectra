#include "packetspectra.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace ps = packetspectra;

namespace {
struct Options {
  int windows = 128;
  int samples = 256;
  unsigned int seed = 42;
  float threshold = 3.0f;
  std::string input;
  std::string output_dir = "results";
};

void PrintHelp() {
  std::cout << "PacketSpectra -- GPU traffic anomaly scoring\n"
            << "  --windows N      Synthetic window count (1..65536, default 128)\n"
            << "  --samples N      Samples/window (power of two, 64..2048, default 256)\n"
            << "  --seed N         Synthetic random seed (default 42)\n"
            << "  --threshold X    Anomaly score threshold (default 3.0)\n"
            << "  --input FILE     Input CSV instead of synthetic traffic\n"
            << "  --output-dir DIR Output CSV/log directory (default results)\n"
            << "  --help           Show this help\n";
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help") { PrintHelp(); std::exit(0); }
    if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
    std::string value = argv[++i];
    size_t pos = 0;
    if (arg == "--windows") {
      options.windows = std::stoi(value, &pos);
    } else if (arg == "--samples") {
      options.samples = std::stoi(value, &pos);
    } else if (arg == "--seed") {
      options.seed = static_cast<unsigned int>(std::stoul(value, &pos));
    } else if (arg == "--threshold") {
      options.threshold = std::stof(value, &pos);
    } else if (arg == "--input") {
      options.input = value;
      pos = value.size();
    } else if (arg == "--output-dir") {
      options.output_dir = value;
      pos = value.size();
    } else {
      throw std::runtime_error("Unknown argument: " + arg);
    }
    if (pos != value.size()) throw std::runtime_error("Invalid argument value: " + value);
  }
  if (options.windows < 1 || options.windows > 65536 ||
      options.samples < 64 || options.samples > 2048 ||
      (options.samples & (options.samples - 1)) != 0 ||
      !std::isfinite(options.threshold) || options.threshold < 0 ||
      options.output_dir.empty()) {
    throw std::runtime_error("Invalid window, sample, threshold, or output values; see --help");
  }
  return options;
}

void WriteReports(const std::string& directory, const ps::Dataset& data,
                  const std::vector<ps::WindowStats>& cpu_stats,
                  const ps::Result& result, double cpu_ms, float threshold) {
  fs::create_directories(directory);
  std::ofstream anomalies(directory + "/anomalies.csv");
  std::ofstream ranking(directory + "/ranking.csv");
  std::ofstream benchmark(directory + "/benchmark.csv");
  std::ofstream log(directory + "/execution_log.txt");
  if (!anomalies || !ranking || !benchmark || !log) {
    throw std::runtime_error("Failed to open output files");
  }
  anomalies << "window_id,mean,stddev,peak,high_frequency_ratio,anomaly_score,flagged,injected_anomaly\n";
  ranking << "rank,window_id,anomaly_score\n";
  double max_mean_error = 0.0, max_std_error = 0.0, max_peak_error = 0.0;
  int flagged = 0;
  for (int w = 0; w < data.windows; ++w) {
    const auto& s = result.stats[w];
    max_mean_error = std::max(max_mean_error,
                              static_cast<double>(std::fabs(s.mean - cpu_stats[w].mean)));
    max_std_error = std::max(max_std_error,
                             static_cast<double>(std::fabs(s.stddev - cpu_stats[w].stddev)));
    max_peak_error = std::max(max_peak_error,
                              static_cast<double>(std::fabs(s.peak - cpu_stats[w].peak)));
    int is_flagged = result.scores[w] >= threshold ? 1 : 0;
    flagged += is_flagged;
    anomalies << w << ',' << s.mean << ',' << s.stddev << ',' << s.peak
              << ',' << result.spectral_ratio[w] << ',' << result.scores[w]
              << ',' << is_flagged << ',' << data.injected[w] << '\n';
    int index = result.ranking[w];
    ranking << (w + 1) << ',' << index << ',' << result.scores[index] << '\n';
  }
  benchmark << "windows,samples,total_values,cpu_statistics_ms,gpu_statistics_kernel_ms,gpu_fft_ms,gpu_total_pipeline_ms,max_mean_absolute_error,max_stddev_absolute_error,max_peak_absolute_error\n";
  benchmark << data.windows << ',' << data.samples << ',' << data.counts.size()
            << ',' << cpu_ms << ',' << result.kernel_ms << ',' << result.fft_ms
            << ',' << result.pipeline_ms << ',' << max_mean_error << ','
            << max_std_error << ',' << max_peak_error << '\n';

  log << std::fixed << std::setprecision(5);
  log << "PacketSpectra GPU execution complete\n"
      << "Windows: " << data.windows << "\nSamples per window: " << data.samples
      << "\nTotal observations: " << data.counts.size()
      << "\nFlagged windows (heuristic): " << flagged
      << "\nCPU statistics (ms): " << cpu_ms
      << "\nGPU statistics kernel (ms): " << result.kernel_ms
      << "\nGPU FFT execution (ms): " << result.fft_ms
      << "\nGPU total pipeline (ms): " << result.pipeline_ms
      << "\nMaximum mean error: " << max_mean_error
      << "\nMaximum stddev error: " << max_std_error
      << "\nMaximum peak error: " << max_peak_error << '\n';
  std::cout << "PacketSpectra complete | windows=" << data.windows
            << " | samples=" << data.samples << " | flagged=" << flagged
            << " | CPU stats ms=" << cpu_ms
            << " | GPU stats kernel ms=" << result.kernel_ms
            << " | FFT ms=" << result.fft_ms
            << " | GPU total ms=" << result.pipeline_ms << '\n'
            << "Saved reports in " << directory << '\n';
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Options options = ParseOptions(argc, argv);
    ps::Dataset data = options.input.empty() ?
        ps::GenerateDataset(options.windows, options.samples, options.seed) :
        ps::ReadDataset(options.input);
    if (data.windows < 1 || data.windows > 65536 || data.samples < 64 ||
        data.samples > 2048 || (data.samples & (data.samples - 1)) != 0 ||
        data.counts.size() != static_cast<size_t>(data.windows) * data.samples) {
      throw std::runtime_error("Input dimensions exceed supported limits");
    }
    int gpu_count = 0;
    cudaError_t status = cudaGetDeviceCount(&gpu_count);
    if (status != cudaSuccess || gpu_count < 1) {
      throw std::runtime_error("No CUDA-capable NVIDIA GPU detected");
    }
    cudaDeviceProp property{};
    if (cudaGetDeviceProperties(&property, 0) != cudaSuccess) {
      throw std::runtime_error("Cannot retrieve GPU properties");
    }
    std::cout << "GPU: " << property.name << '\n';
    auto t0 = std::chrono::steady_clock::now();
    auto cpu_stats = ps::AnalyzeCpu(data);
    double cpu_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    ps::Result result = ps::AnalyzeGpu(data);
    WriteReports(options.output_dir, data, cpu_stats, result,
                 cpu_ms, options.threshold);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "PacketSpectra error: " << e.what() << '\n';
    return 1;
  }
}
