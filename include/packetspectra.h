#ifndef PACKETSPECTRA_H_
#define PACKETSPECTRA_H_
#include <string>
#include <vector>
namespace packetspectra {
struct WindowStats { float mean = 0; float stddev = 0; float peak = 0; };
struct Dataset {
  int windows = 0;
  int samples = 0;
  std::vector<float> counts;
  std::vector<int> injected;
};
struct Result {
  std::vector<WindowStats> stats;
  std::vector<float> spectral_ratio;
  std::vector<float> scores;
  std::vector<int> ranking;
  double kernel_ms = 0;
  double fft_ms = 0;
  double pipeline_ms = 0;
};
Dataset GenerateDataset(int windows, int samples, unsigned int seed);
Dataset ReadDataset(const std::string& path);
std::vector<WindowStats> AnalyzeCpu(const Dataset& dataset);
Result AnalyzeGpu(const Dataset& dataset);
}  // namespace packetspectra
#endif  // PACKETSPECTRA_H_
