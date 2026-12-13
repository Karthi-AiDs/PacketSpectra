#include "packetspectra.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace packetspectra {

Dataset GenerateDataset(int windows, int samples, unsigned int seed) {
  Dataset data;
  data.windows = windows;
  data.samples = samples;
  data.injected.resize(windows);
  data.counts.reserve(static_cast<size_t>(windows) * samples);
  std::mt19937 rng(seed);
  std::normal_distribution<float> noise(0.0f, 5.0f);
  constexpr float kPi = 3.14159265358979323846f;
  for (int w = 0; w < windows; ++w) {
    const bool anomaly = (w % 17 == 7);
    data.injected[w] = anomaly ? 1 : 0;
    for (int i = 0; i < samples; ++i) {
      float count = 100.0f + noise(rng);
      if (anomaly) {
        count += 28.0f * std::sin(2.0f * kPi * i / 4.0f);
        if (i == samples / 2) count += 135.0f;
      }
      data.counts.push_back(std::max(0.0f, count));
    }
  }
  return data;
}

Dataset ReadDataset(const std::string& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot open input: " + path);
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("Empty CSV input");
  }
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "window_id,sample_index,packet_count") {
    throw std::runtime_error("Expected CSV header: window_id,sample_index,packet_count");
  }
  Dataset data;
  int expected_window = 0;
  int expected_sample = 0;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::istringstream parser(line);
    std::string wstr, istr, vstr, extra;
    if (!std::getline(parser, wstr, ',') ||
        !std::getline(parser, istr, ',') ||
        !std::getline(parser, vstr, ',') || std::getline(parser, extra, ',')) {
      throw std::runtime_error("Malformed CSV row");
    }
    size_t pos = 0;
    int w = std::stoi(wstr, &pos);
    if (pos != wstr.size()) throw std::runtime_error("Bad window id");
    int i = std::stoi(istr, &pos);
    if (pos != istr.size()) throw std::runtime_error("Bad sample index");
    float count = std::stof(vstr, &pos);
    if (pos != vstr.size() || !std::isfinite(count) || count < 0) {
      throw std::runtime_error("Invalid packet count");
    }
    if (w != expected_window || i != expected_sample) {
      throw std::runtime_error("CSV must have sequential windows and sample indices");
    }
    data.counts.push_back(count);
    ++expected_sample;
    if (data.samples != 0 && expected_sample == data.samples) {
      expected_sample = 0;
      ++expected_window;
    } else if (data.samples == 0) {
      // Infer the first window length when the next row starts.
      const std::streampos current = input.tellg();
      std::string next;
      if (std::getline(input, next)) {
        input.clear();
        input.seekg(current);
        if (next.rfind("1,0,", 0) == 0) {
          data.samples = expected_sample;
          expected_sample = 0;
          expected_window = 1;
        }
      } else {
        input.clear();
        if (data.samples == 0) {
          data.samples = expected_sample;
          expected_sample = 0;
          expected_window = 1;
        }
      }
    }
  }
  if (data.samples == 0 || expected_sample != 0 ||
      data.counts.size() % data.samples != 0) {
    throw std::runtime_error("Incomplete or empty CSV");
  }
  data.windows = static_cast<int>(data.counts.size() / data.samples);
  data.injected.assign(data.windows, -1);  // Unknown for user-supplied data.
  return data;
}

std::vector<WindowStats> AnalyzeCpu(const Dataset& data) {
  std::vector<WindowStats> result(data.windows);
  for (int w = 0; w < data.windows; ++w) {
    double sum = 0.0;
    double squared_sum = 0.0;
    float peak = 0.0f;
    for (int i = 0; i < data.samples; ++i) {
      float x = data.counts[static_cast<size_t>(w) * data.samples + i];
      sum += x;
      squared_sum += static_cast<double>(x) * x;
      peak = std::max(peak, x);
    }
    double mean = sum / data.samples;
    double variance = std::max(0.0, squared_sum / data.samples - mean * mean);
    result[w] = {static_cast<float>(mean),
                 static_cast<float>(std::sqrt(variance)), peak};
  }
  return result;
}

}  // namespace packetspectra
