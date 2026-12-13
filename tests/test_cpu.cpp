#include "packetspectra.h"
#include <cassert>
#include <cmath>
#include <iostream>

int main() {
  auto dataset = packetspectra::GenerateDataset(20, 256, 42);
  assert(dataset.windows == 20);
  assert(dataset.samples == 256);
  assert(dataset.counts.size() == 5120);
  assert(dataset.injected.at(7) == 1);
  assert(dataset.injected.at(0) == 0);
  auto stats = packetspectra::AnalyzeCpu(dataset);
  assert(stats.size() == 20);
  for (const auto& stat : stats) {
    assert(std::isfinite(stat.mean));
    assert(stat.stddev >= 0.0f);
    assert(stat.peak >= stat.mean);
  }
  std::cout << "PASS: CPU dataset/statistics tests\n";
}
