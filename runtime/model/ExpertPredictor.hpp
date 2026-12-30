#pragma once

#include "metal/MetalBackend.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>

namespace splash::model {

// Qwen4-35B-A3B's optional Q4PR0002 predictor. It only selects reads.
// The GPU router still chooses all executed experts, including when a prediction is wrong.
class ExpertPredictor final {
public:
  static constexpr uint32_t kInputs = 2048, kExperts = 256, kLayers = 40, kRows = 16;

  [[nodiscard]] static uint64_t requiredBytes(const std::filesystem::path &path);
  ExpertPredictor(metal::MetalBackend &backend, const std::filesystem::path &path);
  ExpertPredictor(const ExpertPredictor &) = delete;
  ExpertPredictor &operator=(const ExpertPredictor &) = delete;
  [[nodiscard]] uint64_t bytes() const noexcept { return storage_.allocatedBytes(); }

  // The input covers only the active BF16 rows of this decode step. One call at a time.
  using Picks = std::array<uint32_t, 2>;
  [[nodiscard]] Picks predict(uint32_t layer, std::span<const uint16_t> input,
                              std::span<const uint32_t> nextSlots) noexcept;

private:
  struct Projection {
    const _Float16 *weights;
    const float *bias;
  };
  struct Layer {
    Projection down, next, following;
  };
  metal::MetalBuffer storage_;
  uint32_t rank_;
  std::array<Layer, kLayers - 1> layers_{};
  _Float16 *inputs_;
  float *products_;
  std::array<float, kExperts> previous_{};
  uint32_t previousLayer_ = kLayers;
};

} // namespace splash::model
