#include "model/ExpertPredictor.hpp"
#include "Checked.hpp"
#include "model/SlotIndex.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace splash::model {
namespace {

using Half = _Float16;
constexpr uint32_t kTile = 32;
constexpr uint32_t kHorizon = 5;
constexpr uint32_t kInputs = ExpertPredictor::kInputs;
constexpr uint32_t kExperts = ExpertPredictor::kExperts;
constexpr uint32_t kTransitions = ExpertPredictor::kLayers - 1;

// On disk each group of 32 consecutive inputs uses a half scale and 32 signed Q8_0 codes.
struct Group {
  Half scale;
  int8_t codes[kTile];
};
static_assert(sizeof(Group) == 34);
constexpr uint64_t packedBytes(uint32_t outputs, uint32_t inputs) {
  return outputs * (inputs * sizeof(Half) + sizeof(float));
}
constexpr uint64_t fileBytes(uint32_t outputs, uint32_t inputs) {
  return outputs * (inputs / kTile * sizeof(Group) + sizeof(float));
}

uint32_t readRank(std::ifstream &file, const std::filesystem::path &path) {
  file.open(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot open expert predictor: " + path.string());
  const auto length = file.tellg();
  if (length < std::streamoff(32)) throw std::invalid_argument("truncated expert predictor header");
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.seekg(0);
  char magic[8];
  uint32_t header[6];
  file.read(magic, sizeof(magic));
  file.read(reinterpret_cast<char *>(header), sizeof(header));
  const auto [layers, inputs, experts, rank, horizon, reserved] = header;
  if (std::string_view(magic, 8) != "Q4PR0002" || layers != kTransitions || inputs != kInputs || experts != kExperts ||
      (rank != 128 && rank != 256) || horizon != kHorizon || reserved)
    throw std::invalid_argument("expected a Q4PR0002 Qwen4-35B-A3B expert predictor of rank 128 or 256");
  const uint64_t heads = horizon * layers - horizon * (horizon - 1) / 2;
  const uint64_t expected = sizeof(magic) + sizeof(header) + layers * (sizeof(uint32_t) + fileBytes(rank, inputs)) +
                            heads * fileBytes(experts, rank);
  if (length != std::streamoff(expected)) throw std::invalid_argument("invalid expert predictor file length");
  return rank;
}

// Keep only the two heads that score the same block one step apart, plus one tile of scratch.
uint64_t storageBytes(uint32_t rank) {
  return alignUp(kTransitions * packedBytes(rank, kInputs) + (2 * kTransitions - 1) * packedBytes(kExperts, rank) +
                 kTile * (kInputs * sizeof(Half) + kExperts * sizeof(float)));
}

// Transpose the weights once at load. Each AMX Y load then reads 32 output channels at one input.
Half *readMatrix(std::ifstream &file, uint32_t outputs, uint32_t inputs, Half *dst) {
  std::array<Group, kInputs / kTile> row;
  for (uint32_t i = 0; i < outputs; ++i) {
    file.read(reinterpret_cast<char *>(row.data()), inputs / kTile * sizeof(Group));
    Half *column = dst + (i / kTile) * inputs * kTile + i % kTile;
    for (uint32_t k = 0; k < inputs; ++k) {
      const Group &group = row[k / kTile];
      const Half w = group.scale * Half(group.codes[k % kTile]);
      if (!std::isfinite(float(w))) throw std::runtime_error("non-finite expert predictor weight");
      column[k * kTile] = w;
    }
  }
  auto *bias = reinterpret_cast<float *>(dst + outputs * inputs);
  file.read(reinterpret_cast<char *>(bias), outputs * sizeof(float));
  for (uint32_t i = 0; i < outputs; ++i)
    if (!std::isfinite(bias[i])) throw std::runtime_error("non-finite expert predictor bias");
  return reinterpret_cast<Half *>(bias + outputs);
}

// AMX matrix mode, FP16 inputs and FP32 accumulators. The instruction encodes the
// operand register in its low five bits. Use x0 for all operands.
template <unsigned Op> inline __attribute__((always_inline)) void amx(uint64_t operand) {
  register uint64_t arg asm("x0") = operand;
  asm volatile(".long %c0" : : "i"(0x201000 + (Op << 5)), "r"(arg) : "memory");
}

void project(const Half *x, const Half *weights, float *y, uint32_t inputs, uint32_t outputs) {
  constexpr uint64_t pair = 1ull << 62;
  constexpr unsigned loadX = 0, loadY = 1, storeZ = 5, fma16 = 15;
  constexpr uint64_t widen = 1ull << 62, clearZ = 1ull << 27;
  // Each 32x32 product uses eight registers per input and 64 registers of Z.
  // Enter and leave AMX on the reader that executes this projection.
  asm volatile("nop\nnop\nnop\n.long 0x201220" ::: "memory");
  for (uint32_t n = 0; n < outputs; n += kTile) {
    for (uint32_t k = 0; k < inputs; k += 8) {
#pragma unroll
      for (uint32_t j = 0; j < 8; j += 2) {
        const uint64_t reg = pair | (uint64_t{j} << 56);
        amx<loadX>(reg | uintptr_t(x + (k + j) * kTile));
        amx<loadY>(reg | uintptr_t(weights + n * inputs + (k + j) * kTile));
      }
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j) {
        const uint64_t offset = j * 64;
        const uint64_t clear = k + j == 0 ? clearZ : 0;
        amx<fma16>(widen | clear | (offset << 10) | offset);
      }
    }
#pragma unroll
    for (uint32_t r = 0; r < kTile; ++r)
      amx<storeZ>(pair | (uint64_t{2 * r} << 56) | uintptr_t(y + (n + r) * kTile));
  }
  asm volatile("nop\nnop\nnop\n.long 0x201221" ::: "memory");
}

} // namespace

uint64_t ExpertPredictor::requiredBytes(const std::filesystem::path &path) {
  std::ifstream file;
  return storageBytes(readRank(file, path));
}

ExpertPredictor::ExpertPredictor(metal::MetalBackend &backend, const std::filesystem::path &path) {
  if (!backend.capabilities().isApple7Or8())
    throw std::invalid_argument("the expert predictor requires an M1 or M2");
  std::ifstream file;
  rank_ = readRank(file, path);
  storage_ = backend.allocateBuffer(storageBytes(rank_), metal::BufferStorage::Shared, "experts/predictor");
  auto *dest = static_cast<Half *>(storage_.contents());
  const auto read = [&](uint32_t n, uint32_t k) {
    Half *start = dest;
    dest = readMatrix(file, n, k, start);
    return Projection{start, reinterpret_cast<const float *>(start + n * k)};
  };
  for (uint32_t i = 0; i < kTransitions; ++i) {
    uint32_t count;
    file.read(reinterpret_cast<char *>(&count), sizeof(count));
    if (count != std::min(kHorizon, kTransitions - i)) throw std::invalid_argument("invalid expert predictor head count");
    Layer &layer = layers_[i];
    layer.down = read(rank_, kInputs);
    layer.next = read(kExperts, rank_);
    if (count > 1) layer.following = read(kExperts, rank_);
    if (count > 2) file.seekg((count - 2) * fileBytes(kExperts, rank_), std::ios::cur);
  }
  inputs_ = dest;
  products_ = reinterpret_cast<float *>(dest + kInputs * kTile);
  std::fill_n(inputs_, kInputs * kTile, Half(0));
}

ExpertPredictor::Picks ExpertPredictor::predict(uint32_t layer, std::span<const uint16_t> input,
                                                std::span<const uint32_t> nextSlots) noexcept {
  if (layer >= layers_.size() || nextSlots.size() != kExperts || input.empty() || input.size() % kInputs ||
      input.size() > kInputs * kRows) return {kNoSlot, kNoSlot};
  const uint32_t rows = input.size() / kInputs;
  const Layer &net = layers_[layer];
  // AMX places the even X lanes in the first 16 columns of the widened result.
  for (uint32_t k = 0; k < kInputs; ++k)
    for (uint32_t r = 0; r < rows; ++r)
      inputs_[k * kTile + 2 * r] = Half(std::bit_cast<float>(uint32_t{input[r * kInputs + k]} << 16));
  project(inputs_, net.down.weights, products_, kInputs, rank_);
  for (uint32_t k = 0; k < rank_; ++k)
    for (uint32_t r = 0; r < rows; ++r) {
      const float z = products_[k * kTile + r] + net.down.bias[k];
      inputs_[k * kTile + 2 * r] = Half(z / (1.0f + std::exp(-z)));
    }
  // Score the union of the live rows. A candidate that is present needs no read.
  const auto use = [&](const Projection &head, uint32_t e) {
    float unused = 1.0f;
    for (uint32_t r = 0; r < rows; ++r)
      unused /= 1.0f + std::exp(products_[e * kTile + r] + head.bias[e]);
    return 1.0f - unused;
  };
  project(inputs_, net.next.weights, products_, rank_, kExperts);
  const bool combine = previousLayer_ + 1 == layer;
  Picks picks{kNoSlot, kNoSlot};
  // Give the older prediction half the weight. The second read competes with the
  // first on the SSD, so admit it only at a higher combined score.
  float first = 0.70f, second = 0.96f;
  for (uint32_t e = 0; e < kExperts; ++e) {
    if (nextSlots[e] != kNoSlot) continue;
    const float score = use(net.next, e) + (combine ? 0.5f * previous_[e] : 0.0f);
    if (score > first) {
      if (first > second) {
        second = first;
        picks[1] = picks[0];
      }
      first = score;
      picks[0] = e;
    } else if (score > second) {
      second = score;
      picks[1] = e;
    }
  }
  if (net.following.weights) {
    project(inputs_, net.following.weights, products_, rank_, kExperts);
    for (uint32_t e = 0; e < kExperts; ++e) previous_[e] = use(net.following, e);
  }
  previousLayer_ = layer;
  return picks;
}

} // namespace splash::model
