#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/abi/AneFfn.h"
#include "ops/Linear.hpp"

#include <deque>
#include <functional>
#include <memory>
#include <vector>

namespace splash::ops {

struct BlockMoeWeights;
struct MoeScratch;
class MoePlan;

// Split mixer projections by output column. The GPU applies LoRA after all columns arrive.
// A pipelined input takes priority over the preceding chunk's output so that no two jobs need the surfaces at once.
class AneMixers final {
public:
  static constexpr uint32_t kChannels = 8192, kColumns = 6144, kMinimumRows = 512;
  static constexpr uint32_t kGate = 4096, kOutputColumns = 1024;
  static constexpr double kShare = double(kColumns) / kChannels;

  AneMixers(metal::MetalBackend &backend, bool expertLora, std::function<bool()> interrupted);
  [[nodiscard]] static bool supports(const Projection &projection);
  [[nodiscard]] static uint64_t plannedBytes(bool expertLora) noexcept;
  [[nodiscard]] uint64_t allocatedBytes() const noexcept;

  bool release();
  void restore() noexcept;
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  [[nodiscard]] std::string reason() const { return handoff_.reason(); }
  struct Served final {
    uint64_t commands = 0, evaluations = 0;
    double milliseconds = 0;
  };
  [[nodiscard]] const Served &served() const noexcept { return served_; }

  // Only a graph that will be submitted gets a split. Discard jobs left by an abandoned graph.
  void begin();
  // Prepare the chunks of one layer in order. The first starts at once. Each join starts the next chunk.
  [[nodiscard]] static bool supports(const LinearPlan &plan);
  [[nodiscard]] bool canPrepare(const Projection &p, const LinearPlan &plan) const;
  [[nodiscard]] bool canPipeline(const Projection &p, size_t chunks) const;
  void prepare(metal::CommandGraph &graph, const metal::MetalBuffer &input, const Projection &p, uint32_t rows,
               size_t groupSize = 1);
  // The ANE takes a suffix of the first segment, then optionally the whole gate segment.
  struct Split final {
    uint32_t first = 0, end = 0;
    explicit operator bool() const noexcept { return end != 0; }
    [[nodiscard]] uint32_t gpuColumns(const QuantizedSegment &s) const noexcept {
      if (s.columnOffset >= end) return s.outputSize;
      return s.columnOffset < first ? first - s.columnOffset : 0;
    }
  };
  [[nodiscard]] Split add(metal::CommandGraph &graph, const metal::MetalBuffer &input, const Projection &projection,
                          const LinearPlan &plan);
  void join(metal::CommandGraph &graph, const metal::MetalBuffer &output, FloatOutput destination);
  // The shared expert and the routed experts that fill the most rows per panel run together.
  [[nodiscard]] bool canShare(const BlockMoeWeights &weights, const MoePlan &plan, size_t runs) const;
  enum class ExpertPass { GateUp, Down };
  void projectExperts(metal::CommandGraph &graph, const MoeScratch &scratch, const BlockMoeWeights &weights,
                      const metal::MetalBuffer &slots, uint32_t experts, ExpertPass pass);
  [[nodiscard]] metal::CommandTicket commit(const metal::CommandGraph &graph, metal::CommandCompletion completion);
  [[nodiscard]] bool finish();

private:
  // The expert batch reuses the mixer's activation and input weight surfaces.
  struct Weights final {
    ane::Surface w0, w1;
    metal::MetalBuffer source;
  };
  struct Matmul final {
    Weights &weights;
    uint32_t halfWidth, first, columns, stride = SPLASH_PREFILL_TOKEN_BUDGET, batches = 1;
    std::vector<ane::Program::Binding> bindings{};
  };
  struct Chunk final {
    const Matmul &matrix;
    metal::MetalBuffer input;
    uint32_t rows, output;
    bool host = false;
    metal::MetalBuffer panels{};

    void bindPanels(metal::CommandGraph &graph) const;
  };
  [[nodiscard]] bool available(size_t jobs) const;
  void launch(metal::CommandGraph &graph);
  void stage(metal::CommandGraph &graph, Weights &weights, const QuantizedSegment &segment, uint32_t first,
             uint32_t offset);
  struct Job final {
    uint64_t ready, done;
    ane::Program::Binding binding;
  };
  metal::MetalBackend &backend_;
  ane::Surface x0_, x1_, y_;
  Weights inputWeights_, outputWeights_;
  metal::MetalBuffer status_;
  metal::MetalBuffer hostWeights_, hostInput_, hostOutput_;
  std::unique_ptr<ane::Program> program_;
  Matmul input_, gated_, output_, expertGate_, expertDown_;
  std::deque<Chunk> chunks_;
  ane::Handoff handoff_;
  std::vector<Job> jobs_;
  size_t hostBuffers_ = 0;
  AneMixerParams params_{};
  Served served_;
  bool released_ = false;
};

} // namespace splash::ops
