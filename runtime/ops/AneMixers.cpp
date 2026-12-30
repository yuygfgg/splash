#include "ops/AneMixers.hpp"

#include "Checked.hpp"
#include "StderrLine.hpp"
#include "ops/MoE.hpp"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <utility>

namespace splash::ops {
namespace {

using Surface = ane::Surface;
constexpr auto kHalf = Surface::Element::Float16;
constexpr uint32_t kWidth = ANE_MIXER_WIDTH, kRows = SPLASH_PREFILL_TOKEN_BUDGET;
constexpr uint32_t kWide = AneMixers::kColumns + AneMixers::kGate;
constexpr uint32_t kHidden = 2 * kWidth;
constexpr uint32_t kIntermediate = 512;
constexpr uint32_t kPanels = MOE_ANE_PANELS, kPanelRows = MOE_ANE_ROWS;
// The gate/up projection needs the most input and weight space. The down projection writes the most output.
constexpr uint32_t inputRows(bool experts) {
  return experts ? std::max(kHidden, kPanels * kWidth * kPanelRows / kRows) : kHidden;
}
constexpr uint32_t weightRows(bool experts) {
  return experts ? std::max(kWide, kPanels * 2 * kIntermediate) : kWide;
}
static_assert(kWide * kRows >= kPanels * kHidden * kPanelRows, "the output surface holds the down projection");
static_assert(kPanelRows == AneMixers::kMinimumRows && kPanels * kPanelRows % kRows == 0);
constexpr uint32_t kLeading = AneMixers::kChannels - AneMixers::kColumns;
constexpr uint32_t kWeightBytes = kLeading * kHidden * sizeof(float);
constexpr uint32_t kInputBytes = kRows * kHidden * sizeof(float);
constexpr uint32_t kOutputBytes = kRows * kLeading * sizeof(float);
// Each signal ends one command buffer. A host step adds a boundary and a buffer for concurrent GPU work.
constexpr uint32_t kHostBuffers = 2;
static_assert(kLeading && kLeading % 128 == 0 && kHidden % 128 == 0);
constexpr uint32_t kStep = AneMixers::kMinimumRows;
constexpr auto kReloadLimit = std::chrono::seconds(10);
static_assert(AneMixers::kOutputColumns % GGUF_TILE_COLUMNS == 0 && AneMixers::kOutputColumns < 2 * kWidth);
static_assert(AneMixers::kColumns <= AneMixers::kChannels && AneMixers::kColumns % GGUF_TILE_COLUMNS == 0);
static_assert(kRows % kStep == 0 && kStep % ANE_FFN_TILE == 0);

// Accelerate chooses the matrix implementation for this Mac. Keep the accumulator in fp32 through the LoRA join.
void projectLeading(const metal::MetalBuffer &x, const metal::MetalBuffer &w, const metal::MetalBuffer &y) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, kRows, kLeading, kHidden, 1.0f,
              static_cast<const float *>(x.contents()), kHidden, static_cast<const float *>(w.contents()), kHidden,
              0.0f, static_cast<float *>(y.contents()), kLeading);
}

bool takesColumns(const QuantizedSegment &s, uint32_t columns) {
  return s.outputSize == columns && s.layout == QuantizedSegment::Layout::Planes &&
         s.codes == QuantizedSegment::Codes::Whole;
}

std::string functionName(uint32_t rows, uint32_t columns, uint32_t width, uint32_t batches) {
  return "mixer" + std::to_string(rows) + "_" + std::to_string(columns) + "_" + std::to_string(width) + "_" +
         std::to_string(batches);
}

// Two matmuls split the reduction dimension. All functions use the same surface strides.
std::string function(const std::map<std::string, Surface> &inputs, const Surface &output, uint32_t rows,
                     uint32_t columns, uint32_t width, uint32_t batches) {
  const auto layout = [batches](const Surface &s, uint32_t h, uint32_t w) {
    return batches == 1 ? s : s.packed(batches * h, w);
  };
  const auto tensor = [batches](uint32_t height, uint32_t width) {
    return "tensor<fp16, [1, " + std::to_string(batches) + ", " + std::to_string(height) + ", " +
           std::to_string(width) + "]>";
  };
  std::string args, body;
  const auto input = [&](const std::string &name, uint32_t h, uint32_t w) {
    if (!args.empty()) args += ", ";
    args += layout(inputs.at(name), h, w).bufferType(h, w, batches) + " " + name;
    body += "        " + tensor(h, w) + " " + name + "_t = tensor_buffer_to_tensor<ios17>(input = " + name + ");\n";
  };
  const std::string type = tensor(columns, rows);
  for (const std::string i : {"0", "1"}) {
    input("x" + i, width, rows);
    input("w" + i, columns, width);
    body += "        " + type + " m" + i +
            " = matmul(transpose_x = bool(false), transpose_y = bool(false), "
            "x = w" +
            i + "_t, y = x" + i + "_t);\n";
  }
  body += "        " + type + " sums = add(x = m0, y = m1);\n";
  const Surface result = layout(output, columns, rows);
  body += "        " + result.bufferType(columns, rows, batches) +
          " y = tensor_to_tensor_buffer<ios17>(input = sums, "
          "interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" +
          result.strides(columns, batches) + "));\n";
  return "    func " + functionName(rows, columns, width, batches) + "<ios18>(" + args + ") {\n" + body + "    } -> (y);\n";
}

} // namespace

uint64_t AneMixers::plannedBytes(bool expertLora) noexcept {
  return kWeightBytes + kInputBytes + kOutputBytes + 2 * Surface::bytes(inputRows(expertLora), kRows, kHalf) +
         2 * Surface::bytes(weightRows(expertLora), kWidth, kHalf) + 2 * Surface::bytes(kOutputColumns, kHidden, kHalf) +
         Surface::bytes(kWide, kRows, kHalf) + alignUp(sizeof(uint32_t));
}

uint64_t AneMixers::allocatedBytes() const noexcept {
  const auto weights = [](const Weights &w) { return w.w0.buffer.allocatedBytes() + w.w1.buffer.allocatedBytes(); };
  return hostWeights_.allocatedBytes() + hostInput_.allocatedBytes() + hostOutput_.allocatedBytes() +
         x0_.buffer.allocatedBytes() + x1_.buffer.allocatedBytes() + y_.buffer.allocatedBytes() +
         weights(inputWeights_) + weights(outputWeights_) + status_.allocatedBytes();
}

AneMixers::AneMixers(metal::MetalBackend &backend, bool expertLora, std::function<bool()> interrupted)
    : backend_(backend), x0_(Surface::create(backend, inputRows(expertLora), kRows, kHalf)),
      x1_(Surface::create(backend, inputRows(expertLora), kRows, kHalf)), y_(Surface::create(backend, kWide, kRows, kHalf)),
      inputWeights_{Surface::create(backend, weightRows(expertLora), kWidth, kHalf),
                    Surface::create(backend, weightRows(expertLora), kWidth, kHalf),
                    {}},
      outputWeights_{Surface::create(backend, kOutputColumns, kHidden, kHalf),
                     Surface::create(backend, kOutputColumns, kHidden, kHalf),
                     {}},
      status_(backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "ane mixer status")),
      hostWeights_(backend.allocateBuffer(kWeightBytes, metal::BufferStorage::Shared, "mixer host weight")),
      hostInput_(backend.allocateBuffer(kInputBytes, metal::BufferStorage::Shared, "mixer host input")),
      hostOutput_(backend.allocateBuffer(kOutputBytes, metal::BufferStorage::Shared, "mixer host output")),
      input_{inputWeights_, kWidth, kLeading, kColumns}, gated_{inputWeights_, kWidth, kLeading, kWide},
      output_{outputWeights_, kHidden, kHidden - kOutputColumns, kOutputColumns},
      expertGate_{inputWeights_, kWidth, 0, 2 * kIntermediate, kPanelRows, kPanels},
      expertDown_{inputWeights_, kIntermediate / 2, 0, kHidden, kPanelRows, kPanels},
      handoff_(backend, std::chrono::seconds(2)) {
  *static_cast<uint32_t *>(status_.contents()) = 0;
  const auto inputs = [&](const Weights &w) {
    return std::map<std::string, Surface>{{"w0", w.w0}, {"w1", w.w1}, {"x0", x0_}, {"x1", x1_}};
  };
  std::vector<Matmul *> matrices{&input_, &gated_, &output_};
  if (expertLora) matrices.insert(matrices.end(), {&expertGate_, &expertDown_});
  std::string mil = "program(1.3)\n{\n";
  for (const Matmul *m : matrices) {
    const auto surfaces = inputs(m->weights);
    for (uint32_t rows = kStep; rows <= m->stride; rows += kStep)
      mil += function(surfaces, y_, rows, m->columns, m->halfWidth, m->batches);
  }
  program_ = std::make_unique<ane::Program>(mil + "}\n", std::span<const uint8_t>{},
                                            ane::Program::Limits{std::chrono::seconds(60), std::move(interrupted)});
  for (Matmul *m : matrices) {
    const auto surfaces = inputs(m->weights);
    for (uint32_t rows = kStep; rows <= m->stride; rows += kStep) {
      const uint32_t proc = program_->procedure(functionName(rows, m->columns, m->halfWidth, m->batches));
      std::vector<Surface> ordered;
      for (const std::string &name : program_->inputs(proc))
        ordered.push_back(surfaces.at(name));
      m->bindings.push_back(program_->bind(proc, ordered, y_));
    }
  }
}

bool AneMixers::supports(const Projection &p) {
  if (p.inputSize != 2 * kWidth || p.rotation || p.planeInputs() || p.blocks().segments.empty()) return false;
  return takesColumns(p.blocks().segments.front(), kChannels);
}

bool AneMixers::supports(const LinearPlan &plan) {
  const auto w = plan.workload();
  return w.rows >= kMinimumRows && w.rows <= kRows && w.epilogue == LinearEpilogue::None && plan.passes().empty() &&
         plan.configuration().tile == LinearTile::GgufPrefill && plan.input() == LinearInput::Plain;
}

void AneMixers::begin() {
  jobs_.clear();
  hostBuffers_ = 0;
  chunks_.clear();
  inputWeights_.source = {};
  outputWeights_.source = {};
}

bool AneMixers::available(size_t jobs) const {
  return chunks_.empty() && jobs_.size() + hostBuffers_ + jobs <= ane::Program::kMostInFlight && !released_ &&
         !retired();
}

bool AneMixers::canPrepare(const Projection &p, const LinearPlan &plan) const {
  return supports(p) && supports(plan) && available(1 + kHostBuffers);
}

bool AneMixers::canPipeline(const Projection &p, size_t chunks) const {
  const auto &segments = p.blocks().segments;
  return chunks >= 2 && supports(p) && segments.size() >= 2 && takesColumns(segments[1], kGate) &&
         available(chunks * (1 + kHostBuffers));
}

void AneMixers::stage(metal::CommandGraph &graph, Weights &set, const QuantizedSegment &s, uint32_t first,
                      uint32_t offset) {
  const uint32_t columns = s.outputSize - first;
  // The kernel writes vectors of four halves.
  const auto weights = [&](const Surface &w) { return w.buffer.view(offset * w.strideBytes, columns * w.strideBytes); };
  graph.add("ane_mixer_weights", {s.plane0, s.plane1Slot(), s.meta, weights(set.w0), weights(set.w1)},
            std::array<uint32_t, 2>{first, set.w0.strideBytes / 8u}, {2, columns, 1}, {s.inputSize / 8, 1, 1});
  graph.specialize({{ANE_FFN_CONSTANT_FORMAT, s.formatId}});
}

void AneMixers::prepare(metal::CommandGraph &graph, const metal::MetalBuffer &input, const Projection &p, uint32_t rows,
                        size_t groupSize) {
  const auto &segments = p.blocks().segments;
  // With three or more chunks, mixing the later inputs also covers the first gate projection.
  const bool first = chunks_.empty();
  const bool gate = !first || groupSize >= 3;
  if (rows < kMinimumRows || rows > kRows || !supports(p) ||
      (gate && (segments.size() < 2 || !takesColumns(segments[1], kGate))) ||
      (!first && !inputWeights_.source.sameView(segments.front().plane0)))
    throw std::logic_error("invalid mixer chunk or projection");
  if (!inputWeights_.source.sameView(segments.front().plane0)) {
    stage(graph, inputWeights_, segments.front(), input_.first, 0);
    inputWeights_.source = segments.front().plane0;
  }
  if (gate && (first || &chunks_.back().matrix != &gated_)) stage(graph, inputWeights_, segments[1], 0, kColumns);
  // A prepared projection overlaps the indexer or the other chunks. A synchronous projection has no such work.
  const bool host = groupSize && rows == kRows;
  if (host && (first || !chunks_.back().host)) {
    const auto &q = segments.front();
    graph.add("mixer_host_weights", {q.plane0, q.plane1Slot(), q.meta, hostWeights_}, {kHidden / 128, kLeading / 8, 1},
              {32, 8, 1});
    graph.specialize({{ANE_FFN_CONSTANT_FORMAT, q.formatId}});
  }
  chunks_.push_back({gate ? gated_ : input_, input, rows, p.outputSize, host});
  if (first) launch(graph);
}

void AneMixers::Chunk::bindPanels(metal::CommandGraph &graph) const {
  if (panels) graph.alsoBind(panels);
  else graph.alsoBind(MoeTileDescriptor{0, rows, 0});
}

void AneMixers::launch(metal::CommandGraph &graph) {
  const Chunk &chunk = chunks_.front();
  const Matmul &m = chunk.matrix;
  const uint32_t padded = ((chunk.rows + kStep - 1) / kStep) * kStep;
  params_ = {chunk.rows, m.stride, chunk.output, m.first};
  graph.add("ane_mixer_input", {chunk.input, x0_.buffer, x1_.buffer}, params_,
            {2 * m.halfWidth / ANE_FFN_TILE, padded / ANE_FFN_TILE, m.batches}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
  chunk.bindPanels(graph);
  jobs_.push_back({handoff_.next(), handoff_.next(), m.bindings.at(padded / kStep - 1)});
  graph.signal(handoff_.event(), jobs_.back().ready);
  if (chunk.host) {
    hostBuffers_ += kHostBuffers;
    graph.add("mixer_host_input", {chunk.input, hostInput_}, {kHidden / 128, kRows / 8, 1}, {32, 8, 1});
    graph.hostBeside([x = hostInput_, w = hostWeights_, y = hostOutput_] { projectLeading(x, w, y); },
                     metal::HostStepGpu::Idle, {hostOutput_});
  }
}

AneMixers::Split AneMixers::add(metal::CommandGraph &graph, const metal::MetalBuffer &input, const Projection &p,
                                const LinearPlan &plan) {
  const auto w = plan.workload();
  const auto &segments = p.blocks().segments;
  if (p.inputSize == 2 * output_.halfWidth) {
    // The next input may already be running. In that case the GPU runs this output alone.
    if (!available(1) || !supports(plan) || p.outputSize != 2 * kWidth || p.rotation || p.planeInputs() ||
        segments.size() != 1 || !takesColumns(segments.front(), p.outputSize))
      return {};
    if (!outputWeights_.source.sameView(segments.front().plane0)) {
      stage(graph, outputWeights_, segments.front(), output_.first, 0);
      outputWeights_.source = segments.front().plane0;
    }
    chunks_.push_back({output_, input, w.rows, p.outputSize});
    launch(graph);
  } else if (chunks_.empty()) {
    if (!canPrepare(p, plan)) return {};
    prepare(graph, input, p, w.rows, 0);
  }
  const Chunk &chunk = chunks_.front();
  if (!chunk.input.sameView(input) || !chunk.matrix.weights.source.sameView(segments.front().plane0) ||
      chunk.rows != w.rows || chunk.output != w.matrix.outputSize)
    throw std::logic_error("mixer projections must consume prepared chunks in order");
  return {chunk.host ? 0u : chunk.matrix.first, chunk.matrix.first + chunk.matrix.columns};
}

void AneMixers::join(metal::CommandGraph &graph, const metal::MetalBuffer &output, FloatOutput destination) {
  const Chunk &chunk = chunks_.front();
  graph.wait(handoff_.event(), jobs_.back().done);
  graph.add(destination == FloatOutput::Float32 ? "ane_mixer_join_f32" : "ane_mixer_join_bf16",
            {y_.buffer, output, status_}, params_,
            {chunk.matrix.columns / ANE_FFN_TILE, (params_.rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE,
             chunk.matrix.batches},
            {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
  chunk.bindPanels(graph);
  if (chunk.host)
    graph.add(destination == FloatOutput::Float32 ? "mixer_host_store_f32" : "mixer_host_store_bf16",
              {hostOutput_, output}, params_.output, {kLeading / 128, kRows / 8, 1}, {32, 8, 1});
  chunks_.pop_front();
  if (!chunks_.empty()) launch(graph);
}

bool AneMixers::canShare(const BlockMoeWeights &weights, const MoePlan &plan, size_t runs) const {
  const auto shape = plan.shape();
  return plan.rows() == kRows && shape.expertLora && weights.lora && !expertGate_.bindings.empty() &&
         shape.sharedSlices == 1 && shape.hiddenSize == kHidden && shape.expertIntermediateSize == kIntermediate && available(2 * runs) &&
         takesColumns(weights.gate.shared, kIntermediate) && takesColumns(weights.up.shared, kIntermediate) &&
         takesColumns(weights.down.shared, kHidden);
}

void AneMixers::projectExperts(metal::CommandGraph &graph, const MoeScratch &scratch,
                                const BlockMoeWeights &weights, const metal::MetalBuffer &slots,
                                uint32_t experts, ExpertPass pass) {
  inputWeights_.source = {};
  const auto stage = [&](const BlockExpertProjection &p, uint32_t z) {
    const auto &w = p.shared;
    const auto pack = [&](uint32_t first, uint32_t count, uint32_t format) {
      graph.add("ane_expert_weights",
                {scratch.expertSlots, slots, weights.expertScales, w.plane0, w.plane1Slot(), w.meta,
                 inputWeights_.w0.buffer, inputWeights_.w1.buffer},
                MoeAneWeightParams{weights.chunks.floorSlots(), weights.chunks.chunkSlots(), experts, z, first},
                {w.inputSize / 128, w.outputSize / 8, count}, {32, 8, 1});
      graph.specialize({{ANE_FFN_CONSTANT_FORMAT, format}});
      graph.addresses(weights.chunks.planes());
    };
    pack(0, MOE_ANE_ROUTED_PANELS, p.routed.formatId);
    pack(MOE_ANE_ROUTED_PANELS, MOE_ANE_SHARED_PANELS, w.formatId);
  };
  if (pass == ExpertPass::GateUp) {
    stage(weights.gate, 0);
    stage(weights.up, 1);
    chunks_.push_back({expertGate_, scratch.groupedInput, kPanelRows, expertGate_.columns, false, scratch.expertSlots});
  } else {
    stage(weights.down, 2);
    chunks_.push_back({expertDown_, scratch.expertIntermediate, kPanelRows, expertDown_.columns, false,
                       scratch.expertSlots});
  }
  launch(graph);
}

metal::CommandTicket AneMixers::commit(const metal::CommandGraph &graph, metal::CommandCompletion completion) {
  if (!chunks_.empty()) throw std::logic_error("a prepared mixer chunk did not run");
  auto ticket = backend_.submitCommandAsync(graph.command(), std::move(completion));
  for (const Job &job : jobs_)
    handoff_.queue(job.ready, job.done,
                   [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
                     program_->enqueue(job.binding, event, wait, signal, std::move(report));
                   });
  return ticket;
}

bool AneMixers::finish() {
  if (jobs_.empty()) return true;
  const auto ran = handoff_.finish();
  if (ran && *static_cast<uint32_t *>(status_.contents())) handoff_.retire("non-finite mixer output");
  if (!ran || retired()) {
    logWarning("Neural Engine mixer split stopped (", reason(), "). Repeating the command on the GPU.");
    return false;
  }
  ++served_.commands;
  served_.evaluations += jobs_.size();
  served_.milliseconds += std::chrono::duration<double, std::milli>(ran->total).count();
  return true;
}

bool AneMixers::release() {
  if (released_ || !handoff_.idle()) return false;
  try {
    program_->unload({kReloadLimit, {}});
    released_ = true;
    return true;
  } catch (const std::exception &error) {
    handoff_.retire(error.what());
    return false;
  }
}

void AneMixers::restore() noexcept {
  if (!released_ || retired()) return;
  try {
    program_->load({kReloadLimit, {}});
    released_ = false;
  } catch (const std::exception &error) {
    handoff_.retire(error.what());
    logWarning("Neural Engine mixer split stopped on reload (", reason(), ").");
  }
}

} // namespace splash::ops
