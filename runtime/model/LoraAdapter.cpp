#include "model/LoraAdapter.hpp"

#include "Bfloat16.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/Lora.h"
#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace splash::model {
namespace {

// In the order of an attention's packed input: q, its gates where they are a module, k, v.
enum class Module : uint32_t { Query, AttentionGate, Key, Value, AttentionOutput, Gate, Up, Down, GdnQkv, GdnZ,
                               GdnOut, SharedGate, SharedUp, SharedDown, GdnBeta, GdnAlpha,
                               GdnQuery, GdnKey, GdnValue, ExpertGate, ExpertUp, ExpertDown, LmHead };
constexpr std::string_view kModuleNames[] = {"self_attn.q_proj",       "self_attn.gate_proj",     "self_attn.k_proj",
                                             "self_attn.v_proj",       "self_attn.o_proj",        "mlp.gate_proj",
                                             "mlp.up_proj",            "mlp.down_proj",
                                             "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                                             "linear_attn.out_proj",   "mlp.shared_expert.gate_proj",
                                             "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
                                             "linear_attn.in_proj_b",  "linear_attn.in_proj_a",
                                             "linear_attn.in_proj_q", "linear_attn.in_proj_k", "linear_attn.in_proj_v",
                                             "mlp.experts.w1", "mlp.experts.w3", "mlp.experts.w2"};
constexpr uint32_t kModuleCount = sizeof(kModuleNames) / sizeof(kModuleNames[0]);
static_assert(kModuleCount == uint32_t(Module::LmHead));
constexpr std::string_view kA = ".lora_A.weight", kB = ".lora_B.weight";
// PEFT saves a module of the model's name "<name>" as "base_model.model.<name>".
constexpr std::string_view kPeftPrefix = "base_model.model.";
constexpr uint64_t kAlignment = 64;

bool routed(Module module) {
  return module == Module::ExpertGate || module == Module::ExpertUp || module == Module::ExpertDown;
}

struct ModuleTensors final {
  std::string name;
  const SourceTensor *a = nullptr, *b = nullptr;
  uint32_t rank = 0;
  float scale = 0.0f;
};
// By layer and module.
using Modules = std::map<std::pair<uint32_t, Module>, ModuleTensors>;

// Whole steps of the staged tile; the rows past the adapter's own are zeros.
constexpr uint32_t paddedRank(uint32_t rank) {
  return (rank + GGUF_STAGED_STEP - 1) / GGUF_STAGED_STEP * GGUF_STAGED_STEP;
}
uint64_t aligned(uint64_t bytes) { return (bytes + kAlignment - 1) / kAlignment * kAlignment; }

std::string_view moduleName(Module module) {
  const uint32_t index = static_cast<uint32_t>(module);
  return kModuleCount > index ? kModuleNames[index] : "lm_head";
}

// A dense view of a shared expert's segment, to attach its update to.
ops::Projection sharedProjection(const ops::QuantizedSegment &segment) {
  return ops::Projection(segment.outputSize, segment.inputSize, ops::BlockWeights{{segment}});
}

// PEFT's get_pattern_key, re.match(r"(.*\.)?(key)$", name): a '.' of the key matches any character.
bool patternMatches(std::string_view key, std::string_view name) {
  if (key.size() > name.size()) return false;
  const size_t at = name.size() - key.size();
  if (at && name[at - 1] != '.') return false;
  for (size_t i = 0; i < key.size(); ++i)
    if (key[i] != '.' && key[i] != name[at + i]) return false;
  return true;
}

// Keys that match with different values refuse the adapter: PEFT takes the first in the file's
// order, which the config's dictionary does not keep.
template <class Value>
std::optional<Value> patternValue(const std::map<std::string, Value> &pattern, const std::string &name,
                                  std::string_view what) {
  std::optional<Value> result;
  std::string first;
  for (const auto &[key, value] : pattern) {
    if (!patternMatches(key, name)) continue;
    if (result && *result != value)
      throw WeightStoreError("LoRA adapter's " + std::string(what) + " keys " + first + " and " + key +
                             " both match " + name + " with different values");
    if (!result) first = key;
    result = value;
  }
  return result;
}

std::string appliedModules() {
  std::string text = "lm_head, model.unembed_tokens";
  for (const std::string_view module : kModuleNames) text += ", " + std::string(module);
  return text;
}

// Names as a refusal lists them: a decoder layer's once, its layer as N, A and B as one.
std::string strayNames(const std::vector<std::string> &names) {
  std::map<std::string, std::vector<uint32_t>> grouped;
  for (std::string name : names) {
    for (const std::string_view side : {".lora_A.", ".lora_B."})
      if (const size_t at = name.find(side); at != std::string::npos) name.replace(at, side.size(), ".lora_A|B.");
    const size_t layers = name.rfind("layers.");
    uint32_t layer = 0;
    const char *digits = layers == std::string::npos ? nullptr : name.data() + layers + 7;
    const auto parsed = digits ? std::from_chars(digits, name.data() + name.size(), layer)
                               : std::from_chars_result{nullptr, std::errc::invalid_argument};
    if (digits && (layers == 0 || std::string_view(name).substr(0, layers).ends_with("model.")) &&
        parsed.ec == std::errc{} && parsed.ptr != digits && *parsed.ptr == '.') {
      std::vector<uint32_t> &of = grouped[name.substr(0, layers + 7) + "N" + std::string(parsed.ptr)];
      if (std::find(of.begin(), of.end(), layer) == of.end()) of.push_back(layer);
    } else {
      grouped.try_emplace(name);
    }
  }
  std::string text;
  for (auto &[name, layers] : grouped) {
    text += (text.empty() ? "" : ", ") + name;
    if (layers.empty()) continue;
    std::sort(layers.begin(), layers.end());
    text += " (layers ";
    for (size_t i = 0; i < layers.size();) {
      size_t j = i;
      while (j + 1 < layers.size() && layers[j + 1] == layers[j] + 1) ++j;
      text += (i ? " " : "") + std::to_string(layers[i]) + (j > i ? "-" + std::to_string(layers[j]) : "");
      i = j + 1;
    }
    text += ")";
  }
  return text;
}

Modules indexModules(const SafetensorsCheckpoint &checkpoint, const LoraAdapterLayout &layout) {
  Modules modules;
  std::vector<std::string> strays;
  for (const std::string &text : checkpoint.names("")) {
    const std::string_view name = text;
    const bool isA = name.ends_with(kA);
    if (!isA && !name.ends_with(kB)) {
      strays.push_back(text);
      continue;
    }
    const std::string_view stem = name.substr(0, name.size() - kA.size());
    // Complete decoder paths only: a vision tower's or a prediction head's modules must not match.
    const std::string peftName(stem.starts_with(kPeftPrefix) ? stem.substr(kPeftPrefix.size()) : stem);
    const bool lmHead = peftName == "lm_head" || peftName == "model.unembed_tokens";
    std::string_view path = peftName;
    if (path.starts_with("model.language_model.")) path.remove_prefix(sizeof("model.language_model.") - 1);
    else if (path.starts_with("model.")) path.remove_prefix(sizeof("model.") - 1);
    const size_t dot = path.starts_with("layers.") ? path.find('.', 7) : std::string_view::npos;
    uint32_t layer = 0;
    Module module = Module::LmHead;
    bool named = lmHead;
    if (!lmHead && dot != std::string_view::npos) {
      const auto found = std::find(std::begin(kModuleNames), std::end(kModuleNames), path.substr(dot + 1));
      const auto parsed = std::from_chars(path.data() + 7, path.data() + dot, layer);
      if (found != std::end(kModuleNames) && parsed.ec == std::errc{} && parsed.ptr == path.data() + dot) {
        module = static_cast<Module>(found - kModuleNames);
        named = true;
      }
    }
    if (!named) {
      strays.push_back(text);
      continue;
    }
    // PEFT matches its patterns against the model's own name, without its prefix.
    const uint32_t rank = patternValue(layout.rankPattern, peftName, "rank_pattern").value_or(layout.rank);
    const std::optional<double> alpha = patternValue(layout.alphaPattern, peftName, "alpha_pattern");
    const float scale = rank == layout.rank && !alpha
                            ? layout.scale
                            : static_cast<float>(alpha.value_or(layout.alpha) /
                                                 (layout.rsLora ? std::sqrt(double(rank)) : double(rank)));
    if (!std::isfinite(scale) || scale <= 0.0f)
      throw WeightStoreError("LoRA adapter module's scale is not a positive finite float: " + std::string(name));
    const SourceTensor &tensor = checkpoint.require(name);
    const size_t dimensions = routed(module) ? 3 : 2;
    if (tensor.shape.size() != dimensions || tensor.shape[dimensions - (isA ? 2 : 1)] != rank ||
        (tensor.dtype != "F32" && tensor.dtype != "F16" && tensor.dtype != "BF16"))
      throw WeightStoreError("LoRA adapter tensor is not a float matrix of its module's rank " + std::to_string(rank) +
                             ": " + std::string(name));
    ModuleTensors &tensors = modules[{layer, module}];
    const SourceTensor *&slot = isA ? tensors.a : tensors.b;
    if (slot)
      throw WeightStoreError("LoRA adapter holds duplicate " + std::string(isA ? "A" : "B") + " tensor for layer " +
                             std::to_string(layer) + " " + std::string(moduleName(module)));
    // Both tensors must match the same PEFT name, hence the same rank and alpha patterns.
    if (!tensors.name.empty() && tensors.name != peftName)
      throw WeightStoreError("LoRA adapter A and B name different modules: " + tensors.name + " and " + peftName);
    tensors.name = peftName;
    slot = &tensor;
    tensors.rank = rank;
    tensors.scale = scale;
  }
  if (!strays.empty())
    throw WeightStoreError("LoRA adapter holds " + std::to_string(strays.size()) +
                           " tensors that are no A or B of a module Splash applies (" + appliedModules() +
                           ", each of a decoder layer but lm_head): " + strayNames(strays));
  for (const auto &[key, tensors] : modules)
    if (!tensors.a || !tensors.b)
      throw WeightStoreError("LoRA adapter module has no " + std::string(tensors.a ? "B" : "A") + ": layer " +
                             std::to_string(key.first) + " " +
                             std::string(moduleName(key.second)));
  if (modules.empty()) throw WeightStoreError("LoRA adapter holds no modules");
  return modules;
}

bool sharedModule(Module module) {
  return module == Module::SharedGate || module == Module::SharedUp || module == Module::SharedDown;
}

enum class Target : uint32_t { AttentionInput, AttentionOutput, Gate, Up, Down, GdnInput, GdnOutput, SharedGate,
                               SharedUp, SharedDown, Head };
// The update's slot, in the order of the projection's rows. Modules of one slot lie one after
// another in it, by rows and by rank, in the modules' order.
struct Place final {
  Target target;
  size_t slot = 0;
  LoraSegment LoraTargetShapes::Layer::*shape = nullptr;
};
Place place(Module module) {
  using L = LoraTargetShapes::Layer;
  switch (module) {
  case Module::Query: return {Target::AttentionInput, 0, &L::query};
  case Module::AttentionGate: return {Target::AttentionInput, 0, &L::attentionGate};
  case Module::Key: return {Target::AttentionInput, 1, &L::key};
  case Module::Value: return {Target::AttentionInput, 2, &L::value};
  case Module::AttentionOutput: return {Target::AttentionOutput, 0, &L::attentionOutput};
  case Module::Gate: return {Target::Gate, 0, &L::gate};
  case Module::Up: return {Target::Up, 0, &L::up};
  case Module::Down: return {Target::Down, 0, &L::down};
  case Module::GdnQkv: return {Target::GdnInput, 0, &L::gdnQkv};
  case Module::GdnQuery: return {Target::GdnInput, 0, &L::gdnQuery};
  case Module::GdnKey: return {Target::GdnInput, 1, &L::gdnKey};
  case Module::GdnValue: return {Target::GdnInput, 2, &L::gdnValue};
  case Module::GdnZ: return {Target::GdnInput, 3, &L::gdnZ};
  case Module::GdnBeta: return {Target::GdnInput, 4, &L::gdnBeta};
  case Module::GdnAlpha: return {Target::GdnInput, 4, &L::gdnAlpha};
  case Module::GdnOut: return {Target::GdnOutput, 0, &L::gdnOutput};
  case Module::ExpertGate:
  case Module::SharedGate: return {Target::SharedGate, 0, &L::sharedGate};
  case Module::ExpertUp:
  case Module::SharedUp: return {Target::SharedUp, 0, &L::sharedUp};
  case Module::ExpertDown:
  case Module::SharedDown: return {Target::SharedDown, 0, &L::sharedDown};
  case Module::LmHead: return {Target::Head, 0, nullptr};
  }
  return {Target::Head, 0, nullptr};
}

// rowOffset is in the rows of its slot, rankOffset in the update's rank.
struct Part final {
  uint32_t layer = 0;
  Module module = Module::LmHead;
  ModuleTensors tensors;
  uint32_t rowOffset = 0, rankOffset = 0;
};
// The projection's rows [firstRow, firstRow + rows).
struct SlotPlan final {
  size_t slot = 0;
  uint32_t firstRow = 0, rows = 0;
  std::vector<Part> parts;
  [[nodiscard]] uint32_t rank() const noexcept {
    uint32_t sum = 0;
    for (const Part &part : parts) sum += part.tensors.rank;
    return sum;
  }
};
struct UpdatePlan final {
  uint32_t layer = 0;
  Target target = Target::Head;
  uint32_t inputs = 0;
  std::vector<SlotPlan> slots;
  std::array<uint32_t, 3> splitQkv{};
  [[nodiscard]] uint32_t rank() const noexcept {
    uint32_t largest = 0;
    for (const SlotPlan &slot : slots) largest = std::max(largest, slot.rank());
    return paddedRank(largest);
  }
};

std::string label(uint32_t layer, Module module) {
  return module == Module::LmHead ? std::string("lm_head")
                                  : "layer " + std::to_string(layer) + " " + std::string(moduleName(module));
}

struct ExpertPlan final {
  uint32_t experts = 0, hidden = 0, intermediate = 0;
  std::map<Module, ModuleTensors> modules;

  void add(Module module, const ModuleTensors &tensors) {
    const bool down = place(module).target == Target::SharedDown;
    const auto &a = tensors.a->shape, &b = tensors.b->shape;
    if (tensors.rank > MOE_LORA_RANK)
      throw WeightStoreError("LoRA expert rank exceeds 32: " + tensors.name);
    if (a.back() != (down ? intermediate : hidden) || b[b.size() - 2] != (down ? hidden : intermediate) ||
        (routed(module) && (a.front() != (down ? experts : 1) || b.front() != (down ? 1 : experts))))
      throw WeightStoreError("LoRA expert factors do not match the broadcast layout: " + tensors.name);
    modules.emplace(module, tensors);
  }

  [[nodiscard]] uint64_t bytes() const {
    return (6ull * hidden + 3ull * (experts + 1) * intermediate) * MOE_LORA_RANK * sizeof(uint16_t);
  }
};

struct AdapterPlan final {
  std::vector<UpdatePlan> projections;
  std::map<uint32_t, ExpertPlan> experts;
};

// The projections are in the order of their first module, which fixes the buffer's layout and so
// the fingerprint.
AdapterPlan planUpdates(const Modules &modules, LoraTargetShapes shapes) {
  AdapterPlan plans;
  // A layer uses either a fused QKV or independent Q, K and V updates. Keep each
  // factor at its own rank, without storing a block-diagonal B full of zeros.
  for (const auto &[key, tensors] : modules) {
    const auto [layer, module] = key;
    if (layer >= shapes.layers.size()) {
      if (routed(module)) throw WeightStoreError("LoRA adapter names an unknown layer: " + label(layer, module));
      continue;
    }
    auto &s = shapes.layers[layer];
    if (module == Module::GdnQuery || module == Module::GdnKey || module == Module::GdnValue) {
      if (modules.contains({layer, Module::GdnQkv}))
        throw WeightStoreError("LoRA adapter mixes fused and split GDN projections at layer " + std::to_string(layer));
      if (s.gdnQkv.rows > s.gdnZ.rows) {
        const uint32_t keys = s.gdnQkv.rows - s.gdnZ.rows;
        if (keys % (2 * GGUF_STAGED_COLUMNS) || s.gdnZ.rows % GGUF_STAGED_COLUMNS)
          throw WeightStoreError("LoRA split GDN projections need whole column tiles");
        s.gdnQuery = s.gdnKey = {keys / 2, s.gdnQkv.inputs};
        s.gdnValue = s.gdnZ;
        s.gdnQkv = {};
      }
    }
    if (routed(module)) {
      if (!s.experts || !s.sharedGate.rows || s.sharedGate.inputs != 4ull * s.sharedGate.rows ||
          s.sharedGate != s.sharedUp || s.sharedDown != LoraSegment{s.sharedGate.inputs, s.sharedGate.rows})
        throw WeightStoreError("LoRA adapter needs one shared expert with intermediate width equal to hidden / 4: " +
                               label(layer, module));
      plans.experts.try_emplace(layer, ExpertPlan{s.experts, s.sharedGate.inputs, s.sharedGate.rows, {}});
    }
  }
  for (const auto &[key, tensors] : modules) {
    const auto [layer, module] = key;
    const std::string where = label(layer, module);
    const Place at = place(module);
    if (routed(module) || (sharedModule(module) && plans.experts.contains(layer))) {
      plans.experts.at(layer).add(module, tensors);
      continue;
    }
    LoraSegment segment = shapes.head;
    // The slot's first row in the projection, the module's in the slot, and the slot's rows.
    uint32_t firstRow = 0, rowOffset = 0, sharedRows = segment.rows;
    if (module != Module::LmHead) {
      if (sharedModule(module) && (layer >= shapes.layers.size() || !(shapes.layers[layer].*at.shape).rows))
        throw WeightStoreError("LoRA adapter module updates a shared expert the model takes no update of: " + where);
      segment = layer < shapes.layers.size() ? shapes.layers[layer].*at.shape : LoraSegment{};
      sharedRows = 0;
      for (uint32_t id = 0; segment.rows && id < kModuleCount; ++id) {
        if (routed(static_cast<Module>(id))) continue;
        const Place other = place(static_cast<Module>(id));
        if (other.target != at.target || other.slot > at.slot) continue;
        const uint32_t rows = (shapes.layers[layer].*other.shape).rows;
        (other.slot < at.slot ? firstRow : sharedRows) += rows;
        if (other.slot == at.slot && static_cast<Module>(id) < module) rowOffset += rows;
      }
    }
    if (!segment.rows)
      throw WeightStoreError("LoRA adapter module updates a projection the target does not have: " + where);
    // A GDN's b and a share a segment of whole column tiles, which the loaders may pad.
    const bool half = module == Module::GdnBeta || module == Module::GdnAlpha;
    const uint32_t slotRows = half ? static_cast<uint32_t>(gguf::tiledRows(sharedRows)) : sharedRows;
    if (tensors.a->shape[1] != segment.inputs || tensors.b->shape[0] != segment.rows ||
        (half ? sharedRows : segment.rows) % GGUF_STAGED_COLUMNS || segment.inputs % 32)
      throw WeightStoreError("LoRA adapter module does not match its projection of " + std::to_string(segment.rows) +
                             " x " + std::to_string(segment.inputs) + ": " + where);
    const uint32_t planLayer = module == Module::LmHead ? 0 : layer;
    auto of = std::find_if(plans.projections.begin(), plans.projections.end(),
                           [&](const UpdatePlan &p) { return p.layer == planLayer && p.target == at.target; });
    if (of == plans.projections.end()) {
      of = plans.projections.insert(of, {planLayer, at.target, segment.inputs, {}});
      if (at.target == Target::GdnInput) {
        const auto &s = shapes.layers[layer];
        of->splitQkv = {s.gdnQuery.rows, s.gdnKey.rows, s.gdnValue.rows};
      }
    }
    auto slot = std::find_if(of->slots.begin(), of->slots.end(), [&](const SlotPlan &s) { return s.slot == at.slot; });
    if (slot == of->slots.end()) slot = of->slots.insert(of->slots.end(), {at.slot, firstRow, slotRows, {}});
    const uint32_t rankOffset = slot->rank();
    slot->parts.push_back({layer, module, tensors, rowOffset, rankOffset});
  }
  return plans;
}

uint64_t adapterBytes(const AdapterPlan &plans) {
  uint64_t bytes = 0;
  for (const UpdatePlan &plan : plans.projections) {
    const uint32_t rank = plan.rank();
    bytes += aligned(plan.slots.size() * uint64_t{rank} * plan.inputs * sizeof(uint16_t));
    for (const SlotPlan &slot : plan.slots) bytes += aligned(uint64_t{slot.rows} * rank * sizeof(uint16_t));
  }
  for (const auto &[layer, plan] : plans.experts) bytes += plan.bytes();
  return bytes;
}

std::vector<float> values(const SourceTensor &tensor) {
  const uint64_t count = tensor.bytes / (tensor.dtype == "F32" ? 4 : 2);
  std::vector<float> result(count);
  if (tensor.dtype == "F32") {
    tensor.read(0, {reinterpret_cast<uint8_t *>(result.data()), tensor.bytes});
  } else {
    std::vector<uint8_t> bytes(tensor.bytes);
    tensor.read(0, bytes);
    const bool half = tensor.dtype == "F16";
    for (uint64_t i = 0; i < count; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, bytes.data() + 2 * i, 2);
      result[i] = widenFloat16(bits, half);
    }
  }
  for (const float value : result)
    if (!std::isfinite(value)) throw WeightStoreError("LoRA adapter tensor holds a value that is not finite");
  return result;
}

// Rounded to nearest even; finite values past the largest bf16 saturate.
uint16_t bf16(float value) {
  if (!std::isfinite(value))
    throw WeightStoreError("LoRA adapter scaled value overflowed float range");
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t rounded = (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
  if ((rounded & 0x7FFFu) >= 0x7F80u) return static_cast<uint16_t>((bits >> 16 & 0x8000u) | 0x7F7Fu);
  return static_cast<uint16_t>(rounded);
}

struct Factors final {
  std::vector<float> a, b;
  double aScale = 1, bScale = 1;
};

Factors loadFactors(const ModuleTensors &tensors, const std::string &name, std::string &modules) {
  Factors pair{values(*tensors.a), values(*tensors.b)};
  modules += name + ":" + std::to_string(tensors.rank) + ";";
  // A large unused A x could overflow before its zero B. Hash the unused side too.
  const bool zeroA = std::ranges::all_of(pair.a, [](float v) { return v == 0; });
  double peak = 0;
  for (float v : pair.b) peak = std::max(peak, std::abs(double(v)));
  if (zeroA || !peak) {
    const auto &other = zeroA ? pair.b : pair.a;
    modules += zeroA ? "A0:" : "B0:";
    modules += weightDigest({reinterpret_cast<const uint8_t *>(other.data()), other.size() * sizeof(float)});
    return {};
  }
  // Put a power of two of the scale in A to keep B normalized.
  int exponent = 0;
  static_cast<void>(std::frexp(peak * tensors.scale, &exponent));
  exponent = std::clamp(exponent, -120, 120);
  pair.aScale = std::ldexp(1.0, exponent);
  pair.bScale = std::ldexp(double(tensors.scale), -exponent);
  return pair;
}

// Pack each broadcast matrix once. The shared expert follows the last routed expert.
bool packExperts(const ExpertPlan &plan, uint32_t layer, ops::MoeLora &weights, std::string &modules) {
  constexpr uint32_t rank = MOE_LORA_RANK;
  bool active = false;
  for (const auto &[module, tensors] : plan.modules) {
    const Factors pair = loadFactors(tensors, label(layer, module), modules);
    if (pair.a.empty()) continue;
    active = true;
    const bool shared = sharedModule(module);
    const Target role = place(module).target;
    const bool down = role == Target::SharedDown;
    const uint32_t first = shared ? plan.experts : 0, count = shared ? 1 : plan.experts;
    const uint32_t up = role == Target::SharedUp;
    const uint32_t inputs = down ? plan.intermediate : plan.hidden;
    const uint32_t outputs = down ? plan.hidden : plan.intermediate;
    auto *a = static_cast<uint16_t *>((down ? weights.downA : weights.gateUpA).contents());
    auto *b = static_cast<uint16_t *>((down ? weights.downB : weights.gateUpB).contents());
    for (uint32_t e = 0; e < (down ? count : 1); ++e) {
      const uint32_t slot = down ? first + e : 2 * shared + up;
      uint16_t *dst = a + uint64_t{slot} * rank * inputs;
      const float *src = pair.a.data() + uint64_t{e} * tensors.rank * inputs;
      for (uint32_t j = 0; j < tensors.rank * inputs; ++j)
        dst[j] = bf16(static_cast<float>(src[j] * pair.aScale));
    }
    for (uint32_t e = 0; e < (down ? 1 : count); ++e) {
      const uint32_t slot = down ? shared : 2 * (first + e) + up;
      const float *src = pair.b.data() + uint64_t{e} * outputs * tensors.rank;
      // Adjacent combine lanes consume adjacent pairs of routed and shared B values.
      for (uint32_t row = 0; row < outputs; ++row)
        for (uint32_t j = 0; j < tensors.rank; ++j) {
          const uint32_t at = down ? (j * outputs + row) * 2 + slot : (slot * outputs + row) * rank + j;
          b[at] = bf16(static_cast<float>(src[row * tensors.rank + j] * pair.bScale));
        }
    }
  }
  return active;
}

// Moves each row's value heads from the grouped order, h = key head * heads per key + value head,
// to the tiled one (ops::GdnHeadOrder).
std::vector<float> tiledColumns(const std::vector<float> &a, uint32_t rank, LoraGdnHeads heads) {
  const uint32_t perKey = heads.valueHeads / heads.keyHeads, width = heads.valueHeads * heads.headDimension;
  std::vector<float> result(a.size());
  for (uint32_t row = 0; row < rank; ++row)
    for (uint32_t h = 0; h < heads.valueHeads; ++h) {
      const uint32_t to = (h % perKey) * heads.keyHeads + h / perKey;
      std::copy_n(a.begin() + uint64_t{row} * width + uint64_t{h} * heads.headDimension, heads.headDimension,
                  result.begin() + uint64_t{row} * width + uint64_t{to} * heads.headDimension);
    }
  return result;
}

} // namespace

LoraTargetShapes loraTargetShapes(const QwenTargetDimensions &g, bool sharedExpert) {
  LoraTargetShapes shapes;
  shapes.layers.resize(g.layers);
  const uint32_t hidden = g.hiddenSize, valueRows = g.gdnValueHeads * g.gdnHeadDimension;
  for (uint32_t index = 0; index < g.layers; ++index) {
    LoraTargetShapes::Layer &layer = shapes.layers[index];
    if (g.isFullAttentionLayer(index)) {
      const uint32_t kvRows = g.attentionKvHeads * g.attentionHeadDimension;
      // Each head's gates follow its queries in one module, or are a module of a row per query row.
      const bool gateModule = g.attentionGate && g.attentionGatesAfterQueries;
      layer.query = {(g.attentionGate && !gateModule ? 2u : 1u) * g.attentionWidth, hidden};
      if (gateModule) layer.attentionGate = {g.attentionWidth, hidden};
      layer.key = layer.value = {kvRows, hidden};
      layer.attentionOutput = {hidden, g.attentionWidth};
    } else {
      layer.gdnQkv = {g.convolutionDimension, hidden};
      layer.gdnZ = {valueRows, hidden};
      layer.gdnBeta = layer.gdnAlpha = {g.gdnValueHeads, hidden};
      layer.gdnOutput = {hidden, valueRows};
    }
    if (!g.isMoeLayer(index)) {
      layer.gate = layer.up = {g.intermediateSize, hidden};
      layer.down = {hidden, g.intermediateSize};
    } else if (sharedExpert) {
      layer.experts = g.experts;
      layer.sharedGate = layer.sharedUp = {g.expertIntermediateSize, hidden};
      layer.sharedDown = {hidden, g.expertIntermediateSize};
    }
  }
  shapes.head = {g.vocabularySize, hidden};
  return shapes;
}

LoraTargetShapes loraTargetShapes(std::span<const LoraLayerTargets> layers, const ops::Projection &head,
                                  bool sharedExpert, LoraGdnHeads gdnHeads) {
  const auto of = [](const ops::Projection *projection, size_t segment) {
    if (!projection || segment >= projection->blocks().segments.size()) return LoraSegment{};
    return LoraSegment{projection->blocks().segments[segment].outputSize, projection->inputSize};
  };
  // Rows [first, first + rows) where one segment holds them all, else none.
  const auto within = [](const ops::Projection &projection, uint32_t first, uint32_t rows) {
    for (const ops::QuantizedSegment &s : projection.blocks().segments)
      if (first >= s.columnOffset && rows <= s.outputSize && first - s.columnOffset <= s.outputSize - rows)
        return LoraSegment{rows, projection.inputSize};
    return LoraSegment{};
  };
  const auto beginning = [](const ops::Projection &projection, uint32_t row) {
    const auto &segments = projection.blocks().segments;
    return static_cast<size_t>(std::ranges::find(segments, row, &ops::QuantizedSegment::columnOffset) -
                               segments.begin());
  };
  LoraTargetShapes shapes;
  for (const LoraLayerTargets &targets : layers) {
    LoraTargetShapes::Layer &layer = shapes.layers.emplace_back();
    if (const uint32_t gates = targets.attentionInput ? targets.attentionGateRows : 0) {
      // The packed input holds the queries, gates, keys and values; one segment may hold the first two.
      const ops::Projection &input = *targets.attentionInput;
      const size_t keys = beginning(input, 2 * gates);
      const LoraSegment queries = within(input, 0, gates), gate = within(input, gates, gates);
      if (queries.rows && gate.rows && of(&input, keys).rows) {
        layer.query = queries;
        layer.attentionGate = gate;
        layer.key = of(&input, keys);
        layer.value = of(&input, keys + 1);
      }
    } else {
      layer.query = of(targets.attentionInput, 0);
      layer.key = of(targets.attentionInput, 1);
      layer.value = of(targets.attentionInput, 2);
    }
    layer.attentionOutput = of(targets.attentionOutput, 0);
    layer.gate = of(targets.gate, 0);
    layer.up = of(targets.up, 0);
    layer.down = of(targets.down, 0);
    layer.gdnQkv = of(targets.gdnInput, 0);
    layer.gdnZ = of(targets.gdnInput, 1);
    // The loaders write beta | alpha into one segment, as is or padded to whole tiles.
    const LoraSegment ab = of(targets.gdnInput, 2);
    const uint32_t heads = gdnHeads.valueHeads;
    if (heads && ab.rows >= 2 * heads && ab.rows <= gguf::tiledRows(2 * heads) && ab.rows % GGUF_STAGED_COLUMNS == 0)
      layer.gdnBeta = layer.gdnAlpha = {heads, ab.inputs};
    layer.gdnOutput = of(targets.gdnOutput, 0);
    if (targets.moe && sharedExpert) {
      const ops::BlockMoeWeights &moe = *targets.moe;
      layer.experts = moe.router.outputSize;
      layer.sharedGate = {moe.gate.shared.outputSize, moe.gate.shared.inputSize};
      layer.sharedUp = {moe.up.shared.outputSize, moe.up.shared.inputSize};
      layer.sharedDown = {moe.down.shared.outputSize, moe.down.shared.inputSize};
    }
  }
  shapes.head = of(&head, 0);
  return shapes;
}

uint64_t loraAdapterBytes(const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                          const LoraTargetShapes &shapes) {
  const SafetensorsCheckpoint checkpoint(directory);
  return adapterBytes(planUpdates(indexModules(checkpoint, layout), shapes));
}

void attachLoraAdapter(metal::MetalBackend &backend, std::span<const LoraLayerTargets> layers,
                       const std::filesystem::path &directory, const LoraAdapterLayout &layout,
                       QwenTargetWeightsBase &weights, bool sharedExpert, LoraGdnHeads gdnHeads) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const SafetensorsCheckpoint checkpoint(directory);
  // loraAdapterBytes' checks again, against the projections as they loaded.
  const AdapterPlan plans = planUpdates(
      indexModules(checkpoint, layout), loraTargetShapes(layers, weights.logitsProjection, sharedExpert, gdnHeads));
  // A GGUF's GDN writes its output in llama.cpp's tiled value-head order.
  for (const UpdatePlan &plan : plans.projections)
    for (const SlotPlan &slot : plan.slots)
      for (const Part &part : slot.parts)
        if (part.module == Module::GdnOut && layers[part.layer].gdnOutputOrder == ops::GdnHeadOrder::Tiled &&
            (!gdnHeads.keyHeads || gdnHeads.valueHeads % gdnHeads.keyHeads ||
             uint64_t{gdnHeads.valueHeads} * gdnHeads.headDimension != plan.inputs))
          throw WeightStoreError("LoRA adapter module's GDN heads do not tile its projection's inputs: " +
                                 label(part.layer, part.module));
  // The fingerprint includes the modules and ranks dividing the buffer, even for zero updates.
  std::string modules;
  metal::MetalBuffer buffer = backend.allocateBuffer(adapterBytes(plans), metal::BufferStorage::Shared, "lora adapter");
  auto *base = static_cast<uint8_t *>(buffer.contents());
  std::memset(base, 0, buffer.sizeBytes());
  const auto projectionOf = [&](const UpdatePlan &plan) -> ops::Projection & {
    if (plan.target == Target::Head) return weights.logitsProjection;
    const LoraLayerTargets &layer = layers[plan.layer];
    switch (plan.target) {
    case Target::AttentionInput: return *layer.attentionInput;
    case Target::AttentionOutput: return *layer.attentionOutput;
    case Target::Gate: return *layer.gate;
    case Target::Up: return *layer.up;
    case Target::Down: return *layer.down;
    case Target::GdnInput: return *layer.gdnInput;
    case Target::GdnOutput: return *layer.gdnOutput;
    default: break;
    }
    ops::BlockMoeWeights &moe = *layer.moe;
    if (!moe.sharedLora) {
      moe.sharedGateProjection = sharedProjection(moe.gate.shared);
      moe.sharedUpProjection = sharedProjection(moe.up.shared);
      moe.sharedDownProjection = sharedProjection(moe.down.shared);
      moe.sharedLora = true;
    }
    return plan.target == Target::SharedGate ? moe.sharedGateProjection
           : plan.target == Target::SharedUp ? moe.sharedUpProjection
                                             : moe.sharedDownProjection;
  };
  uint64_t offset = 0;
  const auto take = [&](uint64_t size) {
    const metal::MetalBuffer view = backend.view(buffer, offset, size);
    offset += aligned(size);
    return view;
  };
  for (const UpdatePlan &plan : plans.projections) {
    const uint32_t inputSize = plan.inputs, slots = static_cast<uint32_t>(plan.slots.size()), rank = plan.rank();
    ops::Projection *projection = nullptr;
    ops::ProjectionLora update;
    update.rank = rank;
    update.slots = slots;
    // The slots' A, one after another at the padded rank.
    const uint64_t aBytes = uint64_t{rank} * inputSize * sizeof(uint16_t);
    const uint64_t aOffset = offset;
    offset += aligned(slots * aBytes);
    for (uint32_t index = 0; index < slots; ++index) {
      const SlotPlan &slot = plan.slots[index];
      bool active = false;
      const uint64_t rowBytes = uint64_t{rank} * sizeof(uint16_t);
      const metal::MetalBuffer bView = take(slot.rows * rowBytes);
      auto *bRows = static_cast<uint16_t *>(bView.contents());
      auto *aRows = reinterpret_cast<uint16_t *>(base + aOffset + index * aBytes);
      for (const Part &part : slot.parts) {
        const ModuleTensors &tensors = part.tensors;
        const uint32_t moduleRank = tensors.rank, outputSize = static_cast<uint32_t>(tensors.b->shape[0]);
        Factors factors = loadFactors(tensors, label(part.layer, part.module), modules);
        if (factors.a.empty()) continue;
        active = true;
        auto &[a, b, aScale, bScale] = factors;
        if (part.module == Module::GdnOut && layers[part.layer].gdnOutputOrder == ops::GdnHeadOrder::Tiled)
          a = tiledColumns(a, moduleRank, gdnHeads);
        for (uint64_t i = 0; i < uint64_t{moduleRank} * inputSize; ++i)
          aRows[uint64_t{part.rankOffset} * inputSize + i] = bf16(static_cast<float>(double(a[i]) * aScale));
        for (uint32_t row = 0; row < outputSize; ++row)
          for (uint32_t j = 0; j < moduleRank; ++j)
            bRows[uint64_t{part.rowOffset + row} * rank + part.rankOffset + j] =
                bf16(static_cast<float>(double(b[uint64_t{row} * moduleRank + j]) * bScale));
      }
      if (active) {
        if (!projection) {
          projection = &projectionOf(plan);
          for (const auto &segment : projection->blocks().segments) {
            if (segment.columnOffset == 0 && plan.splitQkv[0]) {
              for (uint32_t width : plan.splitQkv) update.segments.push_back({{}, 0, width});
            } else {
              update.segments.push_back({{}, 0, segment.outputSize});
            }
          }
        }
        // Each segment that begins in the slot's rows reads B from its own first row on.
        uint32_t column = 0;
        for (auto &segment : update.segments) {
          const uint32_t row = column;
          column += segment.columns;
          if (row < slot.firstRow || row - slot.firstRow >= slot.rows) continue;
          const uint64_t skip = (row - slot.firstRow) * rowBytes;
          segment.b = skip ? backend.view(bView, skip, bView.sizeBytes() - skip) : bView;
          segment.slot = index;
        }
      }
    }
    if (!projection) continue;
    update.a = ops::QuantizedSegment::rows(GGUF_FMT_BF16, slots * rank, inputSize,
                                           backend.view(buffer, aOffset, slots * aBytes));
    projection->lora = std::move(update);
  }
  for (const auto &[layer, plan] : plans.experts) {
    const uint64_t hidden = uint64_t{plan.hidden} * MOE_LORA_RANK * sizeof(uint16_t);
    const uint64_t experts = uint64_t{plan.experts + 1} * plan.intermediate * MOE_LORA_RANK * sizeof(uint16_t);
    ops::MoeLora packed{take(4 * hidden), take(2 * experts), take(experts), take(2 * hidden)};
    if (packExperts(plan, layer, packed, modules)) layers[layer].moe->lora = std::move(packed);
  }
  weights.manifestFingerprintSha256 =
      weightDigest(weights.manifestFingerprintSha256 + " lora " + weightDigest(modules) + " " +
                   weightDigest(std::span(static_cast<const uint8_t *>(base), buffer.sizeBytes())));
  // Active projections own their views; an inactive adapter keeps no allocation.
  buffer = {};
  weights.actualAllocatedBytes += metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

} // namespace splash::model
