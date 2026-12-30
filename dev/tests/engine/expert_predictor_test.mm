// A synthetic Q4PR0002 predictor with a path from the last input to two experts.
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/ExpertPredictor.hpp"
#include "model/SlotIndex.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>

namespace {

using splash::model::ExpertPredictor;
using splash::model::kNoSlot;
using splash::test::rejects;
using splash::test::require;
using Picks = ExpertPredictor::Picks;
constexpr Picks none{kNoSlot, kNoSlot};

void writePredictor(const std::filesystem::path &path, uint32_t rank) {
  std::ofstream file(path, std::ios::binary);
  file.exceptions(std::ios::badbit | std::ios::failbit);
  const auto write = [&](auto value) { file.write(reinterpret_cast<const char *>(&value), sizeof(value)); };
  file.write("Q4PR0002", 8);
  for (uint32_t value : {39u, 2048u, 256u, rank, 5u, 0u}) write(value);
  // All other codes are zero. A negative logit keeps an unused expert below
  // the threshold even when the predictor combines 16 rows.
  for (uint32_t layer = 0; layer < 39; ++layer) {
    const uint32_t heads = std::min(5u, 39 - layer);
    write(heads);
    const auto down = file.tellp();
    const auto downBytes = std::streamoff(rank * (2048 / 32) * 34);
    file.seekp(down + downBytes - std::streamoff(34));
    write(_Float16(0.5));
    file.seekp(31, std::ios::cur);
    write(int8_t(4));
    file.seekp(rank * sizeof(float), std::ios::cur);
    for (uint32_t h = 0; h < heads; ++h) {
      const auto start = file.tellp();
      const auto row = std::streamoff(rank / 32 * 34);
      if (h == 0) {
        for (uint32_t e : {17u, 235u}) {
          file.seekp(start + (e + 1) * row - std::streamoff(34));
          write(_Float16(1.0));
          file.seekp(31, std::ios::cur);
          write(int8_t(e == 17 ? 12 : 10));
        }
      }
      file.seekp(start + 256 * row);
      for (uint32_t e = 0; e < 256; ++e) {
        float bias = -12.0f;
        if (e == 36 && layer == 0 && h == 1) bias = 8.0f;
        if (e == 36 && layer == 1 && h == 0) bias = -0.5f;
        write(bias);
      }
    }
  }
}

void testPredictor(splash::metal::MetalBackend &backend, const std::filesystem::path &path) {
  std::array<uint32_t, 256> slots;
  std::array<uint16_t, 16 * 2048> rows{};
  auto one = std::span(rows).first(2048);
  for (uint32_t rank : {128u, 256u}) {
    writePredictor(path, rank);
    ExpertPredictor predictor(backend, path);
    require(predictor.bytes() == ExpertPredictor::requiredBytes(path), "incorrect predictor memory charge");
    slots.fill(kNoSlot);
    require(predictor.predict(1, one, slots) == none, "weak one-layer prediction triggered a read");
    require(predictor.predict(0, one, slots) == none, "empty row triggered a read");
    require(predictor.predict(1, one, slots) == Picks{36, kNoSlot}, "lost the preceding prediction");
    require(predictor.predict(1, one, slots) == none, "reused an older prediction");
    rows.back() = 0x3f80; // BF16 1.0 in the final row
    require(predictor.predict(38, rows, slots) == Picks{17, 235}, "missed a live row or the second candidate");
    require(predictor.predict(39, rows, slots) == none, "predicted beyond the last layer");
    require(predictor.predict(0, one, slots) == none, "read beyond the live rows");
    slots[17] = 0;
    require(predictor.predict(0, rows, slots) == Picks{235, kNoSlot}, "prefetched a resident expert");
    slots.fill(0);
    require(predictor.predict(0, rows, slots) == none, "prefetched with a full cache");
    rows.back() = 0;
  }
  // Damage the first scale, then the head count, without changing the file size.
  const auto overwrite = [&](std::streamoff offset, auto value) {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.seekp(offset);
    file.write(reinterpret_cast<const char *>(&value), sizeof(value));
  };
  overwrite(36, uint16_t{0x7e00});
  rejects([&] { ExpertPredictor bad(backend, path); }, "non-finite", "accepted an invalid scale");
  overwrite(32, uint32_t{6});
  rejects([&] { ExpertPredictor bad(backend, path); }, "head count", "accepted too many heads");
  std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
  rejects([&] { ExpertPredictor bad(backend, path); }, "file length", "accepted a truncated predictor");
  splash::test::writeFile(path, std::string(32, 'x'));
  rejects([&] { ExpertPredictor bad(backend, path); }, "Q4PR0002", "accepted the wrong predictor format");
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) return 2;
    try {
      splash::metal::MetalBackend backend(argv[1]);
      if (!backend.capabilities().isApple7Or8()) return 0;
      const splash::test::TemporaryDirectory dir("expert-predictor");
      testPredictor(backend, dir.path() / "test.q4pred");
      std::cout << "expert_predictor_test: PASS\n";
    } catch (const std::exception &error) {
      std::cerr << error.what() << '\n';
      return 1;
    }
  }
}
