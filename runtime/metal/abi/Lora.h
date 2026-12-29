#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Tinker expert factors occupy one 32-wide tile. Shorter ranks have zero padding.
#define MOE_LORA_RANK 32u
// Rank components computed together for each token in lora_moe_reduce.
#define MOE_LORA_REDUCE_RANKS 4u

struct GgufLora {
  uint32_t rank;         // a multiple of GGUF_STAGED_STEP
  uint32_t t_stride;     // values of a row of t = A x
  uint32_t flags;        // bit i: correction i is present
  uint32_t t_offset[3];  // each correction's first value in a row of t
};
static_assert(sizeof(GgufLora) == 24, "LoRA tile parameters are 24 bytes on both sides");
// Adds B t to the fp32 sums of up to three segments of `cols` columns (0 past the last); segment s takes correction s.
struct LoraTileParams {
  uint32_t rows;
  uint32_t row_stride;
  uint32_t cols[3];
  uint32_t column;
  struct GgufLora lora;
};
static_assert(sizeof(LoraTileParams) == 48, "LoRA tile parameters are 48 bytes on both sides");
