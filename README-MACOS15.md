# Building and running Splash on macOS 15 (Sequoia)

This checkout was built and tested on an Apple M2 Pro (32 GB) running macOS
15.8.5 with Xcode 16.4 command-line tools. Upstream targets macOS 26.4 with
Metal 4.0, which cannot compile or load on macOS 15. The local changes below
add an Apple7/8 (M1/M2) Metal 3.2 build of the same engine.

## What changed

- `dev/build-macos15.sh` builds with the Command Line Tools' clang 17 and
  `MacOSX26.1.sdk`, and with Apple's standalone Metal toolchain 32023.830
  (extracted to `~/Library/Developer/SplashMetalToolchain`).
- `Makefile` detects macOS < 26 (`SPLASH_METAL32=1`) and uses Metal 3.2,
  `-mmacosx-version-min=15.0`, and the kernel list in
  `dev/compat/metal32-kernels.txt`. On macOS 26+ nothing changes; set
  `SPLASH_METAL32=0` to force the upstream build.
- `dev/compat/metal3.2/` holds a tiny header that lets the Metal 3.2 compiler
  skip the Metal 4 `MetalPerformancePrimitives` namespace. The MPP kernels are
  the Apple9+ paths; M1/M2 use the fork's own simdgroup-matrix kernels.
- MPP-only blocks in `decode/draft.metal`, `shared/paged_attention.metal`,
  `shared/sparse_attention.metal`, `shared/block_indexer.metal`,
  `shared/gguf_float.metal`, `common/paged_attention_tile.h` and
  `common/sparse_attention_tile.h` are guarded by `__METAL_VERSION__ >= 400`.
  Their Apple7/8 kernels are kept.
- `runtime/engine/NativeArguments.cpp` parses finite doubles with `strtod`
  (libc++ floating-point `from_chars` requires macOS 26).
- `runtime/metal/DeviceCapabilities.hpp` accepts macOS 15.0 as the minimum.
- `dev/compat/metal32-kernels.txt` lists the 46 kernels that compile with
  Metal 3.2. MPP-only kernels for other model families are left out.

## Build

The extracted toolchain must be at `~/Library/Developer/SplashMetalToolchain`
(or set `SPLASH_METAL_TOOLCHAIN`). It comes from Apple's
`com.apple.MobileAsset.MetalToolchain` asset; `mini-metal-toolchain`'s
`extract.sh --download` produces the same 112 MB layout.

```sh
cd /Users/a1/splash
./dev/build-macos15.sh          # or: make -j8
./build/splash device-check     # exit 0
```

Outputs: `build/splash`, `build/splash.metallib`, `build/host-step.metallib`.
`./splash serve` uses the same default `make` and does not rebuild when the
build is current.

## Model

`unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` (commit
`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`) is stored in the Hugging Face
cache (`~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF`):

| File | Bytes | SHA-256 (verified) |
|---|---:|---|
| `UD-IQ4_XS/...-00001-of-00002.gguf` | 20,516,282,464 | `9ac1d6d2…d2bd1832` |
| `UD-IQ4_XS/...-00002-of-00002.gguf` | 11,520,258,240 | `419b9385…b808dc4b4` |
| `mmproj-BF16.gguf` | 902,822,144 | `db3ccef7…f7e07ac15a70e` |

The DFlash2 draft `incoai/Qwen4-35B-A3B-DFlash2` (`c57d1bb…`) is cached too.
The model was fetched from ModelScope's mirror of the same repo after the HF
Xet download left holes; both shards match the Hugging Face LFS SHA-256s.

## Run

Text-only mode was used on this 32 GB Mac (vision projector is downloaded but
not prepared/loaded):

```sh
.venv/bin/python install/models.py --model 'unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS' --language-only prepare
./splash serve --model 'unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS' --language-only --port 8000
```

The server loads in about 45 s and prints `Ready` with a 1024K context. With
the default automatic memory budget (20.8 GiB on this machine) it keeps the
11 GB embedding table on SSD and 77% of routed experts (12.6 GiB) in RAM,
streaming the rest. A sample request:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS","messages":[{"role":"user","content":"用一句话介绍你自己，然后计算 84 * 3 / 2 等于多少。"}],"max_tokens":128,"temperature":0,"reasoning_effort":"none"}'
```

Observed on the M2 Pro: warm-up passed all 18 steps; short-prompt decode
averaged about 44 tok/s (114 output tokens in one request). OpenAI-compatible
non-streaming and streaming endpoints both answered correctly (arithmetic,
Python code generation, planet ordering). Set `"reasoning_effort":"none"` to
turn thinking off per request.

## Caveats

- Only the Apple7/8 Metal 3.2 kernels in `dev/compat/metal32-kernels.txt` are
  built. Models that need an excluded MPP kernel fail with a clear
  `missing Metal function` message; adding a kernel requires porting/guarding
  its MPP blocks.
- Vision and other model families were not tested.
- Raising `iogpu.wired_limit_mb=28000` is the upstream recommendation for
  32 GB Macs; sudo was not available here, so the default 20.8 GiB budget was
  used and experts streamed partly from SSD. The server is still usable; more
  RAM/wired limit would keep more experts resident.
- A plain `make -j4 all` under Xcode 16.4 works through this compatibility
  path; it is not the upstream macOS 26 build.
