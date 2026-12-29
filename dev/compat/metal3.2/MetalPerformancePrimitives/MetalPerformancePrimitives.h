// Metal 3.2 compatibility shim for the macOS 15 / Apple7+8 build of Splash.
//
// Upstream compiles every kernel with Metal 4.0 (macOS 26.4+), where
// MetalPerformancePrimitives (MPP) tensor operations are available. The MPP
// kernels are the upstream path for Apple9 and newer GPUs. On M1/M2 Splash
// runs its own simdgroup-matrix kernels, which only need Metal 3.2. This
// header lets the shared ABI prelude include the MPP namespace when building
// with the Metal 3.2 compiler; the guarded-out kernels never instantiate it.
#pragma once
namespace mpp { namespace tensor_ops {} }
