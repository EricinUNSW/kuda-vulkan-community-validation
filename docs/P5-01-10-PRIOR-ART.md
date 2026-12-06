# Prior art: VUDA and the KUDA P5 contribution boundary

## VUDA

[VUDA](https://github.com/jgbit/vuda) is directly relevant prior art. Its README describes it as a header-only Vulkan-based library that provides a CUDA Runtime API interface for GPU-accelerated applications. It implements CUDA-like device, memory, stream/event, and kernel-launch operations using Vulkan.

The important implementation boundary is that VUDA's kernel launch path consumes SPIR-V modules (for example, an `.spv` file and entry point). It does not compile arbitrary CUDA `.cu` source or execute NVIDIA Cubin binaries merely because its host API resembles CUDA.

Relevant source locations:

- [VUDA README](https://github.com/jgbit/vuda)
- [Device management](https://github.com/jgbit/vuda/blob/master/inc/api/devicemgr.hpp)
- [Memory management](https://github.com/jgbit/vuda/blob/master/inc/api/memmgr.hpp)
- [Kernel launch](https://github.com/jgbit/vuda/blob/master/inc/api/vudakernel.hpp)
- [CUDA Runtime wrapper](https://github.com/jgbit/vuda/blob/master/inc/vuda_runtime.hpp)

## What KUDA P5 should and should not claim

The P5 work should **not** claim:

- first use of Vulkan as a cross-vendor GPU compute interface;
- first CUDA-like API surface over Vulkan;
- arbitrary CUDA source/PTX/Cubin execution on non-NVIDIA GPUs;
- a complete CUDA compatibility implementation.

The defensible P5-specific claims are narrower:

1. An experimental Vulkan backend provider was connected to KUDA's existing API/core architecture.
2. A trusted fixed-ABI SPIR-V registry was exercised through KUDA's launch interface.
3. The tested operator set was expanded from a single vector-add path to several GPU compute operators, including GEMM, ReLU, RMSNorm, Softmax, SiLU and RoPE.
4. GPU-resident multi-kernel chains were tested without a host readback between each operator.
5. The P5-05 audit reports Vulkan validation and numerical checks on one NVIDIA and one AMD Vulkan device.
6. P5-06–P5-09 explore command/descriptor resource reuse and explicit synchronous grouped submission; their final performance evidence is incomplete in the reviewed materials.
7. P5-10 documents an early host-visible/coherent allocation preference and adds a memory-topology investigation, not a completed allocator optimization.

## Technical distinction

VUDA's public interface is a CUDA Runtime-style wrapper over Vulkan. The P5 prototype is a KUDA backend-provider experiment built against KUDA's own API/core structure. That is a meaningful integration distinction, but it does not by itself establish superior performance, broader compatibility, stronger correctness, or greater API coverage. Those points require direct comparative tests.

Community reviewers are encouraged to compare the two projects at the implementation level rather than accept either project's marketing description.
