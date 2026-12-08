# Prompt Engineering & Architecture Guide

This document captures how **Radeon Forge** evolved from a rough idea into a zero-Python native GPU inference, training, and memory system—along with a **generalized, reusable prompt template** you can adapt for **AMD, NVIDIA, Intel, or Apple Silicon** GPUs.

---

## 1. Inspirations & Starting Point

The project started from a simple goal:

> *"I want to build a custom LLM model that runs super natively on my AMD graphics card."*

Two external projects shaped the architecture:

1. **[alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)** — Demonstrated stripping away the entire ML software stack (no Python, PyTorch, libc, or vendor runtime bloat) and driving hardware directly with hand-assembled GPU machine code (originally targeting NVIDIA SM86 / SASS).
2. **[jxmorris12 — "LLMs can natively read and write entire vector databases"](https://gist.github.com/jxmorris12/e46b73b75415f98a3e25c435a5d6f8d8)** — Showed how bypassing generic off-the-shelf retrieval pipelines with corpus-adaptive sparse/graph scoring and direct weight/data-space integration can outperform standard dense embedders.

---

## 2. How the Prompt Refined Into `radeon-forge`

An initial OpenCL + Python prototype (`radeon-lm`) proved basic correctness, but left most of the RX 9070 XT's silicon unused (single-token Python dispatch, FP16-only decode, output-head-only adaptation, no memory system). Going further required sharpening the prompt around **five concrete engineering goals**:

| Goal | What It Means in Practice |
| :--- | :--- |
| **1. Zero-Framework Native Host** | Replace Python/PyTorch/llama.cpp with a standalone C++20 binary dynamically loading only OS GPU drivers (`libvulkan.so.1` / `vulkan-1.dll`, `libOpenCL.so` / `OpenCL.dll`, or `libcuda.so` on NVIDIA). |
| **2. Split Compute vs. Bandwidth Paths** | Use **hardware matrix cores** (`VK_KHR_cooperative_matrix` / WMMA / Tensor Cores) for compute-bound **batched prefill & backpropagation**, and **hand-assembled quantized ISA** (`Q4_0`) for memory-bandwidth-bound **single-token decode**. |
| **3. Deep Customization Without Pretraining Cost** | Train **multi-layer LoRA** across *all* transformer layers and *all* linear projections (`q, k, v, o, gate, up, down`) on GPU, then **merge adapters into base weights** (`W + (α/r)BA`) at load time for **zero decode overhead**. |
| **4. GPU-Native Hybrid Memory Bank** | Extract dense vectors from the LLM's *own* GPU residual stream (no external embedding model), combine them with corpus-adaptive BM25 + bigram sparse scores and 1-hop graph links in a GPU compute shader, and support distilling memories back into LoRA weights. |
| **5. Strict Verification Gates** | Require independent numerical parity checks (`argmax` + cosine similarity) and centered finite-difference gradient verification across early, middle, and late layers before trusting any kernel. |

---

## 3. Generalizing to NVIDIA (and Other GPUs)

The architecture of `radeon-forge` is deliberately split so **~85% of the stack is already vendor-portable**:

### What Works Unchanged on NVIDIA, AMD, and Intel
- **Vulkan 1.4 + `VK_KHR_cooperative_matrix`:** NVIDIA RTX (Turing/Ampere/Ada/Blackwell), AMD RDNA 3/4, and Intel Arc all expose hardware matrix cores through the exact same GLSL `coopmat` SPIR-V shaders (`shaders/wmma_gemm_*.comp`). Only the tile/subgroup size (`32` on NVIDIA Warp & AMD Wave32, `8`/`16` on Intel) needs to be queried or parameterized.
- **Persistent KV Cache, BPE Tokenizer, Multi-Layer LoRA Trainer, and GPU Memory Bank:** All live in standard C++20 + Vulkan compute shaders.

### What Changes for an NVIDIA-Native Decode Path
If you want to mirror the `gfx1201` hand-assembled decode backend on an NVIDIA GPU (e.g., RTX 3090 SM86 / RTX 4090 SM89 / RTX 5090 SM120):

| Layer | AMD (`radeon-forge`) | NVIDIA Equivalent |
| :--- | :--- | :--- |
| **Driver API** | `OpenCL.dll` / `libOpenCL.so` | `nvcuda.dll` / `libcuda.so` (CUDA Driver API — no `cudart` or toolkit needed at runtime) |
| **Binary Loader** | `clCreateProgramWithBinary` (`elf64-amdgpu`) | `cuModuleLoadData` (PTX or `cubin` SASS) |
| **Hand-Tuned Decode Kernel** | `asm/gfx1201_kernels.s` (`llvm-mc` + `ld.lld`), Wave32 DPP + `ds_swizzle_b32` reduction | Hand-written PTX (or SASS via `nvcc`/`ptxas`), Warp32 `__shfl_xor_sync` (`shfl.sync.bfly.b32`) reduction, `ld.global.v4.u32` 128-bit coalesced Q4 loads |
| **Matrix Cores (Prefill/Train)** | Vulkan `VK_KHR_cooperative_matrix` (16×16×16) | Vulkan `VK_KHR_cooperative_matrix` (same shaders!) or PTX `mma.sync.aligned.m16n8k16` |

*(If you don't want two GPU APIs on NVIDIA, you can also run Q4_0 decode in Vulkan SPIR-V using `GL_KHR_shader_subgroup_shuffle` + `uvec4` 128-bit loads and get ~85–90% of peak GDDR6/GDDR7 bandwidth in a single API.)*

---

## 4. Reusable Prompt Template (Copy & Adapt)

Use this prompt as a starting point when kicking off a similar build on your own hardware:

```text
I want to build a zero-framework, native C++20 LLM inference + LoRA training + hybrid memory
engine tailored specifically for my [GPU_MODEL, e.g., NVIDIA RTX 4090 / AMD RX 9070 XT / Intel Arc B580]
running on [OS, e.g., Linux / Windows+WSL2].

Inspirations:
- https://github.com/alesha-pro/llm.asm (zero heavy ML runtimes, raw GPU ISA/PTX/SPIR-V kernels)
- https://gist.github.com/jxmorris12/e46b73b75415f98a3e25c435a5d6f8d8 (model-native vector + sparse/graph memory)

First, probe my machine to see what GPU extensions, matrix cores, compilers, and assemblers
are actually installed (do not guess). Then build a clean standalone project with:

1. Zero runtime ML frameworks (no PyTorch, llama.cpp, ONNX, or Python in the inference binary —
   dynamically load only the OS GPU driver, e.g. libvulkan.so.1 / libcuda.so / OpenCL).
2. Hardware-native compute split:
   - Use matrix cores (Vulkan VK_KHR_cooperative_matrix or native MMA) for batched prefill
     and multi-layer backpropagation.
   - Use a hand-tuned Q4_0 / FP16 decode kernel with subgroup/warp register reductions (no LDS
     barriers if possible) and GPU-side argmax (4-byte readback) for single-token decode.
3. Persistent FP16 KV cache across multi-turn chat + a native C++20 BPE tokenizer reading
   tokenizer.json directly.
4. Full multi-layer LoRA GPU trainer (all layers, q/k/v/o/gate/up/down) with weight-space
   merging at load time so LoRA adds zero decode overhead.
5. A GPU-native hybrid memory bank: extract embeddings from the model's own residual stream,
   score candidates on GPU by blending dense cosine + corpus-adaptive BM25/bigrams + 1-hop
   graph links, and support distilling memories into LoRA weights.

Verification gates (must pass before finishing):
- Token-for-token tokenizer match against the checkpoint.
- Full-sequence logit parity between the matrix-core prefill path and the decode path.
- Centered finite-difference gradient check across early, middle, and late layers for LoRA backprop.
- Head-to-head prefill/decode throughput and memory bandwidth benchmarks.
```

---

## 5. Tips for Getting the Best Results

- **Always probe hardware capabilities first:** Run `vulkaninfo` / `nvidia-smi` / `clinfo` before writing a single kernel so you target the exact subgroup size, matrix-core tile shapes (`16x16x16` vs `16x8x16`), and native dtypes (`fp16`, `bf16`, `fp8`) your driver exposes.
- **Spike the hot kernel early:** Write and benchmark a standalone matrix-vector (`matvec`) and matrix-matrix (`GEMM`) microbenchmark before wiring up a 24-layer transformer. Fixing coalescing or register pressure in isolation takes 2 minutes instead of 2 hours.
- **Verify gradients with directional finite differences:** On FP16/BF16 matrix cores, single-element finite differences can be drowned out by rounding noise; perturbing along the normalized gradient direction (`dL/dt = ||G||`) tests the entire tensor at high SNR across every layer.
- **Merge LoRA into weights for inference:** Training on GPU with separate `B @ A` branches is great for backprop, but merging `W_merged = W_base + (α/r) B @ A` at load time gives you full multi-layer customization at **100% of native Q4/FP16 decode speed**.
