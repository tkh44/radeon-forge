# Radeon Forge

A zero-Python, native C++20 hybrid RDNA 4 (`gfx1201`) LLM inference engine, 24-layer Multi-Layer LoRA trainer, and GPU-native hybrid memory bank built for the **AMD Radeon RX 9070 XT** (16 GB GDDR6, 640 GB/s).

Loads pretrained **Llama / SmolLM2**, **Qwen2.5** (multi-shard + QKV biases), and **Qwen3** (`q_dim != dim` + per-head QK-norm) weights directly from `safetensors` with zero ML frameworks at runtime — no PyTorch, llama.cpp, ONNX Runtime, ROCm, or Python.

> Using Windows or WSL2? See [docs/windows.md](docs/windows.md) for PowerShell and WSL2 interop instructions.
> Want to adapt this approach to NVIDIA or another GPU? See [docs/prompt.md](docs/prompt.md) for the design goals, cross-GPU mapping, and reusable prompt template.

## Architecture

1. **Vulkan 1.4 RDNA 4 WMMA Compute Backend (`VK_KHR_cooperative_matrix`)**
   - Uses native RDNA 4 `16×16×16` Wave32 WMMA matrix cores (`shaders/wmma_gemm_nt.comp`, `shaders/wmma_gemm_nn.comp`) for batched prompt prefill and full 24-layer backpropagation.
   - Maintains a persistent FP16 KV cache across multi-turn chat (`/reset` clears history).
2. **Hand-Assembled RDNA 4 (`gfx1201`) ISA Decode Backend (`asm/gfx1201_kernels.s`)**
   - Hand-written AMDGPU `gfx1201` assembly assembled with LLVM `llvm-mc` + `ld.lld` into an `elf64-amdgpu` code object (`build/gfx1201_kernels.elf`) and loaded via `clCreateProgramWithBinary`.
   - Zero LDS memory and zero `s_barrier` instructions: Wave32 register-only reduction via DPP `quad_perm`, `ds_swizzle_b32`, and `v_readlane_b32`.
   - Multi-row activation reuse in VGPRs: 4 output rows/Wave32 for SoA **Q4_0** (`578.5 GB/s`, 90.4% of RX 9070 XT peak bandwidth) and 2 output rows/Wave32 for **FP16** (`506.4 GB/s`, `global_load_b128` + `v_fma_mix_f32`).
   - GPU-side argmax (`argmax_f32`) reads back only 4 bytes per greedy decode step.
3. **24-Layer Multi-Layer LoRA Trainer + Weight-Space Merge (`src/lora_trainer.hpp`)**
   - Trains low-rank adapters (`ΔW = (α/r) · B @ A`) across **all 24 transformer layers** and up to **all 7 linear projections** (`q, k, v, o, gate, up, down` — 9,043,968 trainable parameters at rank 8) using RDNA 4 WMMA forward/backward, exact GPU backward for RMSNorm, Split-Half RoPE (`R(-θ)`), Causal Multi-Head Attention, SwiGLU, assistant-only masked Cross-Entropy, and AdamW.
   - At chat load time, `--lora` merges adapters directly into base weights (`W_base + (α/r) B @ A`) for zero runtime decode overhead.
4. **GPU-Native Hybrid Vector + Sparse + Graph Memory Bank (`src/memory_bank.hpp`, `shaders/memory_score.comp`)**
   - Extracts L2-normalized dense vectors directly from the LLM's own GPU residual stream (no external embedding model), blends them with live corpus-adaptive BM25 + bigram sparse scores and 1-hop co-occurrence/semantic graph links on GPU (`<0.15 ms` scoring).
   - Supports `/remember <fact>` and model-emitted `<mem_write>...</mem_write>` in chat, plus `mem consolidate` to distill stored memories into a 24-layer LoRA adapter.
5. **Native C++20 Byte-Level BPE Tokenizer (`src/tokenizer.hpp`)**
   - Parses Hugging Face `tokenizer.json` directly (including `Digits(individual_digits=true)` + GPT-2 `ByteLevel` pre-tokenization and special tokens).

## Quick Start

### Chat
```bash
# Interactive chat (Hybrid Vulkan WMMA prefill + gfx1201 ASM Q4_0 decode, persistent KV)
./build/radeon-forge chat --model models/smollm2

# One-shot prompt
./build/radeon-forge chat --model models/smollm2 "Explain how a rainbow forms."

# Chat with a 24-layer LoRA adapter (merged into weights at zero decode overhead)
./build/radeon-forge chat --model models/smollm2 --lora data/watch-log-24l.rflora \
  "Record this watch report. The bow light failed. We replaced its bulb."

# Chat with the GPU-native Memory Bank attached (/remember <fact>, /mem <query>)
./build/radeon-forge chat --model models/smollm2 --memory data/ship_memory.rfmem
```

### Multi-Layer LoRA Training
```bash
./build/radeon-forge train-lora \
  --model models/smollm2 \
  --train examples/train.jsonl \
  --val examples/validation.jsonl \
  --output data/watch-log-24l.rflora \
  --rank 8 --alpha 16 --targets all --epochs 6 --lr 0.0003 --grad-accum 4
```

### GPU Memory Bank
```bash
./build/radeon-forge mem add --bank data/ship_memory.rfmem --tag ops "Emergency radio channel is VHF-16."
./build/radeon-forge mem query --bank data/ship_memory.rfmem "What is the emergency radio channel?"
./build/radeon-forge mem list --bank data/ship_memory.rfmem
./build/radeon-forge mem consolidate --bank data/ship_memory.rfmem --output data/ship_memory.rflora
```

### Verification & Benchmarks
```bash
# Run 24-layer parity, 10-probe LoRA finite-difference gradient check, and Memory Bank test
./build/radeon-forge verify --model models/smollm2

# Run WMMA prefill + gfx1201 ASM Q4_0/FP16 decode benchmark
./build/radeon-forge bench --model models/smollm2
```

### Web Demo UI
```bash
python3 demo_server.py --port 8875
# Open http://127.0.0.1:8875/
```

## Building from Source

Requires a C++20 compiler (`clang++` or `g++`), `glslangValidator` (or `glslang`), LLVM (`llvm-mc`, `ld.lld`) with AMDGPU target support, and Vulkan/OpenCL headers:

```bash
mkdir -p build data

# 1. Compile Vulkan 1.4 SPIR-V shaders
for f in shaders/*.comp; do
  glslangValidator --target-env vulkan1.4 -V "$f" -o "build/$(basename "${f%.comp}").spv"
done

# 2. Assemble hand-written RDNA 4 (gfx1201) ISA kernels -> AMDGPU ELF
llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj asm/gfx1201_kernels.s -o build/gfx1201_kernels.o
ld.lld -shared build/gfx1201_kernels.o -o build/gfx1201_kernels.elf

# 3. Compile native binary
clang++ -std=c++20 -O3 -Isrc src/main.cpp -ldl -lpthread -o build/radeon-forge
```

*(Note: `src/common.hpp` and `src/vk_backend.hpp` / `src/cl_asm_backend.hpp` currently load `vulkan-1.dll` and `OpenCL.dll` via Win32 `LoadLibraryA` and `MapViewOfFile` — on native Linux with AMDGPU/Mesa RADV + Rusticl/ROCm OpenCL, swap those shims to `dlopen("libvulkan.so.1")` / `dlopen("libOpenCL.so.1")` and `mmap`.)*

## Measured RX 9070 XT Results

| Model | Params / Layers | WMMA Prefill (512 tok) | `gfx1201` Q4_0 ASM Decode | `gfx1201` FP16 ASM Decode |
| :--- | :---: | :---: | :---: | :---: |
| **SmolLM2-1.7B-Instruct** | 1.71B / 24L | **3,449.8 tok/s** (148.4 ms) | **251.8 tok/s** | 141.0 tok/s |
| **Qwen2.5-3B-Instruct** | 3.09B / 36L | **2,367.9 tok/s** (216.2 ms) | **168.4 tok/s** | 84.4 tok/s |
| **Qwen3-4B-Instruct-2507** | 4.02B / 36L | **1,659.9 tok/s** (308.4 ms) | **152.6 tok/s** | 65.5 tok/s |

Additional verified highlights:
- **Raw `matvec` bandwidth (49152×2048):** **578.5 GB/s** (`Q4_0` ASM, **90.4%** of RX 9070 XT peak GDDR6) / **506.4 GB/s** (`FP16` ASM).
- **24-layer Multi-Layer LoRA (SmolLM2 watch-log):** Held-out validation PPL dropped from **22.534 → 1.919** (9.04M params trained in 30s on WMMA cores), merged into weights at zero decode overhead.
- **GPU Memory Bank scoring:** **0.07–0.12 ms** on GPU (dense residual + corpus-adaptive BM25/bigrams + 1-hop graph).
