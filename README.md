# Radeon Forge (`radeon-forge`)

A zero-Python, native C++20 hybrid RDNA 4 (`gfx1201`) LLM inference engine, full 24-layer Multi-Layer LoRA trainer, and GPU-native hybrid memory bank built specifically for the **AMD Radeon RX 9070 XT** (16 GB GDDR6, 640 GB/s).

Built standalone alongside `../radeon-lm` (which remains untouched as our OpenCL/Python baseline) and loads pretrained SmolLM2-1.7B-Instruct weights directly from `../radeon-lm/models/smollm2` with zero ML frameworks (no PyTorch, llama.cpp, ONNX, ROCm, or Python at runtime — dynamically loads only `vulkan-1.dll` and `OpenCL.dll`).

## Architecture

1. **Vulkan 1.4 RDNA 4 WMMA Compute Backend (`VK_KHR_cooperative_matrix`)**
   - Uses native RDNA 4 `16×16×16` Wave32 WMMA matrix cores (`shaders/wmma_gemm_nt.comp`, `shaders/wmma_gemm_nn.comp`) for batched prompt prefill and full 24-layer backpropagation.
   - Persistent FP16 KV cache across multi-turn chat (`kv_pos` advances incrementally; `/reset` clears history).
2. **Hand-Assembled RDNA 4 (`gfx1201`) ISA Decode Backend (`asm/gfx1201_kernels.s`)**
   - Hand-written AMDGPU `gfx1201` assembly assembled with LLVM 21 `llvm-mc` + `ld.lld` to raw `elf64-amdgpu` (`build/gfx1201_kernels.elf`) and loaded directly via `clCreateProgramWithBinary`.
   - Zero LDS memory and zero `s_barrier` instructions: Wave32 register-only reduction via DPP `quad_perm`, `ds_swizzle_b32`, and `v_readlane_b32`.
   - Multi-row activation reuse in VGPRs: 4 output rows/Wave32 for SoA **Q4_0** (`578 GB/s`, 90.4% of RX 9070 XT peak bandwidth) and 2 output rows/Wave32 for **FP16** (`506 GB/s`, `global_load_b128` + `v_fma_mix_f32`).
   - GPU-side argmax (`argmax_f32`) reads back only 4 bytes per greedy decode step.
3. **Full 24-Layer Multi-Layer LoRA Trainer + Zero-Overhead Weight Merge (`src/lora_trainer.hpp`)**
   - Trains low-rank adapters (`ΔW = (α/r) · B @ A`) across **all 24 transformer layers** and up to **all 7 linear projections** (`q, k, v, o, gate, up, down` — 9,043,968 trainable parameters at rank 8) using RDNA 4 WMMA forward/backward, exact GPU backward for RMSNorm, Split-Half RoPE (`R(-θ)`), Causal Multi-Head Attention, SwiGLU, assistant-only masked Cross-Entropy, and AdamW.
   - At chat load time, `--lora` merges adapters directly into weights (`W_base + (α/r) B @ A`) in ~1s for zero runtime LoRA kernel overhead.
4. **GPU-Native Hybrid Vector + Sparse + Graph Memory Bank (`src/memory_bank.hpp`, `shaders/memory_score.comp`)**
   - Inspired by `jxmorris12` (*"LLMs can natively read and write entire vector databases"*): extracts L2-normalized dense vectors directly from the LLM's own GPU residual stream (no external embedding model), blends them with live corpus-adaptive BM25 + bigram sparse scores and 1-hop co-occurrence/semantic graph links in a GPU compute shader (`<0.15 ms` scoring).
   - Supports `/remember <fact>` and model-emitted `<mem_write>...</mem_write>` during chat, plus `mem consolidate` to distill memory entries directly into a 24-layer LoRA adapter.
5. **Native C++20 Byte-Level BPE Tokenizer (`src/tokenizer.hpp`)**
   - Reads Hugging Face `tokenizer.json` directly (including `Digits(individual_digits=true)` + GPT-2 `ByteLevel` pre-tokenization and special tokens), verified 100% token-for-token against SmolLM2.

## Quick Start

### From WSL2 (zero Python — invokes the native Windows binary directly)
```bash
cd /mnt/c/Users/kyeh1/Documents/Codex/2026-12-07/i-wa-2/outputs/radeon-forge

# Interactive chat (Hybrid Vulkan WMMA prefill + gfx1201 ASM Q4_0 decode, persistent KV)
bash radeon-forge-wsl chat

# Chat with the 24-layer watch-log LoRA (merged into weights at zero decode overhead)
bash radeon-forge-wsl chat --lora data/watch-log-24l.rflora "Record this watch report. The bow light failed. We replaced its bulb."

# Chat with the GPU-native Memory Bank attached (supports /remember and /mem in interactive mode)
bash radeon-forge-wsl chat --memory data/ship_memory.rfmem

# Run full hardware & numerical verification suite
bash radeon-forge-wsl verify

# Run RX 9070 XT benchmark
bash radeon-forge-wsl bench
```

### From PowerShell
```powershell
.\radeon-forge.cmd chat
.\radeon-forge.cmd verify
.\radeon-forge.cmd bench

# Train a 24-layer Multi-Layer LoRA on RDNA 4 WMMA cores
.\radeon-forge.cmd train-lora `
  --train ..\radeon-lm\examples\train.jsonl `
  --val ..\radeon-lm\examples\validation.jsonl `
  --output data\watch-log-24l.rflora `
  --rank 8 --alpha 16 --targets all --epochs 6 --lr 0.0003 --grad-accum 4

# GPU Memory Bank CLI
.\radeon-forge.cmd mem add --bank data\ship_memory.rfmem --tag ops "Emergency radio channel is VHF-16."
.\radeon-forge.cmd mem query --bank data\ship_memory.rfmem "What is the emergency radio channel?"
.\radeon-forge.cmd mem consolidate --bank data\ship_memory.rfmem --output data\ship_memory.rflora
```

### Rebuild from Source
```powershell
powershell.exe -ExecutionPolicy Bypass -File build.ps1
```
Compiles all 16 Vulkan 1.4 SPIR-V shaders, assembles `asm/gfx1201_kernels.s` into `build/gfx1201_kernels.elf`, and builds the static standalone `build/radeon-forge.exe` (~2.0 MB).

## Measured RX 9070 XT Results vs. `radeon-lm` Baseline

| Metric | `radeon-lm` (OpenCL FP16 + Python) | `radeon-forge` (Vulkan WMMA + `gfx1201` ASM + C++20) | Gain |
| :--- | :---: | :---: | :---: |
| **Prefill (512 tokens)** | ~144 tok/s (~3,550 ms) | **3,449.8 tok/s (148.4 ms)** | **24.0× faster** |
| **Prefill (128 tokens)** | ~144 tok/s (~889 ms) | **2,894.4 tok/s (44.2 ms)** | **20.1× faster** |
| **Prefill (36 tokens)** | ~144 tok/s (~250 ms) | **890.6 tok/s (40.4 ms)** | **6.2× faster** |
| **Decode (SmolLM2-1.7B)** | 140.0–143.1 tok/s (FP16) | **251.8 tok/s (`gfx1201` ASM Q4_0)** | **1.80× faster** |
| **Raw `matvec` bandwidth (49152×2048)** | ~480 GB/s (FP16) | **506 GB/s (FP16 ASM) / 578 GB/s (Q4_0 ASM)** | **90.4% peak GDDR6** |
| **Model load time** | 6.0–8.5 s | **2.4–3.7 s** | **~2× faster** |
| **Watch-log adaptation (val PPL)** | 22.525 → 6.123 (409K output-head only) | **22.534 → 1.919 (9.04M 24-layer LoRA)** | **3.19× lower PPL** |
| **Unseen bow-light report output** | `Watch log \| Replaced bulb after bow light failure.` (missed column 2) | **`Watch log \| Bow light \| Replaced bulb.`** | **Exact 3-column format** |
| **GPU Memory Bank scoring** | N/A | **0.07–0.12 ms on GPU** | **Native hybrid read/write** |

## Verification (`radeon-forge verify`)
- **Test 1 — 24-layer SmolLM2-1.7B parity:** Vulkan 1.4 WMMA batched prefill vs hand-assembled `gfx1201` ASM FP16 (`8/8` argmax agreement matching `verify_smol.py` NumPy reference, `min_cos = 0.9996`, `pos 1–6` `max_abs = 0.011–0.034`).
- **Test 2 — 24-layer Multi-Layer LoRA backpropagation:** Directional finite-difference gradient check across Layers 0, 12, and 23 covering all 7 projection types (`q, k, v, o, gate, up, down`) — all 10 probes PASS (`L23.down.B` `0.11%`, `L23.gate.A` `0.52%`, `L23.k.B` `1.22%`, `L23.v.B` `1.53%`, `L12.q.A` `1.73%`).
- **Test 3 — GPU Memory Bank:** End-to-end native residual embedding extraction + corpus-adaptive BM25/bigram + 1-hop graph GPU scoring (`PASS`, `~0.1 ms` GPU).
