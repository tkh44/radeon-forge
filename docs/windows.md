# Running Radeon Forge on Windows & WSL2

On Windows, `radeon-forge.exe` dynamically loads the installed AMD Adrenalin `vulkan-1.dll` and `OpenCL.dll` drivers directly with zero runtime dependencies. You can run it either natively from PowerShell or from a WSL2 Linux shell via the `radeon-forge-wsl` wrapper.

## Quick Start (WSL2)

```bash
cd /mnt/c/Users/kyeh1/Documents/Codex/2026-12-07/i-wa-2/outputs/radeon-forge

# Interactive chat (Hybrid Vulkan WMMA prefill + gfx1201 ASM Q4_0 decode)
bash radeon-forge-wsl chat

# Chat with a 24-layer LoRA adapter
bash radeon-forge-wsl chat --lora data/watch-log-24l.rflora "Record this watch report. The bow light failed. We replaced its bulb."

# Chat with the GPU Memory Bank attached
bash radeon-forge-wsl chat --memory data/ship_memory.rfmem

# Run verification & benchmarks
bash radeon-forge-wsl verify
bash radeon-forge-wsl bench
```

## Quick Start (PowerShell)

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

# Launch the local web demo UI (http://127.0.0.1:8875/)
..\..\work\venv\Scripts\python.exe -B demo_server.py --port 8875
```

## Rebuilding from Source on Windows

Run `build.ps1` to compile all 16 Vulkan 1.4 SPIR-V shaders with `glslang.exe`, assemble `asm/gfx1201_kernels.s` with LLVM 21 `llvm-mc` + `ld.lld`, and link the static `build\radeon-forge.exe` binary (~2.0 MB):

```powershell
powershell.exe -ExecutionPolicy Bypass -File build.ps1
```
