$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$work = Resolve-Path (Join-Path $root '..\..\work')
$tc   = Join-Path $work 'toolchain'
$clang = Join-Path $tc 'llvm-mingw-20261202-ucrt-x86_64\bin\clang++.exe'
$lld   = Join-Path $tc 'llvm-mingw-20261202-ucrt-x86_64\bin\ld.lld.exe'
$glsl  = Join-Path $tc 'bin\glslang.exe'
$inc   = Join-Path $tc 'include'

Set-Location $root
New-Item -ItemType Directory -Force build,data | Out-Null

Write-Host '[1/3] Compiling Vulkan 1.4 SPIR-V shaders (WMMA + LoRA backward + GPU Memory Bank)...'
foreach ($f in Get-ChildItem shaders\*.comp) {
    $spv = "build\$($f.BaseName).spv"
    & $glsl --target-env vulkan1.4 -V $f.FullName -o $spv | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "SPIR-V compilation failed for $($f.Name)" }
}

Write-Host '[2/3] Assembling hand-written RDNA 4 (gfx1201) ISA kernels -> AMDGPU ELF...'
function To-WslPath($p) {
    $drv = $p.Substring(0, 1).ToLower()
    $rest = $p.Substring(2) -replace '\\', '/'
    return "/mnt/$drv$rest"
}
$wslRoot = To-WslPath $root
$wslWork = To-WslPath $work.Path
wsl.exe bash -lc "set -e; export LD_LIBRARY_PATH=$wslWork/llvm-objdump/usr/lib/x86_64-linux-gnu:$wslWork/llvm-objdump/usr/lib/llvm-21/lib; $wslWork/llvm-objdump/usr/bin/llvm-mc-21 -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj $wslRoot/asm/gfx1201_kernels.s -o $wslRoot/build/gfx1201_kernels.o"
if ($LASTEXITCODE -ne 0) { throw 'gfx1201 assembly failed' }
& $lld -shared build\gfx1201_kernels.o -o build\gfx1201_kernels.elf
if ($LASTEXITCODE -ne 0) { throw 'AMDGPU ELF link failed' }

Write-Host '[3/3] Compiling zero-dependency native C++20 binary (radeon-forge.exe)...'
& $clang -std=c++20 -O3 -static -I"$inc" -Isrc src\main.cpp -o build\radeon-forge.exe
if ($LASTEXITCODE -ne 0) { throw 'C++ compilation failed' }

$sizeKB = [math]::Round((Get-Item build\radeon-forge.exe).Length / 1KB, 1)
Write-Host "Build complete: build\radeon-forge.exe ($sizeKB KB) + build\gfx1201_kernels.elf + $((Get-ChildItem build\*.spv).Count) SPIR-V shaders"
