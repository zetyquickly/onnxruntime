# Building onnxruntime ROCm EP for gfx1152 (Ryzen AI / Krackan Point)

This branch (`rocm-gfx1152-fix`, based on the `v1.22.2` tag) carries the
minimal patch needed to build ONNX Runtime's ROCm execution provider with
real compiled kernels for `gfx1152` (e.g. AMD Ryzen AI 7 PRO 350 / Radeon
860M), plus a Docker recipe to build it reproducibly.

## Why this branch targets `v1.22.2`, not `main`

`main` no longer contains `onnxruntime/core/providers/rocm/` at all. It was
removed in [PR #25181, "Delete ROCM EP"](https://github.com/microsoft/onnxruntime/pull/25181)
(merged 2025-06-27): "there is no active development and we have another
AMD GPU EP (migraphx) to use." The `rel-1.22.2` release branch is the last
one that still has the ROCm provider source. There is no realistic path to
upstream this — Microsoft's stated direction is the MIGraphX EP instead.

## Why a custom build is needed at all

Neither the official `onnxruntime-rocm` PyPI wheel nor AMD's own
`repo.amd.com/rocm/whl-multi-arch` index ship compiled kernels for
`gfx1152` — it's confirmed by inspecting the shipped
`libonnxruntime_providers_rocm.so` directly (`strings ... | grep gfx`).
`gfx1152` is very new hardware; even AMD's own TheRock bring-up tracker
(the project that *does* build a working `gfx1152` PyTorch wheel) lists
ONNX Runtime as completely absent from its tracked library list.

## The actual code fix

`onnxruntime/core/providers/rocm/cu_inc/common.cuh`:

```cpp
constexpr int GPU_WARP_SIZE = warpSize;
```

fails to compile on this ROCm's bundled clang (reports itself as
`23.0.0git`, i.e. itself a pre-release snapshot) with:

```
error: constexpr variable 'GPU_WARP_SIZE' must be initialized by a constant expression
```

This happens on **both** the host and device compilation passes of this
dual-compiled header — `warpSize`'s host-visible form is a class type with
a non-`constexpr operator int()`. The fix:

- On the device pass, derive the real value from `__AMDGCN_CUMODE__`
  (a real clang-predefined macro): `0` means WGP mode (RDNA, wave32 —
  this chip), `1` means CU mode (CDNA/GCN, wave64).
- On the host pass, use a fixed literal. It's never used for actual kernel
  execution on that pass — genuinely dynamic runtime code already uses
  `GPU_WARP_SIZE_HOST` (a few lines below), which queries the real device
  property at runtime.

Verified in isolation with minimal `.hip` test files compiled via
`hipcc --offload-arch=gfx1152` before touching the real source, to confirm
exactly which pass was failing and why, rather than guessing.

## Build flags that route around unrelated dead ends

- `-Donnxruntime_USE_COMPOSABLE_KERNEL=OFF` — composable_kernel's own
  GEMM-instance CMake logic doesn't classify `gfx1152` into either its
  "gfx9 xdl" or recognized RDNA/WGP buckets, and hits an unrelated CMake
  generator-expression error. This only disables an optimization layer
  (fused GEMM/attention kernels); rocBLAS/MIOpen-based execution still
  works. Not needed on architectures CK does recognize (e.g. `gfx942`).
- `--disable_contrib_ops` — a BERT/Longformer contrib op
  (`longformer_attention_softmax.cu`) calls
  `hipblasGemmStridedBatchedEx_v2`, which doesn't exist in this hipBLAS
  version (renamed to a `_64`-suffixed variant). Irrelevant to the
  standard-ONNX-op models (RT-DETR layout detection, EfficientNet
  classification) this build is actually for.

## Build recipe

```sh
docker build -t onnxruntime-rocm-gfx1152-builder docker/gfx1152/

docker run -d --name ort-builder \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp/build-home \
  -v "$(pwd)":"$(pwd)" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video | cut -d: -f3)" \
  onnxruntime-rocm-gfx1152-builder sleep infinity

docker exec -u root ort-builder bash -c '
  apt-get update && apt-get install -y --no-install-recommends \
    amdrocm-blas-dev amdrocm-ccl-dev amdrocm-dnn-dev amdrocm-fft-dev \
    amdrocm-hipblas-common-dev amdrocm-hipfile-dev amdrocm-llvm-dev \
    amdrocm-opencl-dev amdrocm-rand-dev amdrocm-rccl-dev \
    amdrocm-rocshmem-dev amdrocm-runtime-dev amdrocm-solver-dev amdrocm-sparse-dev
'
# ^ these should really be baked into the Dockerfile itself (a later fixup
#   commit added them there); this exec step is only needed if you built
#   from an earlier version of the image.

docker exec ort-builder bash -c '
cd '"$(pwd)"' && \
./build.sh --config Release \
  --cmake_generator Ninja \
  --build_dir '"$(pwd)"'/build-rocm \
  --use_rocm --rocm_home /opt/rocm \
  --cmake_extra_defines CMAKE_HIP_ARCHITECTURES=gfx1152 onnxruntime_USE_COMPOSABLE_KERNEL=OFF \
  --build_shared_lib --build_wheel \
  --disable_contrib_ops \
  --compile_no_warning_as_error \
  --skip_tests \
  --parallel 8
'
```

Resulting wheel: `build-rocm/Release/dist/onnxruntime_rocm-1.22.2-<tag>-linux_x86_64.whl`.

Verified end-to-end: installed this wheel, ran Docling's ONNX-backed
layout model (RT-DETR) through `ROCMExecutionProvider` on a real AMD Ryzen
AI 7 PRO 350 (Radeon 860M, `gfx1152`) GPU. `ROCMExecutionProvider` was
selected, no crash, correct output.

## Gotchas hit along the way (kept here so nobody re-derives them)

- **CA cert ordering**: `apt-get update` against the HTTPS ROCm repos
  fails with `SSL routines::certificate verify failed` if `ca-certificates`
  isn't installed *before* the repo files are added — install it in its
  own layer first.
- **Missing dev packages**: `amdgpu-install`'s package selection (or a
  hand-picked subset of `amdrocm-*` packages) can miss `pkg-config`,
  `libdrm-dev`, and `hiprand`/other math-library `-dev` packages needed by
  `onnxruntime_providers_rocm.cmake`'s own `find_package` calls. See the
  full `-dev` package list in the Dockerfile.
- **`Python_EXECUTABLE` pointing outside any mounted path**: if you bind
  a venv into the container whose interpreter is itself a symlink to
  somewhere outside the mount (e.g. `uv`-managed venvs symlink to
  `~/.local/share/uv/python/...`), that symlink dangles inside the
  container and every Python-driven codegen step (`gen_proto.py`, etc.)
  fails with a misleading exit code 127 that looks like a build race —
  it isn't. Mount the interpreter's real target too, or use the
  container's own Python.
- **Wheel Python tag mismatch**: the build uses whatever `python3`
  resolves to on `PATH` at invocation time for `Python_EXECUTABLE`, which
  determines the wheel's `cpXXX` tag. Point `PATH` at the interpreter of
  whatever venv you'll actually install the wheel into, not the
  container's default system Python.
- **`ModuleNotFoundError: No module named 'setuptools'`** at the final
  `setup.py bdist_wheel` step if the build venv doesn't have it explicitly
  installed (already fixed in this Dockerfile).
