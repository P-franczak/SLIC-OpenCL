# SLIC OpenCL

The application keeps the native C++ CPU reference and adds an OpenCL GPU implementation. OpenCL C 1.2 is the portability baseline. OpenCL platforms are enumerated and only `CL_DEVICE_TYPE_GPU` devices are selectable; a CPU OpenCL implementation such as PoCL is never used as a GPU fallback.

## Commands

From the project root, with CMake, OpenCL headers/loader, and OpenCV available:

```powershell
cmake -S . -B build
cmake --build build --config Release
& .\build\Release\SLIC_OpenCL.exe --list-devices
& .\build\Release\SLIC_OpenCL.exe images\rick_512x512.png 1000 10 10 --mode gpu --device gpu:0
& .\build\Release\SLIC_OpenCL.exe images\test_image.tif 1000 10 10 --mode gpu --device gpu:0
& .\build\Release\SLIC_OpenCL.exe images\rick_512x512.png 1000 10 10 --mode both --device gpu:0
```

`--mode` accepts `cpu`, `gpu`, or `both` (default `gpu`). `--device gpu` selects the first discovered GPU; `gpu:N` selects the Nth GPU across all enumerated platforms. An invalid explicit selection fails with an error. CPU mode uses the native CPU implementation. Results are saved separately as `results/slic_cpu_boundaries.png` and `results/slic_gpu_boundaries.png`.

## Implementation notes and limitations

The GPU receives the same OpenCV floating point CIELAB image and the same initial regular grid as the CPU path. Assignment checks every center against its current CPU-style rectangle, preserving candidate eligibility as centers move and preserving strict-less-than tie behavior. Connectivity enforcement remains the existing CPU BFS implementation.

Cluster accumulation uses no atomics or vendor extensions. Each work item scans the exact rectangle used by that center during assignment and computes five float sums plus a count, visiting only pixels that could have received that center. Assignment currently checks all centers for each pixel to preserve moving-center eligibility; this is O(pixel count × center count) and may be very slow on the large image. A future optimization should use a proven spatial candidate index while preserving exhaustive-equivalence guarantees.

OpenCL event profiling sums execution durations for all four kernels per iteration. Upload and download timings include host-side queue wait time around transfers. The complete GPU pipeline timer covers upload through label readback and CPU connectivity; compilation is excluded. No build, application run, benchmark, or test was performed as requested. Cross-vendor support is designed against standard OpenCL 1.2, but has not been experimentally verified on AMD, NVIDIA, or Intel hardware in this change.
