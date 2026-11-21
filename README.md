# SLIC with OpenCL

This C++17 application keeps a native CPU SLIC reference and an OpenCL C 1.2 GPU implementation. OpenCV loads images, converts BGR input to floating-point CIELAB, and draws boundaries. OpenCL platforms are enumerated without vendor assumptions; GPU execution selects only `CL_DEVICE_TYPE_GPU` devices and never falls back to an OpenCL CPU device.

## Architecture and data flow

```mermaid
flowchart TD
    A[OpenCV loads BGR image] --> B[CPU converts BGR to float CIELAB]
    B --> C[CPU initializes regular center grid]
    C --> D[Enumerate platforms and select GPU]
    D --> E[Create context, profiling queue, program and buffers]
    B --> F[Upload packed Lab pixels]
    C --> G[Upload packed initial centers]
    E --> F
    E --> G
    F --> H[Iterative GPU SLIC kernels]
    G --> H
    H --> I[Read final row-major label map]
    I --> J[Existing CPU connectivity enforcement]
    J --> K[Boundary visualization and result file]
    H --> L[OpenCL event profiling]
    I --> M[Transfer timing]
    J --> N[Complete pipeline timing]
```

1. `main.cpp` parses positional SLIC parameters plus `--mode cpu|gpu|both`, `--device gpu|gpu:N`, and `--list-devices`; it loads the BGR image with OpenCV.
2. Both SLIC implementations convert the image to normalized `CV_32FC3` then call `cv::cvtColor(..., COLOR_BGR2Lab)`. The GPU path creates the same regular center grid as the CPU reference.
3. The GPU path discovers platforms/devices, selects a GPU, creates one context and an in-order profiling command queue, compiles the `.cl` source at runtime for OpenCL C 1.2, and allocates device buffers.
4. Lab values and the initial centers are uploaded once. Each iteration enqueues clear, assignment, accumulation, and update in order. Image, labels, sums, counts, and both center buffers stay on-device through the iterations. The two center buffers ping-pong; labels are overwritten by assignment each iteration.
5. The final label map alone is copied back. The existing CPU connectivity routine repairs disconnected labels, after which `drawSLICBoundaries` creates the visualization and `main.cpp` saves CPU and GPU results to separate files.
6. OpenCL profiling events measure each kernel. Host clocks separately measure transfers, CPU connectivity, and the complete GPU pipeline. Program compilation is outside the pipeline timer.

### Source files

| File | Responsibility |
| --- | --- |
| `src/main.cpp` | CLI, image loading, CPU/GPU/both dispatch, comparison report, output images and display. |
| `src/slic_cpu.h/.cpp` | Reference CPU SLIC, shared result type, connectivity enforcement, and boundary drawing. |
| `src/opencl_manager.h/.cpp` | GPU-only platform/device discovery, device selection/diagnostics, and runtime kernel source loading. |
| `src/slic_opencl.h/.cpp` | Host-side GPU SLIC setup, memory, kernel launches, event profiling, readback, validation and CPU connectivity call. |
| `kernels/slic_kernels.cl` | OpenCL C 1.2 iteration kernels. |
| `CMakeLists.txt` | C++17 target and OpenCL/OpenCV linkage. |

### Buffer layout

- Lab image: row-major pixels, three consecutive `float` values `[L,a,b]` per pixel; pixel `p=y*width+x` starts at `3*p`.
- Centers: five consecutive floats `[L,a,b,x,y]` per center `c`, starting at `5*c`.
- Labels: one signed 32-bit integer per row-major pixel; the value is a center index.
- Cluster sums: five floats per center in `[sumL,sumA,sumB,sumX,sumY]` order; counts are one signed integer per center.
- Two center buffers avoid in-place update hazards. Update reads the current buffer and writes the other; the host swaps handles after each iteration.

## Kernel reference

All kernels launch in one dimension with a null local work size, leaving work-group selection to the OpenCL runtime. The command queue is in-order, so the order of kernel commands provides the global synchronization between stages. There are no vendor-specific extensions or atomics.

### `clear_accumulators`

One work-item handles one center (`global_id(0) == c`) and zeros `sums[5*c..5*c+4]` and `counts[c]`. Each item owns a unique record. Clearing every iteration prevents the next assignment's statistics from being added to stale values.

### `assign_pixels`

One work-item handles one pixel `p`; row-major coordinates are `x=p%width`, `y=p/width`. It checks every center, retaining the CPU candidate rule: a center is eligible if the pixel lies within the clipped rectangle from `floor(center.x-sx)` through `ceil(center.x+sx)` and likewise for y. This exhaustive center loop preserves semantics after centers move; it is a major cost discussed below.

For each eligible center it evaluates:

```text
D² = dLab² + (compactness / S)² × dXY²
dLab² = (L-Lc)² + (a-ac)² + (b-bc)²
dXY²  = (x-xc)² + (y-yc)²
S = sqrt(sx × sy)
```

The smallest distance wins. The strict `<` comparison keeps the first center on ties, as the CPU loop does. Each item writes only `labels[p]`; if no candidate exists it writes `-1`, which host validation rejects before connectivity processing.

### `accumulate_clusters`

One work-item handles one center and scans that center's clipped assignment rectangle. For each pixel whose label equals the center index, it adds Lab channels and x/y to five local float sums and increments an integer count. It then writes one unique sums/count record. This needs no atomics and avoids concurrent writes. It visits only each center's rectangle, not the entire image for every cluster. Rectangles overlap, however, so labels and Lab values can be re-read by multiple work-items. The total number of label checks is `sum_c A_c`, where `A_c` is each clipped rectangle's area. On a regular grid with normal overlap this is on the order of a few image scans; in the worst case where many rectangles cover most of the image it is O(P*C), with P pixels and C centers.

### `update_centers`

One work-item handles one center. For a nonzero count it divides each of the five sums by the count, writing the mean record to the separate output center buffer. For an empty cluster it copies all five values from the old center, avoiding division by zero and matching CPU behavior. The host swaps the buffers after each launch.

## Device selection and commands

`gpu` selects the first GPU in platform/device enumeration order; `gpu:N` selects a zero-based index across all enumerated platforms. An unavailable explicit selection is an error. `--list-devices` reports platform/device names and vendors, OpenCL and OpenCL C versions, global/local memory, maximum allocation, maximum work-group size, and work-item dimensions. The selected device and kernel work-group limits are queried before launches; null local sizes let the implementation choose a valid grouping.

```powershell
cmake -S . -B build
cmake --build build --config Release
& .\build\Release\SLIC_OpenCL.exe --list-devices
& .\build\Release\SLIC_OpenCL.exe images\rick_512x512.png 1000 10 10 --mode gpu --device gpu:0
& .\build\Release\SLIC_OpenCL.exe images\test_image.tif 1000 10 10 --mode gpu --device gpu:0
& .\build\Release\SLIC_OpenCL.exe images\rick_512x512.png 1000 10 10 --mode both --device gpu:0
```

`--mode` defaults to `gpu`; `cpu` runs only the native reference and `both` runs both paths on the same input. Output files are `results/slic_cpu_boundaries.png` and `results/slic_gpu_boundaries.png`.

## Timing definitions

- Per-kernel totals are sums of OpenCL `CL_PROFILING_COMMAND_START/END` durations for that kernel across all iterations. Per-iteration averages divide those totals by the iteration count.
- Total kernel time is the sum of the four per-kernel event totals. It excludes host enqueue overhead and does not represent wall-clock duration by itself.
- Upload time measures the host interval around both queued writes and their completion. Download time measures the blocking label read interval after the kernels finish.
- CPU connectivity time measures `enforceSLICConnectivity` alone.
- Complete GPU pipeline time runs from just before upload through label download and CPU connectivity. It excludes image loading, CIELAB conversion, center initialization, OpenCL setup, and program compilation.
- CPU SLIC total time includes CPU CIELAB conversion, iterations, and connectivity, but excludes image loading and visualization.

## Performance observations

### Initial measurements supplied for this project

These are the initial AMD Radeon measurements supplied with the task, not measurements rerun for this documentation change:

| Image | CPU total | GPU pipeline | GPU kernel event sum | Upload | Download | CPU connectivity | Final labels | CPU/GPU agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4576 × 3827 | ~8474 ms | ~12076 ms | ~10040 ms | ~302 ms | ~54 ms | ~1527 ms | 1015 | ~98.589% after remapping |
| 512 × 512 | ~379 ms | ~214 ms | ~184 ms | not supplied | not supplied | not supplied | not supplied | ~99.9992% |

These are initial, machine-specific observations, not final benchmark claims. The supplied large-image result has the GPU pipeline slower than CPU; the small-image result has the GPU pipeline faster.

### Confirmed from source

- **Assignment performs O(P*C) center eligibility checks per iteration.** Its outer GPU mapping is one item per pixel, and each item loops over all C centers before checking rectangle eligibility. The expensive Lab/spatial distance arithmetic runs only for eligible pixel-center pairs, but the center loop itself remains exhaustive. With 17.5 million pixels and roughly one thousand centers, the rejection loop alone is a large workload.
- **Accumulation performs `sum_c A_c` label checks per iteration.** It does not scan all P pixels for every cluster; it scans each center's bounded rectangle. For evenly distributed centers, the rectangle area is about `(2*sx+2)*(2*sy+2)` before clipping, and total work is roughly a few P scans. Rectangle overlap causes repeated reads. Its worst case is O(P*C), but ordinary regular-grid geometry is much better than that bound.
- **Accumulation serializes a rectangle within each work-item.** A single work-item accumulates each cluster record, limiting parallelism within large regions. No atomic contention exists; each center has a unique output record.
- **Repeated center property loads in assignment are likely inefficient.** Neighboring pixels repeatedly read the same five-float center records. The source also tests centers in sequence per pixel, limiting direct spatial reuse. These are optimization hypotheses to verify with per-kernel times and vendor profilers.
- **Transfers are not repeated per iteration.** Only Lab and initial centers are uploaded once, and only final labels are downloaded, so transfer volume is not the obvious large-image bottleneck. Reported measurements put transfer time far below kernel time.
- **Connectivity is a measurable CPU stage.** The supplied large-image connectivity time is ~1527 ms and contributes materially to the end-to-end pipeline. Its BFS/component graph and hash maps should be profiled separately before changing it.
- **Launch count is four kernels per iteration.** At ten iterations this is forty launches. Launch overhead is likely more relevant for the small image, but must be measured separately from event durations.

### Hypotheses to profile before optimizing

Potential coalescing is favorable for assignment's Lab/label pixel indexing because adjacent global IDs access adjacent pixels. In accumulation, neighboring x values are contiguous within a row, but independent center rectangles overlap and may generate redundant reads. The runtime-selected local size is portable, but may not be optimal on every GPU. Check per-kernel timing, occupancy, memory throughput, and launch overhead with vendor-neutral event data first, then vendor profilers where available.

## Ordered next steps

1. Collect the new per-kernel totals and averages on small and large images, plus repeated runs, and preserve the CPU/GPU remapped agreement metric.
2. Confirm whether `assign_pixels` dominates. If it does, design a spatial candidate index that accounts for moving centers and prove it does not omit any CPU-eligible center before replacing the exhaustive loop.
3. If accumulation is material, benchmark portable hierarchical/tiled reductions against the current bounded-rectangle strategy; preserve the current no-atomics path as a correctness fallback.
4. Tune runtime-selected work-group sizes per kernel using queried device/kernel limits and measured data, keeping a portable default.
5. Profile CPU connectivity separately and optimize only if its end-to-end share justifies the work.
6. Recheck CPU/GPU labels, empty-cluster handling, connectivity, and results on AMD, NVIDIA, and Intel OpenCL implementations after each optimization. Cross-vendor behavior has not been experimentally verified by this documentation update.

## Experimental `gslicr` variant

The native CPU/OpenCL implementation remains available as `original`. A separately authored OpenCL 1.2 and C++ variant, `gslicr`, uses a fixed grid neighborhood and tiled cluster accumulation. It is inspired by the parallel SLIC approach described in [gSLICr](https://github.com/carlren/gSLICr) and its [paper](https://arxiv.org/abs/1509.04232); no CUDA source or vendor-specific primitive is used. The new variant deliberately has different candidate-search semantics from `original`, so CPU/GPU agreement is evaluated within `gslicr`, not between the two variants.

### `gslicr` grid and assignment semantics

The CPU and GPU share `GSLICRGrid` and center initialization in `src/slic_gslicr_common.h`. Grid columns and rows are rounded from the requested count using the same initial step calculation as `original`; actual center count is `columns * rows`. Centers start at the integer pixel at each cell center and are indexed row-major (`id = grid_y * columns + grid_x`). Each center record remains `[L,a,b,x,y]` and its ID stays fixed when its mean position changes.

For pixel `(x,y)`, the base cell is `floor(x/spacing_x), floor(y/spacing_y)`, clamped to the grid. Candidate centers are visited deterministically in ascending grid row, then column, within one cell of the base cell in each dimension. This yields at most nine candidates; image edges naturally have fewer. Strict `<` means the first candidate wins distance ties. CPU and GPU use the same candidate list and SLIC distance `dLab² + (compactness/S)²*dXY²`, with `S=sqrt(spacing_x*spacing_y)`. This is a defined new algorithm, not a claim of exact compatibility with the original rectangle search or with gSLICr internals.

### `gslicr` accumulation and correctness argument

`gslicr_tiled_accumulate` launches one 2D work-group per image tile. Each work-item loads one tile pixel's Lab values and label into dynamically sized `__local` arrays; out-of-image lanes on partial edge tiles write neutral values and still reach the barrier. Each tile computes the union of base grid cells touched by its pixels, expanded by one cell in each direction. That union is exactly a superset of the centers any tile pixel can select. The work-group reduces each such center over local tile records and writes a compact `(center ID, five sums, count)` partial record. Every pixel belongs to one tile and is counted only when its stored label matches the center ID, so overlaps between candidate regions do not duplicate pixels.

`gslicr_reduce_tiles` assigns one work-item per center. It visits tiles intersecting the center's possible base-cell neighborhood and adds the matching partial record. The range is conservatively rounded outward at cell boundaries. Each center writes one final sums/count record; no global atomics are used. Empty centers retain their old `[L,a,b,x,y]` values in both CPU and GPU update paths.

The host selects among 16×16, 16×8, 8×8, 8×4, and 4×4 tiles after checking device dimensions, device and kernel work-group limits, and local-memory demand (16 bytes per tile pixel for three local floats plus one local int). The tile's maximum candidate-slot count is computed from actual image/grid geometry. Partial buffers store center IDs, five float sums, and integer counts; their sizes are overflow-checked and checked against per-allocation and reported global-memory limits. If no candidate tile shape fits, the GPU path reports an error instead of choosing an unsafe size.

GPU partial sums use float while the CPU reference accumulates in double before storing float centers. Reduction order also differs, so small CPU/GPU center and label differences can occur. The `both` mode reports label differences and remapped agreement both before and after the shared CPU connectivity pass, empty and unassigned pixels, superpixel counts before/after connectivity, and mean/max spatial center deviation. These are validation diagnostics, not evidence of bitwise equivalence.

### `gslicr` command examples

```powershell
& .\build\Release\SLIC_OpenCL.exe images\rick_512x512.png 1000 10 10 --algorithm gslicr --mode both --device gpu:0
& .\build\Release\SLIC_OpenCL.exe images\test_image.tif 1000 10 10 --algorithm gslicr --mode both --device gpu:0
& .\build\Release\SLIC_OpenCL.exe images\rick_512x512.png 1000 10 10 --algorithm original --mode both --device gpu:0
```

The existing `original` CLI and output names remain available. `gslicr` writes `results/slic_gslicr_cpu_boundaries.png` and `results/slic_gslicr_gpu_boundaries.png`. Its GPU report separates initialization, clear, assignment, tiled accumulation, final reduction, update, H2D, D2H, CPU connectivity, and complete upload-through-connectivity pipeline time. Event totals and per-iteration averages are shown for iterative kernels.

The tiled method is justified by the fixed 3×3 candidate rule: the tile's expanded cell rectangle contains every possible assigned label, while per-pixel label checks prevent overlap duplication. Before relying on it for results, run CPU/GPU comparison on small images, odd dimensions, one-row/one-column images, requested counts that produce sparse or dense grids, and the supplied large image. This implementation has not been built or run as part of this addition; the validation commands above are for the project owner to execute.
