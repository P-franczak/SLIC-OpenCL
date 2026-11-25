#include "gslicr_opencl.h"
#include "gslicr_common.h"
#include "gpu_manager.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#define GSCL_CHECK(call)                                                                                           \
    do                                                                                                             \
    {                                                                                                              \
        cl_int status_ = (call);                                                                                   \
        if (status_ != CL_SUCCESS)                                                                                 \
            throw std::runtime_error(std::string(#call) + " failed with OpenCL error " + std::to_string(status_)); \
    } while (0)

namespace
{
    using Clock = std::chrono::steady_clock;
    double milliseconds(Clock::time_point a, Clock::time_point b)
    {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    // Event tags associate OpenCL profiling events with their kernel stages.
enum class GSKernel : size_t
    {
        Clear,
        Assign,
        TileAccum,
        ParallelAccum,
        Reduce,
        Update
    };
    struct OwnedEvents
    {
        struct Entry
        {
            cl_event event;
            GSKernel kernel;
        };
        std::vector<Entry> entries;
        void add(cl_event event, GSKernel kernel) { entries.push_back({event, kernel}); }
        void release()
        {
            for (const Entry &entry : entries)
                if (entry.event)
                    clReleaseEvent(entry.event);
            entries.clear();
        }
        ~OwnedEvents() { release(); }
    };

    // RAII owner releases OpenCL handles after normal completion or setup errors.
struct CLObjects
    {
        cl_context context = nullptr;
        cl_command_queue queue = nullptr;
        cl_program program = nullptr;
        cl_kernel clear = nullptr, assign = nullptr, tiled = nullptr, tiled_parallel = nullptr, reduce = nullptr, update = nullptr;
        cl_mem lab = nullptr, centers[2]{nullptr, nullptr}, labels = nullptr;
        cl_mem sums = nullptr, counts = nullptr, partial_ids = nullptr, tile_status = nullptr;
        cl_mem partial_sums = nullptr, partial_counts = nullptr;
        ~CLObjects()
        {
            for (cl_mem m : {lab, centers[0], centers[1], labels, sums, counts,
                             partial_ids, partial_sums, partial_counts, tile_status})
                if (m)
                    clReleaseMemObject(m);
            for (cl_kernel k : {clear, assign, tiled, tiled_parallel, reduce, update})
                if (k)
                    clReleaseKernel(k);
            if (program)
                clReleaseProgram(program);
            if (queue)
                clReleaseCommandQueue(queue);
            if (context)
                clReleaseContext(context);
        }
    };

    size_t checkedProduct(size_t a, size_t b, const char *description)
    {
        if (b && a > std::numeric_limits<size_t>::max() / b)
            throw std::runtime_error(std::string("gslicr: size overflow calculating ") + description);
        return a * b;
    }

    size_t kernelLimit(cl_kernel kernel, cl_device_id device)
    {
        size_t limit = 0;
        GSCL_CHECK(clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                                            sizeof(limit), &limit, nullptr));
        return limit;
    }

    // Select a tile only after checking device, kernel, and local-memory limits.
struct TileShape
    {
        int width, height;
        size_t slot_capacity;
    };
    TileShape chooseTile(const GPUDeviceInfo &device, cl_kernel tiled_kernel,
                         int width, int height, const GSLICRGrid &grid, bool parallel = false)
    {
        const std::array<std::pair<int, int>, 5> options{{{16, 16}, {16, 8}, {8, 8}, {8, 4}, {4, 4}}};
        const size_t wg_limit = std::min(device.max_work_group, kernelLimit(tiled_kernel, device.device));
        for (const auto &option : options)
        {
            const int tw = option.first, th = option.second;
            const size_t threads = size_t(tw) * th;
            const size_t local_bytes = threads * (parallel ? (5 * sizeof(float) + sizeof(int)) : (3 * sizeof(float) + sizeof(int)));
            if (device.max_work_item_sizes.size() < 2 ||
                size_t(tw) > device.max_work_item_sizes[0] ||
                size_t(th) > device.max_work_item_sizes[1] ||
                threads > wg_limit || local_bytes > device.local_memory)
                continue;
            const size_t slots = gslicrTileSlotCapacity(width, height, tw, th, grid);
            if (slots > size_t(std::numeric_limits<int>::max()))
                continue;
            return {tw, th, slots};
        }
        throw std::runtime_error("gslicr: device limits cannot support even a 4x4 tiled work-group.");
    }

    void setArg(cl_kernel kernel, cl_uint index, size_t size, const void *value)
    {
        GSCL_CHECK(clSetKernelArg(kernel, index, size, value));
    }
}

// GPU stages: setup, upload, ordered iterations, event profiling, readback, connectivity.
GSLICRGPUResult runGSLICRGPU(const cv::Mat &image, int requested_superpixels,
                             float compactness, int iterations,
                             const std::string &device_selector,
                             bool capture_pre_connectivity,
                             bool validate_each_iteration,
                             const std::string &accumulation_variant)
{
    if (image.empty() || compactness <= 0.0f || iterations <= 0)
        throw std::runtime_error("gslicr GPU: invalid image or SLIC parameters.");
    if (accumulation_variant != "reference" && accumulation_variant != "parallel")
        throw std::runtime_error("gslicr: accumulation variant must be reference or parallel.");
    const auto total_start = Clock::now();
    const int width = image.cols, height = image.rows;
    const size_t pixel_count = size_t(width) * height;
    if (pixel_count > size_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("gslicr: image exceeds 32-bit pixel indexing.");

    const auto lab_start = Clock::now();
    cv::Mat image_float, lab;
    image.convertTo(image_float, CV_32FC3, 1.0 / 255.0);
    cv::cvtColor(image_float, lab, cv::COLOR_BGR2Lab);
    const auto lab_stop = Clock::now();
    const auto grid_start = Clock::now();
    const GSLICRGrid grid = makeGSLICRGrid(width, height, requested_superpixels);
    const std::vector<float> initial_centers = initializeGSLICRCenters(lab, grid);
    const float spatial_weight = (compactness / grid.nominal_step) *
                                 (compactness / grid.nominal_step);
    const auto grid_stop = Clock::now();

    // Enumerate and select a GPU without vendor-specific assumptions.
    const auto discovery_start = Clock::now();
    const GPUDeviceInfo device = selectGPU(device_selector);
    const auto discovery_stop = Clock::now();
    std::cout << "OpenCL platform: " << device.platform_name << " (" << device.platform_vendor
              << ")\nGPU device: " << device.device_name << " (" << device.device_vendor
              << ")\nOpenCL: " << device.device_version << " | OpenCL C: "
              << device.opencl_c_version << "\n";

    CLObjects cl;
    cl_int status = CL_SUCCESS;
    const auto context_start = Clock::now();
    cl.context = clCreateContext(nullptr, 1, &device.device, nullptr, nullptr, &status);
    GSCL_CHECK(status);
    cl.queue = clCreateCommandQueue(cl.context, device.device, CL_QUEUE_PROFILING_ENABLE, &status);
    GSCL_CHECK(status);
    const auto context_stop = Clock::now();
    const auto compilation_start = Clock::now();
    const std::string source = loadKernelSource("kernels/gslicr_kernels.cl");
    const char *source_ptr = source.c_str();
    const size_t source_length = source.size();
    cl.program = clCreateProgramWithSource(cl.context, 1, &source_ptr, &source_length, &status);
    GSCL_CHECK(status);
    status = clBuildProgram(cl.program, 1, &device.device, "-cl-std=CL1.2", nullptr, nullptr);
    if (status != CL_SUCCESS)
    {
        size_t log_size = 0;
        clGetProgramBuildInfo(cl.program, device.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        std::vector<char> log(log_size + 1, '\0');
        clGetProgramBuildInfo(cl.program, device.device, CL_PROGRAM_BUILD_LOG,
                              log_size, log.data(), nullptr);
        throw std::runtime_error(std::string("gslicr OpenCL build failed: ") + log.data());
    }
    const auto compilation_stop = Clock::now();
    const auto kernel_creation_start = Clock::now();
    auto createKernel = [&](const char *name)
    {
        cl_kernel kernel = clCreateKernel(cl.program, name, &status);
        GSCL_CHECK(status);
        return kernel;
    };
    cl.clear = createKernel("gslicr_clear_accumulators");
    cl.assign = createKernel("gslicr_assign_pixels");
    cl.tiled = createKernel("gslicr_tiled_accumulate");
    const bool use_parallel = accumulation_variant == "parallel";
    if (use_parallel)
        cl.tiled_parallel = createKernel("gslicr_tiled_accumulate_parallel");
    cl.reduce = createKernel("gslicr_reduce_tiles");
    cl.update = createKernel("gslicr_update_centers");
    const auto kernel_creation_stop = Clock::now();
    // Pick work sizes and validate all device allocations before creating buffers.
    const auto configuration_start = Clock::now();
    for (cl_kernel kernel : {cl.clear, cl.assign, cl.reduce, cl.update})
        if (kernelLimit(kernel, device.device) == 0)
            throw std::runtime_error("gslicr: selected GPU reports an invalid kernel work-group limit.");
    const TileShape tile = use_parallel
                               ? chooseTile(device, cl.tiled_parallel, width, height, grid, true)
                               : chooseTile(device, cl.tiled, width, height, grid);
    const int tiles_x = (width - 1) / tile.width + 1;
    const int tiles_y = (height - 1) / tile.height + 1;
    const size_t tile_count = checkedProduct(size_t(tiles_x), size_t(tiles_y), "tile count");
    if (tile_count > size_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("gslicr: tile count exceeds kernel indexing range.");
    const size_t partial_records = checkedProduct(tile_count, tile.slot_capacity, "partial records");

    const size_t lab_bytes = checkedProduct(checkedProduct(pixel_count, 3, "Lab elements"), sizeof(float), "Lab bytes");
    const size_t center_values = checkedProduct(size_t(grid.center_count), 5, "center values");
    const size_t center_bytes = checkedProduct(center_values, sizeof(float), "center bytes");
    const size_t label_bytes = checkedProduct(pixel_count, sizeof(int), "label bytes");
    const size_t sum_bytes = center_bytes;
    const size_t count_bytes = checkedProduct(size_t(grid.center_count), sizeof(int), "count bytes");
    const size_t partial_id_bytes = checkedProduct(partial_records, sizeof(int), "partial ID bytes");
    const size_t partial_sum_values = checkedProduct(partial_records, 5, "partial sum values");
    const size_t partial_sum_bytes = checkedProduct(partial_sum_values, sizeof(float), "partial sum bytes");
    const size_t partial_count_bytes = checkedProduct(partial_records, sizeof(int), "partial count bytes");
    const size_t tile_status_bytes = checkedProduct(tile_count, sizeof(int), "tile status bytes");
    const std::array<size_t, 10> allocations{{lab_bytes, center_bytes, center_bytes,
                                              label_bytes, sum_bytes, count_bytes, partial_id_bytes, partial_sum_bytes,
                                              partial_count_bytes, tile_status_bytes}};
    size_t total_allocation = 0;
    for (size_t bytes : allocations)
    {
        if (bytes > device.max_allocation)
            throw std::runtime_error("gslicr: a required buffer exceeds the device maximum allocation.");
        if (bytes > std::numeric_limits<size_t>::max() - total_allocation)
            throw std::runtime_error("gslicr: total buffer size overflow.");
        total_allocation += bytes;
    }
    if (total_allocation > device.global_memory)
        throw std::runtime_error("gslicr: requested buffers exceed device global memory.");

    const auto allocation_start = Clock::now();
    cl.lab = clCreateBuffer(cl.context, CL_MEM_READ_ONLY, lab_bytes, nullptr, &status);
    GSCL_CHECK(status);
    for (cl_mem &center_buffer : cl.centers)
    {
        center_buffer = clCreateBuffer(cl.context, CL_MEM_READ_WRITE, center_bytes, nullptr, &status);
        GSCL_CHECK(status);
    }
    cl.labels = clCreateBuffer(cl.context, CL_MEM_READ_WRITE, label_bytes, nullptr, &status);
    GSCL_CHECK(status);
    cl.sums = clCreateBuffer(cl.context, CL_MEM_READ_WRITE, sum_bytes, nullptr, &status);
    GSCL_CHECK(status);
    cl.counts = clCreateBuffer(cl.context, CL_MEM_READ_WRITE, count_bytes, nullptr, &status);
    GSCL_CHECK(status);
    cl.partial_ids = clCreateBuffer(cl.context, CL_MEM_READ_WRITE, partial_id_bytes, nullptr, &status);
    GSCL_CHECK(status);
    cl.partial_sums = clCreateBuffer(cl.context, CL_MEM_READ_WRITE, partial_sum_bytes, nullptr, &status);
    GSCL_CHECK(status);
    cl.partial_counts = clCreateBuffer(cl.context, CL_MEM_READ_WRITE, partial_count_bytes, nullptr, &status);
    GSCL_CHECK(status);
    cl.tile_status = clCreateBuffer(cl.context, CL_MEM_WRITE_ONLY, tile_status_bytes, nullptr, &status);
    GSCL_CHECK(status);
    const auto allocation_stop = Clock::now();

    const size_t tile_pixels = size_t(tile.width) * tile.height;
    if (use_parallel)
    {
        setArg(cl.tiled_parallel, 12, tile_pixels * sizeof(float), nullptr);
        setArg(cl.tiled_parallel, 13, tile_pixels * sizeof(float), nullptr);
        setArg(cl.tiled_parallel, 14, tile_pixels * sizeof(float), nullptr);
        setArg(cl.tiled_parallel, 15, tile_pixels * sizeof(float), nullptr);
        setArg(cl.tiled_parallel, 16, tile_pixels * sizeof(float), nullptr);
        setArg(cl.tiled_parallel, 17, tile_pixels * sizeof(int), nullptr);
        setArg(cl.tiled_parallel, 18, sizeof(cl_mem), &cl.tile_status);
    }
    else
    {
        setArg(cl.tiled, 14, tile_pixels * sizeof(float), nullptr);
        setArg(cl.tiled, 15, tile_pixels * sizeof(float), nullptr);
        setArg(cl.tiled, 16, tile_pixels * sizeof(float), nullptr);
        setArg(cl.tiled, 17, tile_pixels * sizeof(int), nullptr);
        setArg(cl.tiled, 18, sizeof(cl_mem), &cl.tile_status);
    }

    const auto initialization_stop = Clock::now();
    // End one-time OpenCL setup before uploading image data.
    const double kernel_configuration_time_ms = milliseconds(configuration_start, initialization_stop) -
                                                milliseconds(allocation_start, allocation_stop);
    const auto upload_start = initialization_stop;
    GSCL_CHECK(clEnqueueWriteBuffer(cl.queue, cl.lab, CL_FALSE, 0, lab_bytes,
                                    lab.ptr<float>(), 0, nullptr, nullptr));
    GSCL_CHECK(clEnqueueWriteBuffer(cl.queue, cl.centers[0], CL_FALSE, 0,
                                    center_bytes, initial_centers.data(), 0, nullptr, nullptr));
    GSCL_CHECK(clFinish(cl.queue));
    const auto upload_stop = Clock::now();

    const size_t global_pixels = pixel_count, global_centers = size_t(grid.center_count);
    const size_t global_tiles[2] = {size_t(tiles_x) * tile.width, size_t(tiles_y) * tile.height};
    const size_t local_tiles[2] = {size_t(tile.width), size_t(tile.height)};
    cl_mem current = cl.centers[0], next = cl.centers[1];
    OwnedEvents events;
    events.entries.reserve(size_t(iterations) * 5);
    std::vector<GSLICRIterationDiagnostic> iteration_diagnostics;
    if (validate_each_iteration)
        iteration_diagnostics.reserve(iterations);
    double validation_read_time_ms = 0.0;

    // The in-order queue preserves clear -> assignment -> accumulation -> reduction -> update.
    for (int iteration = 0; iteration < iterations; ++iteration)
    {
        cl_event event = nullptr;
        setArg(cl.clear, 0, sizeof(cl_mem), &cl.sums);
        setArg(cl.clear, 1, sizeof(cl_mem), &cl.counts);
        setArg(cl.clear, 2, sizeof(int), &grid.center_count);
        GSCL_CHECK(clEnqueueNDRangeKernel(cl.queue, cl.clear, 1, nullptr,
                                          &global_centers, nullptr, 0, nullptr, &event));
        events.add(event, GSKernel::Clear);

        setArg(cl.assign, 0, sizeof(cl_mem), &cl.lab);
        setArg(cl.assign, 1, sizeof(cl_mem), &current);
        setArg(cl.assign, 2, sizeof(cl_mem), &cl.labels);
        setArg(cl.assign, 3, sizeof(int), &width);
        setArg(cl.assign, 4, sizeof(int), &height);
        setArg(cl.assign, 5, sizeof(int), &grid.columns);
        setArg(cl.assign, 6, sizeof(int), &grid.rows);
        setArg(cl.assign, 7, sizeof(float), &grid.spacing_x);
        setArg(cl.assign, 8, sizeof(float), &grid.spacing_y);
        setArg(cl.assign, 9, sizeof(float), &spatial_weight);
        event = nullptr;
        GSCL_CHECK(clEnqueueNDRangeKernel(cl.queue, cl.assign, 1, nullptr,
                                          &global_pixels, nullptr, 0, nullptr, &event));
        events.add(event, GSKernel::Assign);

        const int slot_capacity = int(tile.slot_capacity);
        event = nullptr;
        if (use_parallel)
        {
            setArg(cl.tiled_parallel, 0, sizeof(cl_mem), &cl.lab);
            setArg(cl.tiled_parallel, 1, sizeof(cl_mem), &cl.labels);
            setArg(cl.tiled_parallel, 2, sizeof(cl_mem), &cl.partial_ids);
            setArg(cl.tiled_parallel, 3, sizeof(cl_mem), &cl.partial_sums);
            setArg(cl.tiled_parallel, 4, sizeof(cl_mem), &cl.partial_counts);
            setArg(cl.tiled_parallel, 5, sizeof(int), &width);
            setArg(cl.tiled_parallel, 6, sizeof(int), &height);
            setArg(cl.tiled_parallel, 7, sizeof(int), &grid.columns);
            setArg(cl.tiled_parallel, 8, sizeof(int), &grid.rows);
            setArg(cl.tiled_parallel, 9, sizeof(int), &tile.width);
            setArg(cl.tiled_parallel, 10, sizeof(int), &tile.height);
            setArg(cl.tiled_parallel, 11, sizeof(int), &slot_capacity);
            const size_t global[3] = {global_tiles[0], global_tiles[1], size_t(slot_capacity)};
            const size_t local_size[3] = {local_tiles[0], local_tiles[1], 1};
            GSCL_CHECK(clEnqueueNDRangeKernel(cl.queue, cl.tiled_parallel, 3, nullptr,
                                              global, local_size, 0, nullptr, &event));
            events.add(event, GSKernel::ParallelAccum);
        }
        else
        {
            setArg(cl.tiled, 0, sizeof(cl_mem), &cl.lab);
            setArg(cl.tiled, 1, sizeof(cl_mem), &cl.labels);
            setArg(cl.tiled, 2, sizeof(cl_mem), &cl.partial_ids);
            setArg(cl.tiled, 3, sizeof(cl_mem), &cl.partial_sums);
            setArg(cl.tiled, 4, sizeof(cl_mem), &cl.partial_counts);
            setArg(cl.tiled, 5, sizeof(int), &width);
            setArg(cl.tiled, 6, sizeof(int), &height);
            setArg(cl.tiled, 7, sizeof(int), &grid.columns);
            setArg(cl.tiled, 8, sizeof(int), &grid.rows);
            setArg(cl.tiled, 9, sizeof(float), &grid.spacing_x);
            setArg(cl.tiled, 10, sizeof(float), &grid.spacing_y);
            setArg(cl.tiled, 11, sizeof(int), &tile.width);
            setArg(cl.tiled, 12, sizeof(int), &tile.height);
            setArg(cl.tiled, 13, sizeof(int), &slot_capacity);
            GSCL_CHECK(clEnqueueNDRangeKernel(cl.queue, cl.tiled, 2, nullptr,
                                              global_tiles, local_tiles, 0, nullptr, &event));
            events.add(event, GSKernel::TileAccum);
        }

        setArg(cl.reduce, 0, sizeof(cl_mem), &cl.partial_ids);
        setArg(cl.reduce, 1, sizeof(cl_mem), &cl.partial_sums);
        setArg(cl.reduce, 2, sizeof(cl_mem), &cl.partial_counts);
        setArg(cl.reduce, 3, sizeof(cl_mem), &cl.sums);
        setArg(cl.reduce, 4, sizeof(cl_mem), &cl.counts);
        setArg(cl.reduce, 5, sizeof(int), &width);
        setArg(cl.reduce, 6, sizeof(int), &height);
        setArg(cl.reduce, 7, sizeof(int), &grid.columns);
        setArg(cl.reduce, 8, sizeof(int), &grid.rows);
        setArg(cl.reduce, 9, sizeof(float), &grid.spacing_x);
        setArg(cl.reduce, 10, sizeof(float), &grid.spacing_y);
        setArg(cl.reduce, 11, sizeof(int), &tile.width);
        setArg(cl.reduce, 12, sizeof(int), &tile.height);
        setArg(cl.reduce, 13, sizeof(int), &tiles_x);
        setArg(cl.reduce, 14, sizeof(int), &slot_capacity);
        event = nullptr;
        GSCL_CHECK(clEnqueueNDRangeKernel(cl.queue, cl.reduce, 1, nullptr,
                                          &global_centers, nullptr, 0, nullptr, &event));
        events.add(event, GSKernel::Reduce);

        // Validation mode intentionally copies labels/counts each iteration.
        // Normal execution does no such transfer; these blocking reads are
        // diagnostic-only and are included in the total pipeline wall time.
        if (validate_each_iteration)
        {
            const auto diagnostic_read_start = Clock::now();
            std::vector<int> iteration_labels(pixel_count);
            std::vector<int> iteration_counts(grid.center_count);
            GSCL_CHECK(clEnqueueReadBuffer(cl.queue, cl.labels, CL_TRUE, 0, label_bytes,
                                           iteration_labels.data(), 0, nullptr, nullptr));
            GSCL_CHECK(clEnqueueReadBuffer(cl.queue, cl.counts, CL_TRUE, 0, count_bytes,
                                           iteration_counts.data(), 0, nullptr, nullptr));
            GSLICRIterationDiagnostic diagnostic;
            diagnostic.iteration = iteration + 1;
            diagnostic.pixel_count = int64_t(pixel_count);
            std::vector<int> histogram(grid.center_count, 0);
            for (int label : iteration_labels)
            {
                if (label == -1)
                {
                    ++diagnostic.unassigned_pixels;
                    continue;
                }
                if (label < 0 || label >= grid.center_count)
                {
                    ++diagnostic.invalid_ids;
                    continue;
                }
                ++histogram[label];
            }
            for (int c = 0; c < grid.center_count; ++c)
            {
                diagnostic.counter_sum += iteration_counts[c];
                if (iteration_counts[c] == 0)
                    ++diagnostic.empty_clusters;
                if (iteration_counts[c] != histogram[c])
                    ++diagnostic.histogram_mismatches;
            }
            diagnostic.counter_difference = diagnostic.counter_sum - diagnostic.pixel_count;
            iteration_diagnostics.push_back(diagnostic);
            validation_read_time_ms += milliseconds(diagnostic_read_start, Clock::now());
        }

        setArg(cl.update, 0, sizeof(cl_mem), &cl.sums);
        setArg(cl.update, 1, sizeof(cl_mem), &cl.counts);
        setArg(cl.update, 2, sizeof(cl_mem), &current);
        setArg(cl.update, 3, sizeof(cl_mem), &next);
        setArg(cl.update, 4, sizeof(int), &grid.center_count);
        event = nullptr;
        GSCL_CHECK(clEnqueueNDRangeKernel(cl.queue, cl.update, 1, nullptr,
                                          &global_centers, nullptr, 0, nullptr, &event));
        events.add(event, GSKernel::Update);
        std::swap(current, next);
    }

    GSCL_CHECK(clFinish(cl.queue));
    // Query device timestamps only after all queued kernels have completed.
    cl_ulong event_ns[6] = {0, 0, 0, 0, 0, 0};
    for (const OwnedEvents::Entry &entry : events.entries)
    {
        cl_ulong begin = 0, end = 0;
        GSCL_CHECK(clGetEventProfilingInfo(entry.event, CL_PROFILING_COMMAND_START,
                                           sizeof(begin), &begin, nullptr));
        GSCL_CHECK(clGetEventProfilingInfo(entry.event, CL_PROFILING_COMMAND_END,
                                           sizeof(end), &end, nullptr));
        event_ns[static_cast<size_t>(entry.kernel)] += end - begin;
    }
    events.release();

    GSLICRGPUResult result;
    result.width = width;
    result.height = height;
    result.initialized_centers = grid.center_count;
    result.iterations = iterations;
    result.accumulation_variant = accumulation_variant;
    result.iteration_diagnostics = std::move(iteration_diagnostics);
    result.tile_width = tile.width;
    result.tile_height = tile.height;
    result.labels.resize(pixel_count);
    result.centers.resize(center_values);
    const auto download_start = Clock::now();
    std::vector<int> tile_errors(tile_count, 0);
    GSCL_CHECK(clEnqueueReadBuffer(cl.queue, cl.tile_status, CL_TRUE, 0,
                                   tile_status_bytes, tile_errors.data(), 0, nullptr, nullptr));
    const size_t overflow_tiles = size_t(std::count_if(tile_errors.begin(), tile_errors.end(),
                                                       [](int value)
                                                       { return value != 0; }));
    if (overflow_tiles != 0)
        throw std::runtime_error("gslicr tiled accumulation detected candidate_count > slot_capacity " +
                                 std::to_string(overflow_tiles) + " tile(s); partial writes were bounds-checked.");
    GSCL_CHECK(clEnqueueReadBuffer(cl.queue, cl.labels, CL_TRUE, 0, label_bytes,
                                   result.labels.data(), 0, nullptr, nullptr));
    GSCL_CHECK(clEnqueueReadBuffer(cl.queue, current, CL_TRUE, 0, center_bytes,
                                   result.centers.data(), 0, nullptr, nullptr));
    const auto download_stop = Clock::now();

    result.clear_time_ms = double(event_ns[static_cast<size_t>(GSKernel::Clear)]) * 1.0e-6;
    result.assign_time_ms = double(event_ns[static_cast<size_t>(GSKernel::Assign)]) * 1.0e-6;
    result.tiled_accumulate_time_ms = double(event_ns[static_cast<size_t>(GSKernel::TileAccum)]) * 1.0e-6;
    result.parallel_accumulate_time_ms = double(event_ns[static_cast<size_t>(GSKernel::ParallelAccum)]) * 1.0e-6;
    result.partial_sums_prepare_write_time_ms = result.parallel_accumulate_time_ms;
    result.final_reduce_time_ms = double(event_ns[static_cast<size_t>(GSKernel::Reduce)]) * 1.0e-6;
    result.update_time_ms = double(event_ns[static_cast<size_t>(GSKernel::Update)]) * 1.0e-6;
    const double accumulation_time_ms = use_parallel ? result.parallel_accumulate_time_ms : result.tiled_accumulate_time_ms;
    result.kernel_time_ms = result.clear_time_ms + result.assign_time_ms + accumulation_time_ms +
                            result.final_reduce_time_ms + result.update_time_ms;
    result.initialization_time_ms = milliseconds(total_start, initialization_stop);
    result.lab_preprocessing_time_ms = milliseconds(lab_start, lab_stop);
    result.grid_initialization_time_ms = milliseconds(grid_start, grid_stop);
    result.device_discovery_time_ms = milliseconds(discovery_start, discovery_stop);
    result.context_queue_time_ms = milliseconds(context_start, context_stop);
    result.kernel_compilation_time_ms = milliseconds(compilation_start, compilation_stop);
    result.kernel_object_creation_time_ms = milliseconds(kernel_creation_start, kernel_creation_stop);
    result.buffer_allocation_time_ms = milliseconds(allocation_start, allocation_stop);
    result.kernel_configuration_time_ms = kernel_configuration_time_ms;
    result.device_setup_time_ms = milliseconds(discovery_start, initialization_stop);
    result.upload_time_ms = milliseconds(upload_start, upload_stop);
    result.download_time_ms = validation_read_time_ms + milliseconds(download_start, download_stop);

    std::vector<bool> used(grid.center_count, false);
    for (int label : result.labels)
    {
        if (label < 0 || label >= grid.center_count)
            ++result.unassigned_pixels;
        else
            used[label] = true;
    }
    for (bool present : used)
        if (present)
            ++result.superpixels_before_connectivity;
    result.empty_clusters = grid.center_count - result.superpixels_before_connectivity;
    if (result.unassigned_pixels != 0)
        throw std::runtime_error("gslicr GPU produced " + std::to_string(result.unassigned_pixels) +
                                 " unassigned or invalid pixel labels.");
    if (capture_pre_connectivity)
        result.labels_before_connectivity = result.labels;

    const auto connectivity_start = Clock::now();
    int reassigned = 0;
    result.num_superpixels = enforceGSLICRConnectivity(result.labels, width, height, &reassigned);
    const auto connectivity_stop = Clock::now();
    result.reassigned_pixels = reassigned;
    result.connectivity_time_ms = milliseconds(connectivity_start, connectivity_stop);
    result.assignment_time_ms = result.assign_time_ms;
    result.accumulation_time_ms = accumulation_time_ms + result.final_reduce_time_ms;
    result.center_update_time_ms = result.update_time_ms;
    result.pipeline_time_ms = milliseconds(upload_start, connectivity_stop);
    result.execution_time_ms = milliseconds(total_start, connectivity_stop);
    result.image_processing_time_ms = milliseconds(lab_start, grid_stop) +
                                      result.pipeline_time_ms;
    return result;
}
