#include "slic_cpu.h"
#include "slic_opencl.h"
#include "slic_gslicr_cpu.h"
#include "slic_gslicr_opencl.h"
#include "opencl_manager.h"

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
struct AgreementMetrics
{
    size_t direct_different = 0;
    size_t bijective_different = 0;
    size_t many_to_one_different = 0;
    double direct_percent = 0.0;
    double bijective_percent = 0.0;
    double many_to_one_percent = 0.0;
};

AgreementMetrics compareLabelMaps(const std::vector<int>& cpu,
                                  const std::vector<int>& gpu)
{
    if (cpu.size() != gpu.size() || cpu.empty())
        throw std::runtime_error("Cannot compare label maps with different or empty sizes.");
    int label_count = 1;
    for (size_t i = 0; i < cpu.size(); ++i)
    {
        if (cpu[i] < 0 || gpu[i] < 0)
            throw std::runtime_error("Cannot compare maps containing invalid labels.");
        label_count = std::max(label_count, std::max(cpu[i], gpu[i]) + 1);
    }
    std::vector<std::vector<int64_t>> overlap(label_count,
                                               std::vector<int64_t>(label_count, 0));
    AgreementMetrics result;
    for (size_t i = 0; i < cpu.size(); ++i)
    {
        ++overlap[gpu[i]][cpu[i]];
        if (cpu[i] != gpu[i]) ++result.direct_different;
    }

    // Preserve the previous independent best-overlap report as a clearly
    // named many-to-one score (several GPU labels may choose one CPU label).
    int64_t many_to_one_matches = 0;
    for (int g = 0; g < label_count; ++g)
    {
        int64_t best = 0;
        for (int c = 0; c < label_count; ++c) best = std::max(best, overlap[g][c]);
        many_to_one_matches += best;
    }
    result.many_to_one_different = cpu.size() - size_t(many_to_one_matches);

    // Hungarian assignment on negative overlap maximizes total matches under
    // a one-to-one CPU/GPU label permutation. Ascending column traversal makes
    // equal-cost assignments deterministic.
    const int n = label_count;
    const int64_t inf = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> u(n + 1, 0), v(n + 1, 0), min_value(n + 1);
    std::vector<int> matching(n + 1, 0), way(n + 1, 0);
    for (int i = 1; i <= n; ++i)
    {
        matching[0] = i;
        int j0 = 0;
        std::fill(min_value.begin(), min_value.end(), inf);
        std::vector<bool> used(n + 1, false);
        do
        {
            used[j0] = true;
            const int i0 = matching[j0];
            int j1 = 0;
            int64_t delta = inf;
            for (int j = 1; j <= n; ++j)
            {
                if (used[j]) continue;
                const int64_t cost = -overlap[i0 - 1][j - 1];
                const int64_t current = cost - u[i0] - v[j];
                if (current < min_value[j]) { min_value[j] = current; way[j] = j0; }
                if (min_value[j] < delta) { delta = min_value[j]; j1 = j; }
            }
            for (int j = 0; j <= n; ++j)
            {
                if (used[j]) { u[matching[j]] += delta; v[j] -= delta; }
                else min_value[j] -= delta;
            }
            j0 = j1;
        } while (matching[j0] != 0);
        do
        {
            const int j1 = way[j0];
            matching[j0] = matching[j1];
            j0 = j1;
        } while (j0 != 0);
    }
    int64_t bijective_matches = 0;
    for (int j = 1; j <= n; ++j)
        if (matching[j] != 0)
            bijective_matches += overlap[matching[j] - 1][j - 1];
    result.bijective_different = cpu.size() - size_t(bijective_matches);
    result.direct_percent = 100.0 * double(cpu.size() - result.direct_different) / cpu.size();
    result.bijective_percent = 100.0 * double(cpu.size() - result.bijective_different) / cpu.size();
    result.many_to_one_percent = 100.0 * double(cpu.size() - result.many_to_one_different) / cpu.size();
    return result;
}

void printOriginalGPUProfile(const SLICGPUResult& gpu)
{
    const auto print_kernel = [&](const char* name, double total)
    {
        std::cout << name << ":\n    Total: " << total
                  << " ms\n    Average per iteration: "
                  << total / gpu.iterations << " ms\n\n";
    };
    std::cout << "========== OPENCL KERNEL PROFILING ==========\n\n";
    print_kernel("clear_accumulators", gpu.clear_time_ms);
    print_kernel("assign_pixels", gpu.assign_time_ms);
    print_kernel("accumulate_clusters", gpu.accumulate_time_ms);
    print_kernel("update_centers", gpu.update_time_ms);
    std::cout << "Total kernel execution: " << gpu.kernel_time_ms << " ms\n"
              << "=============================================\n";
}

void printGSLICRProfile(const GSLICRGPUResult& gpu)
{
    const auto print_kernel = [&](const char* name, double total)
    {
        std::cout << name << ":\n    Total: " << total
                  << " ms\n    Average per iteration: "
                  << total / gpu.iterations << " ms\n\n";
    };
    std::cout << "========== GSLICR OPENCL PROFILING ==========\n\n"
              << "Tile: " << gpu.tile_width << " x " << gpu.tile_height << "\n\n";
    print_kernel("clear_accumulators", gpu.clear_time_ms);
    print_kernel("assign_pixels", gpu.assign_time_ms);
    print_kernel("tiled_accumulate", gpu.tiled_accumulate_time_ms);
    print_kernel("final_reduce", gpu.final_reduce_time_ms);
    print_kernel("update_centers", gpu.update_time_ms);
    std::cout << "Total kernel execution: " << gpu.kernel_time_ms << " ms\n"
              << "\n========== GSLICR STAGE TIMINGS ==========\n"
              << "One-time/setup: Lab preprocessing " << gpu.lab_preprocessing_time_ms
              << " ms | grid/centers " << gpu.grid_initialization_time_ms
              << " ms | device discovery " << gpu.device_discovery_time_ms
              << " ms | context/queue " << gpu.context_queue_time_ms
              << " ms | kernel compilation " << gpu.kernel_compilation_time_ms
              << " ms | kernel objects " << gpu.kernel_object_creation_time_ms
              << " ms | buffer allocation " << gpu.buffer_allocation_time_ms
              << " ms | kernel configuration " << gpu.kernel_configuration_time_ms << " ms\n"
              << "Existing initialization total: " << gpu.initialization_time_ms << " ms\n"
              << "OpenCL device setup (discovery through configuration): "
              << gpu.device_setup_time_ms << " ms\n"
              << "Image pipeline: H2D " << gpu.upload_time_ms << " ms | assignment "
              << gpu.assign_time_ms << " ms | tiled accumulation "
              << gpu.tiled_accumulate_time_ms << " ms | final reduction "
              << gpu.final_reduce_time_ms << " ms | center update " << gpu.update_time_ms
              << " ms | D2H " << gpu.download_time_ms << " ms | connectivity "
              << gpu.connectivity_time_ms << " ms\n"
              << "Total pipeline time: " << gpu.pipeline_time_ms << " ms\n"
              << "Image processing time (Lab/grid + pipeline): "
              << gpu.image_processing_time_ms << " ms\n"
              << "Total execution time (setup + pipeline): " << gpu.execution_time_ms << " ms\n"
              << "===========================================\n";
}

void printAgreement(const char* stage, const AgreementMetrics& metrics)
{
    std::cout << "  " << stage << " label comparison:\n"
              << "    Direct differences: " << metrics.direct_different
              << " | direct agreement: " << metrics.direct_percent << "%\n"
              << "    Bijective remapped differences: " << metrics.bijective_different
              << " | agreement: " << metrics.bijective_percent << "%\n"
              << "    Many-to-one remapped differences: " << metrics.many_to_one_different
              << " | agreement: " << metrics.many_to_one_percent << "%\n";
}

void printIterationDiagnostics(const char* side,
                               const std::vector<GSLICRIterationDiagnostic>& diagnostics)
{
    for (const auto& d : diagnostics)
        std::cout << "  " << side << " iteration " << d.iteration
                  << ": count sum=" << d.counter_sum << ", pixels=" << d.pixel_count
                  << ", difference=" << d.counter_difference
                  << ", empty clusters=" << d.empty_clusters
                  << ", invalid IDs=" << d.invalid_ids
                  << ", unassigned=" << d.unassigned_pixels
                  << ", histogram/count mismatches=" << d.histogram_mismatches << "\n";
}

void printValidation(const char* name, const GSLICRCPUResult& cpu,
                     const GSLICRGPUResult& gpu)
{
    const AgreementMetrics before = compareLabelMaps(cpu.labels_before_connectivity,
                                                      gpu.labels_before_connectivity);
    const AgreementMetrics after = compareLabelMaps(cpu.labels, gpu.labels);
    std::cout << name << " CPU/GPU validation:\n";
    printAgreement("Before connectivity", before);
    printAgreement("After connectivity", after);
    std::cout << "  Different-pixel count (direct IDs): before=" << before.direct_different
              << ", after=" << after.direct_different << " / " << cpu.labels.size() << "\n"
              << "  Centers: " << cpu.initialized_centers << " | CPU/GPU empty clusters: "
              << cpu.empty_clusters << "/" << gpu.empty_clusters << "\n"
              << "  Superpixels before connectivity: " << cpu.superpixels_before_connectivity
              << "/" << gpu.superpixels_before_connectivity << " (CPU/GPU)\n"
              << "  Superpixels after connectivity: " << cpu.num_superpixels
              << "/" << gpu.num_superpixels << " (CPU/GPU)\n"
              << "  Unassigned pixels: " << cpu.unassigned_pixels
              << "/" << gpu.unassigned_pixels << " (CPU/GPU)\n";
    if (cpu.centers.size() == gpu.centers.size() && !cpu.centers.empty())
    {
        double sum_spatial = 0.0, max_spatial = 0.0;
        for (size_t c = 0; c < cpu.centers.size() / 5; ++c)
        {
            const double dx = cpu.centers[c * 5 + 3] - gpu.centers[c * 5 + 3];
            const double dy = cpu.centers[c * 5 + 4] - gpu.centers[c * 5 + 4];
            const double distance = std::sqrt(dx * dx + dy * dy);
            sum_spatial += distance;
            max_spatial = std::max(max_spatial, distance);
        }
        std::cout << "  Center spatial deviation: mean "
                  << sum_spatial / (cpu.centers.size() / 5)
                  << " px, max " << max_spatial << " px\n";
    }
}
}

int main(int argc, char** argv)
{
    try
    {
        std::string image_path, mode = "gpu", algorithm = "original", device = "gpu";
        bool display = true;
        bool validate = false;
        int requested = 1000, iterations = 10;
        float compactness = 10.0f;
        std::vector<std::string> positional;
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--no-display")
            {
                display = false;
                continue;
            }
            if (arg == "--validate")
            {
                validate = true;
                continue;
            }
            if (arg == "--list-devices")
            {
                printOpenCLGPUs();
                return 0;
            }
            if (arg == "--device" || arg == "--mode" || arg == "--algorithm")
            {
                if (++i >= argc) throw std::runtime_error("Missing value after " + arg);
                if (arg == "--device") device = argv[i];
                else if (arg == "--mode") mode = argv[i];
                else algorithm = argv[i];
            }
            else if (arg.rfind("--device=", 0) == 0) device = arg.substr(9);
            else if (arg.rfind("--mode=", 0) == 0) mode = arg.substr(7);
            else if (arg.rfind("--algorithm=", 0) == 0) algorithm = arg.substr(12);
            else if (arg.rfind("--", 0) == 0) throw std::runtime_error("Unknown option: " + arg);
            else positional.push_back(arg);
        }
        if (positional.empty())
        {
            std::cout << "Usage: SLIC_OpenCL <image_path> [num_superpixels] [compactness] [iterations] "
                         "[--algorithm original|gslicr] [--mode cpu|gpu|both] [--device gpu|gpu:N]\n"
                         "       [--validate] [--no-display]\n"
                         "       SLIC_OpenCL --list-devices\n";
            return 1;
        }
        image_path = positional[0];
        if (positional.size() > 1) requested = std::stoi(positional[1]);
        if (positional.size() > 2) compactness = std::stof(positional[2]);
        if (positional.size() > 3) iterations = std::stoi(positional[3]);
        if (positional.size() > 4) throw std::runtime_error("Too many positional arguments.");
        if (mode != "cpu" && mode != "gpu" && mode != "both")
            throw std::runtime_error("--mode must be cpu, gpu or both.");
        if (algorithm != "original" && algorithm != "gslicr")
            throw std::runtime_error("--algorithm must be original or gslicr.");

        const cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);
        if (image.empty()) throw std::runtime_error("Cannot load image: " + image_path);
        std::cout << "Algorithm: " << algorithm << " | Image: " << image.cols << " x " << image.rows
                  << "\nRequested superpixels: " << requested << " | Compactness: " << compactness
                  << " | Iterations: " << iterations << "\n";
        std::filesystem::create_directories("results");

        if (algorithm == "original")
        {
            SLICResult cpu;
            SLICGPUResult gpu;
            if (mode == "cpu" || mode == "both")
            {
                cpu = runSLICCPU(image, requested, compactness, iterations);
                const cv::Mat boundaries = drawSLICBoundaries(image, cpu);
                if (!cv::imwrite("results/slic_cpu_boundaries.png", boundaries))
                    throw std::runtime_error("Cannot save CPU result.");
                std::cout << "Original CPU total: " << cpu.execution_time_ms
                          << " ms | connectivity: " << cpu.connectivity_time_ms
                          << " ms | connected superpixels: " << cpu.num_superpixels << "\n";
            }
            if (mode == "gpu" || mode == "both")
            {
                gpu = runSLICOpenCL(image, requested, compactness, iterations, device);
                const cv::Mat boundaries = drawSLICBoundaries(image, gpu);
                if (!cv::imwrite("results/slic_gpu_boundaries.png", boundaries))
                    throw std::runtime_error("Cannot save GPU result.");
                printOriginalGPUProfile(gpu);
                std::cout << "H2D: " << gpu.upload_time_ms << " ms | D2H: " << gpu.download_time_ms
                          << " ms | CPU connectivity: " << gpu.connectivity_time_ms
                          << " ms | Complete GPU pipeline: " << gpu.pipeline_time_ms << " ms\n";
                if (mode == "both")
                {
                    printAgreement("Original (after connectivity)",
                                   compareLabelMaps(cpu.labels, gpu.labels));
                }
            }
            if (display)
            {
                cv::imshow("Input image", image);
                if (mode == "cpu" || mode == "both") cv::imshow("Original SLIC CPU", drawSLICBoundaries(image, cpu));
                if (mode == "gpu" || mode == "both") cv::imshow("Original SLIC GPU", drawSLICBoundaries(image, gpu));
            }
        }
        else
        {
            GSLICRCPUResult cpu;
            GSLICRGPUResult gpu;
            const bool compare = mode == "both";
            if (mode == "cpu" || compare)
            {
                cpu = runSLICGSLICRCPU(image, requested, compactness, iterations,
                                       compare, validate);
                const cv::Mat boundaries = drawSLICBoundaries(image, cpu);
                if (!cv::imwrite("results/slic_gslicr_cpu_boundaries.png", boundaries))
                    throw std::runtime_error("Cannot save gslicr CPU result.");
                std::cout << "gslicr CPU total: " << cpu.execution_time_ms
                          << " ms | image processing: " << cpu.image_processing_time_ms
                          << " ms | Lab preprocessing: " << cpu.lab_preprocessing_time_ms
                          << " ms | grid/center initialization: " << cpu.grid_initialization_time_ms
                          << " ms | assignment: " << cpu.assignment_time_ms
                          << " ms | accumulation: " << cpu.accumulation_time_ms
                          << " ms | center update: " << cpu.center_update_time_ms
                          << " ms | connectivity: " << cpu.connectivity_time_ms
                          << " ms | centers: " << cpu.initialized_centers
                          << " | empty: " << cpu.empty_clusters
                          << " | before/after connectivity: " << cpu.superpixels_before_connectivity
                          << "/" << cpu.num_superpixels << "\n";
                if (validate) printIterationDiagnostics("CPU", cpu.iteration_diagnostics);
            }
            if (mode == "gpu" || compare)
            {
                gpu = runSLICGSLICROpenCL(image, requested, compactness, iterations,
                                          device, compare, validate);
                const cv::Mat boundaries = drawSLICBoundaries(image, gpu);
                if (!cv::imwrite("results/slic_gslicr_gpu_boundaries.png", boundaries))
                    throw std::runtime_error("Cannot save gslicr GPU result.");
                printGSLICRProfile(gpu);
                std::cout << "gslicr GPU labels: centers " << gpu.initialized_centers
                          << " | empty clusters: " << gpu.empty_clusters
                          << " | before/after connectivity: " << gpu.superpixels_before_connectivity
                          << "/" << gpu.num_superpixels
                          << " | unassigned pixels: " << gpu.unassigned_pixels
                          << " | reassigned pixels: " << gpu.reassigned_pixels << "\n";
                if (validate) printIterationDiagnostics("GPU", gpu.iteration_diagnostics);
                if (compare) printValidation("gslicr", cpu, gpu);
            }
            if (display)
            {
                cv::imshow("Input image", image);
                if (mode == "cpu" || compare) cv::imshow("gslicr SLIC CPU", drawSLICBoundaries(image, cpu));
                if (mode == "gpu" || compare) cv::imshow("gslicr SLIC GPU", drawSLICBoundaries(image, gpu));
            }
        }
        if (display) cv::waitKey(0);
    }
    catch (const std::exception& error)
    {
        std::cerr << "ERROR: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
