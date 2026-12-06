
#include "slic_cpu.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <vector>

#include <queue>
#include <unordered_map>
#include <numeric>
#include <cstdint>
#include <iostream>

struct SLICCenter
{
    float l, a, b;
    float x, y;
};

struct ClusterAccumulator
{
    double l = 0.0;
    double a = 0.0;
    double b = 0.0;
    double x = 0.0;
    double y = 0.0;

    int count = 0;
};


int enforceSLICConnectivity(
    std::vector<int>& labels,
    int width,
    int height,
    int* reassigned_pixels_out)
{
    // Identify all 4-connected same-label components without first modifying
    // labels. Store their pixels in a packed array for efficient rewrites.
    const int pixel_count = width * height;

    // --------------------------------------------
    // 1. Detect connected components.
    // --------------------------------------------

    std::vector<int> component_id(pixel_count, -1);

    std::vector<int> component_pixels;
    component_pixels.reserve(pixel_count);

    std::vector<int> component_offsets;
    std::vector<int> component_sizes;
    std::vector<int> component_labels;

    std::vector<int> queue;

    std::unordered_map<int, int> largest_component;

    const int dx[4] = { -1, 1, 0, 0 };
    const int dy[4] = { 0, 0, -1, 1 };

    for (int i = 0; i < pixel_count; i++)
    {
        if (component_id[i] != -1)
            continue;

        const int original_label = labels[i];

        if (original_label < 0)
            throw std::runtime_error(
                "Connectivity: unassigned pixel detected."
            );

        const int cid =
            static_cast<int>(component_sizes.size());

        const int start_offset =
            static_cast<int>(component_pixels.size());

        queue.clear();
        queue.push_back(i);

        component_id[i] = cid;

        // Breadth-first search over pixels carrying the same original label.
        for (size_t head = 0; head < queue.size(); head++)
        {
            const int pixel = queue[head];

            const int x = pixel % width;
            const int y = pixel / width;

            component_pixels.push_back(pixel);

            for (int d = 0; d < 4; d++)
            {
                const int nx = x + dx[d];
                const int ny = y + dy[d];

                if (nx < 0 || nx >= width ||
                    ny < 0 || ny >= height)
                    continue;

                const int neighbor = ny * width + nx;

                if (component_id[neighbor] != -1)
                    continue;

                if (labels[neighbor] != original_label)
                    continue;

                component_id[neighbor] = cid;
                queue.push_back(neighbor);
            }
        }

        const int component_size =
            static_cast<int>(queue.size());

        component_offsets.push_back(start_offset);
        component_sizes.push_back(component_size);
        component_labels.push_back(original_label);

        auto it = largest_component.find(original_label);

        if (it == largest_component.end() ||
            component_size > component_sizes[it->second] ||
            (component_size == component_sizes[it->second] &&
             cid < it->second))
        {
            largest_component[original_label] = cid;
        }
    }

    const int num_components =
        static_cast<int>(component_sizes.size());

    // --------------------------------------------
    // 2. Build a weighted component graph by counting shared pixel edges.
    // --------------------------------------------

    // The key identifies an unordered pair of component IDs.
    std::unordered_map<uint64_t, int> boundary_counts;

    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            const int pixel = y * width + x;
            const int current = component_id[pixel];

            // Inspect only right and lower edges so each shared boundary is
            // counted once.

            const int neighbors[2] = {
                (x + 1 < width) ? pixel + 1 : -1,
                (y + 1 < height) ? pixel + width : -1
            };

            for (int neighbor : neighbors)
            {
                if (neighbor < 0)
                    continue;

                const int other = component_id[neighbor];

                if (current == other)
                    continue;

                const uint32_t a =
                    static_cast<uint32_t>(
                        std::min(current, other)
                    );

                const uint32_t b =
                    static_cast<uint32_t>(
                        std::max(current, other)
                    );

                const uint64_t key =
                    (static_cast<uint64_t>(a) << 32) | b;

                boundary_counts[key]++;
            }
        }
    }

    std::vector<std::vector<std::pair<int, int>>> adjacency(
        num_components
    );

    for (const auto& entry : boundary_counts)
    {
        const uint64_t key = entry.first;

        const int a = static_cast<int>(key >> 32);
        const int b = static_cast<int>(
            key & 0xFFFFFFFFULL
        );

        const int boundary = entry.second;

        adjacency[a].push_back({ b, boundary });
        adjacency[b].push_back({ a, boundary });
    }

    // Prefer neighbors that share the longest boundary, then larger regions.
    for (auto& neighbors : adjacency)
    {
        std::sort(
            neighbors.begin(),
            neighbors.end(),
            [&](const auto& a, const auto& b)
            {
                if (a.second != b.second)
                    return a.second > b.second;

                if (component_sizes[a.first] != component_sizes[b.first])
                    return component_sizes[a.first] > component_sizes[b.first];
                return a.first < b.first;
            }
        );
    }

    // --------------------------------------------
    // 3. Root a multi-source traversal at each label's largest component.
    // --------------------------------------------

    std::vector<int> assigned_label(
        num_components, -1
    );

    std::queue<int> component_queue;

    // The largest component for each label keeps that original label.
    std::vector<int> roots;
    roots.reserve(largest_component.size());
    for (const auto& entry : largest_component)
        roots.push_back(entry.second);
    std::sort(roots.begin(), roots.end(), [&](int a, int b)
    {
        if (component_sizes[a] != component_sizes[b])
            return component_sizes[a] > component_sizes[b];
        return a < b;
    });
    for (int cid : roots)
    {
        assigned_label[cid] = component_labels[cid];

        component_queue.push(cid);
    }

    // --------------------------------------------
    // 4. Propagate root labels across the component graph using BFS.
    // --------------------------------------------

    while (!component_queue.empty())
    {
        const int current = component_queue.front();
        component_queue.pop();

        const int target_label = assigned_label[current];

        for (const auto& neighbor : adjacency[current])
        {
            const int next = neighbor.first;

            // This component has already received a label from a BFS root.
            if (assigned_label[next] != -1)
                continue;

            assigned_label[next] = target_label;

            component_queue.push(next);
        }
    }

    // --------------------------------------------
    // 5. Update pixel labels for components assigned to another region.
    // --------------------------------------------

    int merged_components = 0;
    int reassigned_pixels = 0;

    for (int cid = 0; cid < num_components; cid++)
    {
        const int target_label = assigned_label[cid];

        if (target_label < 0)
            throw std::runtime_error(
                "Connectivity: component was not assigned."
            );

        if (target_label == component_labels[cid])
            continue;

        merged_components++;

        const int offset = component_offsets[cid];
        const int size = component_sizes[cid];

        for (int j = 0; j < size; j++)
        {
            const int pixel = component_pixels[offset + j];

            labels[pixel] = target_label;
        }

        reassigned_pixels += size;
    }

    // --------------------------------------------
    // 6. Count distinct labels remaining after the merges.
    // --------------------------------------------

    std::unordered_map<int, bool> used_labels;

    for (int label : labels)
    {
        used_labels[label] = true;
    }

    std::cout << "\n========== CONNECTIVITY RESULTS ==========\n";

    std::cout << "Detected components: "
              << num_components << "\n";

    std::cout << "Merged components: "
              << merged_components << "\n";

    std::cout << "Reassigned pixels: "
              << reassigned_pixels << "\n";

    std::cout << "Final connected labels: "
              << used_labels.size() << "\n";

    std::cout << "==========================================\n";

    if (reassigned_pixels_out)
        *reassigned_pixels_out = reassigned_pixels;

    return static_cast<int>(used_labels.size());
}


SLICResult runSLICCPU(
    const cv::Mat &image,
    int requested_superpixels,
    float compactness,
    int iterations,
    bool capture_iterations)
{
    // This is the reference path for the OpenCL version. Keep preprocessing,
    // center ordering, distance, and empty-cluster semantics comparable.
    if (image.empty())
        throw std::runtime_error("SLIC: empty input image.");

    if (requested_superpixels <= 0 ||
        compactness <= 0.0f ||
        iterations <= 0)
    {
        throw std::runtime_error("SLIC: invalid parameters.");
    }

    const int width = image.cols;
    const int height = image.rows;
    const int pixel_count = width * height;

    auto start = std::chrono::high_resolution_clock::now();

    // ------------------------------------------------
    // 1. Normalize 8-bit BGR to float [0,1], then use OpenCV's CIELAB.
    // ------------------------------------------------

    cv::Mat image_float;
    image.convertTo(image_float, CV_32FC3, 1.0 / 255.0);

    cv::Mat lab;
    cv::cvtColor(image_float, lab, cv::COLOR_BGR2Lab);

    // ------------------------------------------------
    // 2. Round a regular nx*ny grid. sx/sy are rectangle half-widths and
    // S=sqrt(sx*sy) is the spatial scale used by the SLIC distance.
    // ------------------------------------------------

    const float initial_step =
        std::sqrt(
            static_cast<float>(pixel_count) /
            requested_superpixels);

    const int nx = std::max(
        1, static_cast<int>(std::round(width / initial_step)));

    const int ny = std::max(
        1, static_cast<int>(std::round(height / initial_step)));

    const float spacing_x = static_cast<float>(width) / nx;
    const float spacing_y = static_cast<float>(height) / ny;

    const float step = std::sqrt(spacing_x * spacing_y);

    const int num_centers = nx * ny;

    std::vector<SLICCenter> centers;
    centers.reserve(num_centers);

    for (int cy = 0; cy < ny; cy++)
    {
        for (int cx = 0; cx < nx; cx++)
        {
            const int x = std::clamp(
                static_cast<int>((cx + 0.5f) * spacing_x),
                0, width - 1);

            const int y = std::clamp(
                static_cast<int>((cy + 0.5f) * spacing_y),
                0, height - 1);

            const cv::Vec3f color = lab.at<cv::Vec3f>(y, x);

            centers.push_back({color[0],
                               color[1],
                               color[2],
                               static_cast<float>(x),
                               static_cast<float>(y)});
        }
    }

    // ------------------------------------------------
    // 3. Allocate per-pixel labels and best distances.
    // ------------------------------------------------

    std::vector<int> labels(pixel_count, -1);

    std::vector<float> distances(
        pixel_count,
        std::numeric_limits<float>::max());

    const float spatial_weight =
        (compactness / step) * (compactness / step);

    // ------------------------------------------------
    // 4. Run the requested SLIC iterations.
    // ------------------------------------------------

    std::vector<cv::Mat> iteration_labels;

    for (int iteration = 0; iteration < iterations; iteration++)
    {
        std::fill(
            labels.begin(),
            labels.end(),
            -1);

        std::fill(
            distances.begin(),
            distances.end(),
            std::numeric_limits<float>::max());

        // --------------------------------------------
        // 4a. Visit every center's clipped rectangle. Rectangles overlap, so
        // strict-minimum distance selects the label for each visited pixel.
        // --------------------------------------------

        for (int c = 0; c < num_centers; c++)
        {
            const SLICCenter &center = centers[c];

            const int x_min = std::max(
                0,
                static_cast<int>(std::floor(center.x - spacing_x)));

            const int x_max = std::min(
                width - 1,
                static_cast<int>(std::ceil(center.x + spacing_x)));

            const int y_min = std::max(
                0,
                static_cast<int>(std::floor(center.y - spacing_y)));

            const int y_max = std::min(
                height - 1,
                static_cast<int>(std::ceil(center.y + spacing_y)));

            for (int y = y_min; y <= y_max; y++)
            {
                const cv::Vec3f *row =
                    lab.ptr<cv::Vec3f>(y);

                for (int x = x_min; x <= x_max; x++)
                {
                    const cv::Vec3f &pixel = row[x];

                    const float dl = pixel[0] - center.l;
                    const float da = pixel[1] - center.a;
                    const float db = pixel[2] - center.b;

                    const float dx = x - center.x;
                    const float dy = y - center.y;

                    const float color_distance =
                        dl * dl + da * da + db * db;

                    const float spatial_distance =
                        dx * dx + dy * dy;

                    const float distance =
                        color_distance +
                        spatial_weight * spatial_distance;

                    const int index = y * width + x;

                    if (distance < distances[index])
                    {
                        distances[index] = distance;
                        labels[index] = c;
                    }
                }
            }
        }

        int unassigned_pixels = 0;

        for (int i = 0; i < pixel_count; i++)
        {
            if (labels[i] == -1)
                unassigned_pixels++;
        }

        if (iteration == iterations - 1)
        {
            std::cout << "Unassigned pixels: "
                      << unassigned_pixels << "\n";
        }

        // --------------------------------------------
        // 4b. Serial reference accumulation uses double-precision sums.
        // --------------------------------------------

        std::vector<ClusterAccumulator> accumulators(
            num_centers);

        for (int y = 0; y < height; y++)
        {
            const cv::Vec3f *row =
                lab.ptr<cv::Vec3f>(y);

            for (int x = 0; x < width; x++)
            {
                const int index = y * width + x;
                const int label = labels[index];

                if (label < 0)
                    continue;

                const cv::Vec3f &pixel = row[x];

                auto &acc = accumulators[label];

                acc.l += pixel[0];
                acc.a += pixel[1];
                acc.b += pixel[2];

                acc.x += x;
                acc.y += y;

                acc.count++;
            }
        }

        // --------------------------------------------
        // 4c. Replace nonempty centers by their means; preserve empty centers.
        // --------------------------------------------

        for (int c = 0; c < num_centers; c++)
        {
            const auto &acc = accumulators[c];

            if (acc.count == 0)
                continue;

            const double inv_count =
                1.0 / acc.count;

            centers[c].l =
                static_cast<float>(acc.l * inv_count);

            centers[c].a =
                static_cast<float>(acc.a * inv_count);

            centers[c].b =
                static_cast<float>(acc.b * inv_count);

            centers[c].x =
                static_cast<float>(acc.x * inv_count);

            centers[c].y =
                static_cast<float>(acc.y * inv_count);
        }

        // Save the label map after this iteration for GUI preview.
        // Nearest-neighbor resizing preserves integer label IDs.
        if (capture_iterations)
        {
            cv::Mat label_map(height, width, CV_32S, labels.data());
            const int max_preview_width = 1600;
            const double scale = std::min(
                1.0,
                static_cast<double>(max_preview_width) / width
            );

            cv::Mat preview_labels;
            cv::resize(
                label_map,
                preview_labels,
                cv::Size(),
                scale,
                scale,
                cv::INTER_NEAREST
            );

            iteration_labels.push_back(preview_labels.clone());
        }
    }

    // ------------------------------------------------
    // 5. Enforce connected labels on the CPU.
    // ------------------------------------------------

    const auto connectivity_start = std::chrono::high_resolution_clock::now();
    int reassigned_pixels = 0;
    const int final_superpixels = enforceSLICConnectivity(
        labels,
        width,
        height,
        &reassigned_pixels
    );
    const auto connectivity_stop = std::chrono::high_resolution_clock::now();

    // Iteration snapshots intentionally remain unchanged here.
    // The connectivity-corrected result is presented separately as Final.

    // ------------------------------------------------
    // 6. Return the label map, final count, and elapsed reference time.
    // ------------------------------------------------

    auto stop = std::chrono::high_resolution_clock::now();

    SLICResult result;

    result.labels = std::move(labels);
    result.iteration_labels = std::move(iteration_labels);
    result.width = width;
    result.height = height;
    result.num_superpixels = final_superpixels;

    result.execution_time_ms =
        std::chrono::duration<double, std::milli>(
            stop - start
        ).count();
    result.connectivity_time_ms = std::chrono::duration<double, std::milli>(
        connectivity_stop - connectivity_start).count();
    result.reassigned_pixels = reassigned_pixels;

    return result;
}

// ----------------------------------------------------
// Superpixel boundary visualization.
// ----------------------------------------------------

cv::Mat drawSLICBoundaries(
    const cv::Mat &image,
    const SLICResult &result)
{
    // A pixel is drawn red when any of its four direct neighbors has a
    // different final label.
    cv::Mat output = image.clone();

    const int width = result.width;
    const int height = result.height;

    for (int y = 1; y < height - 1; y++)
    {
        for (int x = 1; x < width - 1; x++)
        {
            const int index = y * width + x;
            const int label = result.labels[index];

            if (label != result.labels[index - 1] ||
                label != result.labels[index + 1] ||
                label != result.labels[index - width] ||
                label != result.labels[index + width])
            {
                output.at<cv::Vec3b>(y, x) =
                    cv::Vec3b(0, 0, 255);
            }
        }
    }

    return output;
}
