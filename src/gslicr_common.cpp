#include "gslicr_common.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>

// Grid geometry and center setup shared by the CPU path and OpenCL host.
GSLICRGrid makeGSLICRGrid(GSLICRGrid makeGSLICRGrid(int width, int height, int requested_centers)
{
    if (width <= 0 || height <= 0 || requested_centers <= 0)
        throw std::runtime_error("gslicr: invalid image dimensions or center count.");
    const float initial_step = std::sqrt(float(size_t(width) * size_t(height)) / requested_centers);
    GSLICRGrid grid;
    grid.columns = std::max(1, int(std::round(width / initial_step)));
    grid.rows = std::max(1, int(std::round(height / initial_step)));
    grid.spacing_x = float(width) / grid.columns;
    grid.spacing_y = float(height) / grid.rows;
    grid.nominal_step = std::sqrt(grid.spacing_x * grid.spacing_y);
    const int64_t count = int64_t(grid.columns) * grid.rows;
    if (count > std::numeric_limits<int>::max() / 5)
        throw std::runtime_error("gslicr: center grid exceeds safe 32-bit kernel indexing.");
    grid.center_count = int(count);
    return grid;
}

// Rational integer partition keeps the host and OpenCL cell choice aligned.
int gslicrGridCell(int coordinate, int pixel_extent, int cell_count)
{
    const int64_t scaled = int64_t(coordinate) * cell_count;
    return std::clamp(int(scaled / pixel_extent), 0, cell_count - 1);
}

std::vector<float> initializeGSLICRCenters(const cv::Mat& lab, const GSLICRGrid& grid)
{
    // Center IDs follow row-major grid order and remain stable between iterations.
    std::vector<float> centers(size_t(grid.center_count) * 5);
    for (int gy = 0; gy < grid.rows; ++gy)
        for (int gx = 0; gx < grid.columns; ++gx)
        {
            const int x = std::clamp(int((gx + 0.5f) * grid.spacing_x), 0, lab.cols - 1);
            const int y = std::clamp(int((gy + 0.5f) * grid.spacing_y), 0, lab.rows - 1);
            const cv::Vec3f color = lab.at<cv::Vec3f>(y, x);
            const size_t offset = size_t(gy * grid.columns + gx) * 5;
            centers[offset] = color[0]; centers[offset + 1] = color[1];
            centers[offset + 2] = color[2]; centers[offset + 3] = float(x);
            centers[offset + 4] = float(y);
        }
    return centers;
}

size_t gslicrTileSlotCapacity(int width, int height, int tile_width, int tile_height,
                              const GSLICRGrid& grid)
{
    // Conservative integer bound for every candidate center touched by a tile.
    const int64_t x_span = (int64_t(tile_width) * grid.columns + width - 1) / width + 3;
    const int64_t y_span = (int64_t(tile_height) * grid.rows + height - 1) / height + 3;
    return size_t(std::min<int64_t>(grid.columns, x_span)) *
           size_t(std::min<int64_t>(grid.rows, y_span));
}

// Connectivity repair: label components, choose deterministic roots, then merge by adjacency.
int enforceGSLICRConnectivity(int enforceGSLICRConnectivity(
    std::vector<int> &labels,
    int width,
    int height,
    int *reassigned_pixels_out)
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

    const int dx[4] = {-1, 1, 0, 0};
    const int dy[4] = {0, 0, -1, 1};

    for (int i = 0; i < pixel_count; i++)
    {
        if (component_id[i] != -1)
            continue;

        const int original_label = labels[i];

        if (original_label < 0)
            throw std::runtime_error(
                "Connectivity: unassigned pixel detected.");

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
                (y + 1 < height) ? pixel + width : -1};

            for (int neighbor : neighbors)
            {
                if (neighbor < 0)
                    continue;

                const int other = component_id[neighbor];

                if (current == other)
                    continue;

                const uint32_t a =
                    static_cast<uint32_t>(
                        std::min(current, other));

                const uint32_t b =
                    static_cast<uint32_t>(
                        std::max(current, other));

                const uint64_t key =
                    (static_cast<uint64_t>(a) << 32) | b;

                boundary_counts[key]++;
            }
        }
    }

    std::vector<std::vector<std::pair<int, int>>> adjacency(
        num_components);

    for (const auto &entry : boundary_counts)
    {
        const uint64_t key = entry.first;

        const int a = static_cast<int>(key >> 32);
        const int b = static_cast<int>(
            key & 0xFFFFFFFFULL);

        const int boundary = entry.second;

        adjacency[a].push_back({b, boundary});
        adjacency[b].push_back({a, boundary});
    }

    // Prefer neighbors that share the longest boundary, then larger regions.
    for (auto &neighbors : adjacency)
    {
        std::sort(
            neighbors.begin(),
            neighbors.end(),
            [&](const auto &a, const auto &b)
            {
                if (a.second != b.second)
                    return a.second > b.second;

                if (component_sizes[a.first] != component_sizes[b.first])
                    return component_sizes[a.first] > component_sizes[b.first];
                return a.first < b.first;
            });
    }

    // --------------------------------------------
    // 3. Root a multi-source traversal at each label's largest component.
    // --------------------------------------------

    std::vector<int> assigned_label(
        num_components, -1);

    std::queue<int> component_queue;

    // The largest component for each label keeps that original label.
    std::vector<int> roots;
    roots.reserve(largest_component.size());
    for (const auto &entry : largest_component)
        roots.push_back(entry.second);
    std::sort(roots.begin(), roots.end(), [&](int a, int b)
              {
        if (component_sizes[a] != component_sizes[b])
            return component_sizes[a] > component_sizes[b];
        return a < b; });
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

        for (const auto &neighbor : adjacency[current])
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
                "Connectivity: component was not assigned.");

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



// GPU result rendering retains the four-neighbor boundary visualization.
cv::Mat drawGSLICRBoundaries(cv::Mat drawGSLICRBoundaries(
    const cv::Mat &image,
    const GSLICRResult &result)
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


// CPU rendering marks one side of each label transition for a one-pixel line.
cv::Mat drawGSLICRBoundariesOnePixel(cv::Mat drawGSLICRBoundariesOnePixel(
    const cv::Mat &image,
    const GSLICRResult &result)
{
    cv::Mat output = image.clone();
    const int width = result.width;
    const int height = result.height;

    // Mark only the pixel before each right/down label transition. This keeps
    // a shared boundary to one pixel instead of marking both sides of it.
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            const int index = y * width + x;
            const int label = result.labels[index];
            const bool differs_right = x + 1 < width &&
                                       label != result.labels[index + 1];
            const bool differs_down = y + 1 < height &&
                                      label != result.labels[index + width];
            if (differs_right || differs_down)
                output.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 255);
        }
    }
    return output;
}
