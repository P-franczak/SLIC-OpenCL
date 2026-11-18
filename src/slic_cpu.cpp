
#include "slic_cpu.h"

// #include <iostream>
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
    const int pixel_count = width * height;

    // --------------------------------------------
    // 1. Wykrywanie komponentów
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

        // BFS po pikselach o tej samej etykiecie.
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
            component_size > component_sizes[it->second])
        {
            largest_component[original_label] = cid;
        }
    }

    const int num_components =
        static_cast<int>(component_sizes.size());

    // --------------------------------------------
    // 2. Budowanie grafu sąsiedztwa komponentów
    // --------------------------------------------

    // Klucz identyfikuje nieuporządkowaną parę komponentów.
    std::unordered_map<uint64_t, int> boundary_counts;

    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            const int pixel = y * width + x;
            const int current = component_id[pixel];

            // Sprawdzamy tylko prawą i dolną krawędź,
            // aby nie liczyć każdej granicy dwukrotnie.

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

    // Najpierw preferujemy sąsiadów z największą
    // wspólną granicą.
    for (auto& neighbors : adjacency)
    {
        std::sort(
            neighbors.begin(),
            neighbors.end(),
            [&](const auto& a, const auto& b)
            {
                if (a.second != b.second)
                    return a.second > b.second;

                return component_sizes[a.first] >
                       component_sizes[b.first];
            }
        );
    }

    // --------------------------------------------
    // 3. Inicjalizacja korzeni
    // --------------------------------------------

    std::vector<int> assigned_label(
        num_components, -1
    );

    std::queue<int> component_queue;

    // Największy komponent każdej etykiety
    // zachowuje swoją pierwotną etykietę.
    for (const auto& entry : largest_component)
    {
        const int cid = entry.second;

        assigned_label[cid] = component_labels[cid];

        component_queue.push(cid);
    }

    // --------------------------------------------
    // 4. Rozprzestrzenianie etykiet przez BFS
    // --------------------------------------------

    while (!component_queue.empty())
    {
        const int current = component_queue.front();
        component_queue.pop();

        const int target_label = assigned_label[current];

        for (const auto& neighbor : adjacency[current])
        {
            const int next = neighbor.first;

            // Komponent został już przypisany.
            if (assigned_label[next] != -1)
                continue;

            assigned_label[next] = target_label;

            component_queue.push(next);
        }
    }

    // --------------------------------------------
    // 5. Aktualizacja etykiet pikseli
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
    // 6. Liczba końcowych superpikseli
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
    int iterations)
{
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
    // 1. Konwersja BGR -> CIELAB
    // ------------------------------------------------

    cv::Mat image_float;
    image.convertTo(image_float, CV_32FC3, 1.0 / 255.0);

    cv::Mat lab;
    cv::cvtColor(image_float, lab, cv::COLOR_BGR2Lab);

    // ------------------------------------------------
    // 2. Inicjalizacja siatki centrów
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
    // 3. Bufory etykiet i odległości
    // ------------------------------------------------

    std::vector<int> labels(pixel_count, -1);

    std::vector<float> distances(
        pixel_count,
        std::numeric_limits<float>::max());

    const float spatial_weight =
        (compactness / step) * (compactness / step);

    // ------------------------------------------------
    // 4. Iteracje SLIC
    // ------------------------------------------------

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
        // 4a. Przypisanie pikseli do centrów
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
        // 4b. Akumulacja danych klastrów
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
        // 4c. Aktualizacja centrów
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
    }

    // ------------------------------------------------
    // 5. Connectivity enforcement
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

    // ------------------------------------------------
    // 6. Wynik i pomiar czasu
    // ------------------------------------------------

    auto stop = std::chrono::high_resolution_clock::now();

    SLICResult result;

    result.labels = std::move(labels);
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
// Wizualizacja granic superpikseli
// ----------------------------------------------------

cv::Mat drawSLICBoundaries(
    const cv::Mat &image,
    const SLICResult &result)
{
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
