#include "gpu_manager.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <algorithm>
#include <utility>

namespace
{
    // OpenCL info calls first return a byte count, then fill the string buffer.
    std::string platformString(cl_platform_id p, cl_platform_info key)
    {
        size_t n = 0;
        clGetPlatformInfo(p, key, 0, nullptr, &n);
        std::string s(n ? n : 1, '\0');
        if (n)
            clGetPlatformInfo(p, key, n, &s[0], nullptr);
        if (!s.empty() && s.back() == '\0')
            s.pop_back();
        return s;
    }
    std::string deviceString(cl_device_id d, cl_device_info key)
    {
        size_t n = 0;
        clGetDeviceInfo(d, key, 0, nullptr, &n);
        std::string s(n ? n : 1, '\0');
        if (n)
            clGetDeviceInfo(d, key, n, &s[0], nullptr);
        if (!s.empty() && s.back() == '\0')
            s.pop_back();
        return s;
    }
}
std::vector<GPUDeviceInfo> discoverGPUs()
{
    // Enumerate every platform without vendor-name assumptions. A CPU-only
    // platform returns CL_DEVICE_NOT_FOUND for this GPU-only device query.
    cl_uint np = 0;
    cl_int e = clGetPlatformIDs(0, nullptr, &np);
    if (e != CL_SUCCESS || np == 0)
        return {};
    std::vector<cl_platform_id> ps(np);
    clGetPlatformIDs(np, ps.data(), nullptr);
    std::vector<GPUDeviceInfo> out;
    for (auto p : ps)
    {
        cl_uint nd = 0;
        e = clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &nd);
        if (e != CL_SUCCESS || !nd)
            continue;
        std::vector<cl_device_id> ds(nd);
        clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, ds.data(), nullptr);
        for (auto d : ds)
        {
            GPUDeviceInfo i;
            i.platform = p;
            i.device = d;
            i.platform_name = platformString(p, CL_PLATFORM_NAME);
            i.platform_vendor = platformString(p, CL_PLATFORM_VENDOR);
            i.device_name = deviceString(d, CL_DEVICE_NAME);
            i.device_vendor = deviceString(d, CL_DEVICE_VENDOR);
            i.device_version = deviceString(d, CL_DEVICE_VERSION);
            i.opencl_c_version = deviceString(d, CL_DEVICE_OPENCL_C_VERSION);
            clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(i.global_memory), &i.global_memory, nullptr);
            clGetDeviceInfo(d, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(i.max_allocation), &i.max_allocation, nullptr);
            clGetDeviceInfo(d, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(i.max_work_group), &i.max_work_group, nullptr);
            clGetDeviceInfo(d, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(i.local_memory), &i.local_memory, nullptr);
            clGetDeviceInfo(d, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, sizeof(i.max_work_item_dimensions), &i.max_work_item_dimensions, nullptr);
            i.max_work_item_sizes.resize(i.max_work_item_dimensions);
            if (i.max_work_item_dimensions)
                clGetDeviceInfo(d, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof(size_t) * i.max_work_item_sizes.size(), i.max_work_item_sizes.data(), nullptr);
            out.push_back(std::move(i));
        }
    }
    return out;
}
// Show the GPU properties used by selection and launch configuration.
void printGPUs()
{
    const auto ds = discoverGPUs();
    if (ds.empty())
    {
        std::cout << "No OpenCL GPU devices found.\n";
        return;
    }
    for (size_t n = 0; n < ds.size(); ++n)
    {
        const auto &d = ds[n];
        std::cout << "gpu:" << n << " | Platform: " << d.platform_name << " (" << d.platform_vendor << ")\n"
                  << "  Type: GPU | Device: " << d.device_name << " | Vendor: " << d.device_vendor << "\n"
                  << "  OpenCL: " << d.device_version << " | OpenCL C: " << d.opencl_c_version << "\n"
                  << "  Global memory: " << d.global_memory << " | Max allocation: " << d.max_allocation
                  << " | Local memory: " << d.local_memory << " | Max work-group: " << d.max_work_group << " | Work-item dimensions: " << d.max_work_item_dimensions << "\n";
    }
}
// Resolve gpu or gpu:N deterministically; an unavailable explicit index is an error.
GPUDeviceInfo selectGPU(const std::string &selector)
{
    // Re-discover device handles per request; there is no hidden fallback.
    const auto ds = discoverGPUs();
    if (ds.empty())
        throw std::runtime_error("No OpenCL GPU devices are available.");
    if (selector.empty() || selector == "gpu")
        return ds.front();
    if (selector.rfind("gpu:", 0) != 0)
        throw std::runtime_error("Device selector must be gpu or gpu:N.");
    size_t used = 0;
    unsigned long n;
    try
    {
        n = std::stoul(selector.substr(4), &used);
    }
    catch (...)
    {
        throw std::runtime_error("Invalid GPU index: " + selector);
    }
    if (used != selector.size() - 4 || n >= ds.size())
        throw std::runtime_error("Requested GPU index is unavailable: " + selector);
    return ds[static_cast<size_t>(n)];
}
// Read the OpenCL C program from its runtime project-relative path.
std::string loadKernelSource(const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot open OpenCL kernel: " + path);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
