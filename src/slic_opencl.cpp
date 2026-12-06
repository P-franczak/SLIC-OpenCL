#include "slic_opencl.h"
#include "opencl_manager.h"
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#define CL_CHECK(x) do { cl_int _e=(x); if (_e != CL_SUCCESS) throw std::runtime_error(std::string(#x) + " failed with OpenCL error " + std::to_string(_e)); } while (0)
namespace
{
  struct CLObjects
  {
    // Owns all OpenCL handles; buffers and kernels are released before their
    // parent program, queue, and context when the GPU routine exits or throws.
    cl_context c = nullptr;
    cl_command_queue q = nullptr;
    cl_program p = nullptr;
    cl_kernel clear = nullptr, assign = nullptr, accum = nullptr, update = nullptr;
    cl_mem lab = nullptr, centers[2]{nullptr, nullptr}, labels = nullptr, sums = nullptr, counts = nullptr;
    ~CLObjects()
    {
      for (auto m : {lab, centers[0], centers[1], labels, sums, counts})
        if (m)
          clReleaseMemObject(m);
      for (auto k : {clear, assign, accum, update})
        if (k)
          clReleaseKernel(k);
      if (p)
        clReleaseProgram(p);
      if (q)
        clReleaseCommandQueue(q);
      if (c)
        clReleaseContext(c);
    }
  };
  // Own all profiling events so they are released on success and exception paths.
  struct EventOwner
  {
    enum class Kernel { Clear, Assign, Accumulate, Update };
    struct Entry { cl_event event; Kernel kernel; };
    std::vector<Entry> events;
    void add(cl_event event, Kernel kernel) { events.push_back({event, kernel}); }
    void releaseAll()
    {
      for (const Entry &entry : events) if (entry.event) clReleaseEvent(entry.event);
      events.clear();
    }
    ~EventOwner() { releaseAll(); }
  };
  using Clock = std::chrono::steady_clock;
  double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
}
SLICGPUResult runSLICOpenCL(const cv::Mat &image, int requested, float compactness,
                            int iterations, const std::string &selector,
                            bool capture_iterations)
{
  // CPU-side preparation deliberately mirrors runSLICCPU: OpenCV supplies the
  // exact same normalized float CIELAB samples and regular center grid.
  if (image.empty() || requested <= 0 || compactness <= 0 || iterations <= 0)
    throw std::runtime_error("SLIC GPU: invalid image or parameters.");
  auto pipeline_start = Clock::now();
  const int w = image.cols, h = image.rows;
  const size_t np = size_t(w) * h;
  if (np > size_t(std::numeric_limits<int>::max()))
    throw std::runtime_error("Image exceeds supported OpenCL indexing range.");
  cv::Mat f, lab;
  image.convertTo(f, CV_32FC3, 1.0 / 255.0);
  cv::cvtColor(f, lab, cv::COLOR_BGR2Lab);
  const float initial = std::sqrt(float(np) / requested);
  const int nx = std::max(1, int(std::round(w / initial))), ny = std::max(1, int(std::round(h / initial)));
  const float sx = float(w) / nx, sy = float(h) / ny, step = std::sqrt(sx * sy);
  const int nc = nx * ny;
  // Each center is five consecutive floats [L,a,b,x,y]; nc is the actual grid
  // population after rounding width/step and height/step, not the request.
  std::vector<float> c0(size_t(nc) * 5);
  int ci = 0;
  for (int cy = 0; cy < ny; ++cy)
    for (int cx = 0; cx < nx; ++cx)
    {
      int x = std::clamp(int((cx + .5f) * sx), 0, w - 1), y = std::clamp(int((cy + .5f) * sy), 0, h - 1);
      auto v = lab.at<cv::Vec3f>(y, x);
      size_t o = size_t(ci++) * 5;
      c0[o] = v[0];
      c0[o + 1] = v[1];
      c0[o + 2] = v[2];
      c0[o + 3] = float(x);
      c0[o + 4] = float(y);
    }
  const auto dev = selectOpenCLGPU(selector);
  std::cout << "OpenCL platform: " << dev.platform_name << " (" << dev.platform_vendor << ")\nGPU device: " << dev.device_name << " (" << dev.device_vendor << ")\nOpenCL: " << dev.device_version << " | OpenCL C: " << dev.opencl_c_version << "\n";
  CLObjects o;
  cl_int e = 0;
  // One selected GPU owns the context. The profiling queue is in-order, which
  // preserves kernel dependencies without host synchronization per launch.
  // Restrict the context to the selected GPU; no platform-wide context can
  // accidentally make a CPU device eligible for execution.
  o.c = clCreateContext(nullptr, 1, &dev.device, nullptr, nullptr, &e);
  CL_CHECK(e);
  // Profiling enables event timestamps. The in-order queue preserves
  // dependencies without a host wait between individual kernels.
  o.q = clCreateCommandQueue(o.c, dev.device, CL_QUEUE_PROFILING_ENABLE, &e);
  CL_CHECK(e);
  // Compile the standard kernel source at runtime for the selected device.
  const auto source = readOpenCLKernel("kernels/slic_kernels.cl");
  const char *sp = source.c_str();
  size_t sl = source.size();
  o.p = clCreateProgramWithSource(o.c, 1, &sp, &sl, &e);
  CL_CHECK(e);
  // Request the portable OpenCL C 1.2 baseline and include the driver build
  // log in an exception if compilation fails.
  e = clBuildProgram(o.p, 1, &dev.device, "-cl-std=CL1.2", nullptr, nullptr);
  if (e != CL_SUCCESS)
  {
    size_t n = 0;
    clGetProgramBuildInfo(o.p, dev.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
    std::vector<char> log(n + 1);
    clGetProgramBuildInfo(o.p, dev.device, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
    throw std::runtime_error(std::string("OpenCL SLIC build failed: ") + log.data());
  }
  auto make_kernel = [&](const char *name)
  {cl_kernel k=clCreateKernel(o.p,name,&e);CL_CHECK(e);return k; };
  o.clear = make_kernel("clear_accumulators");
  o.assign = make_kernel("assign_pixels");
  o.accum = make_kernel("accumulate_clusters");
  o.update = make_kernel("update_centers");
  for (auto k : {o.clear, o.assign, o.accum, o.update})
  {
    size_t kernel_limit = 0;
    CL_CHECK(clGetKernelWorkGroupInfo(k, dev.device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(kernel_limit), &kernel_limit, nullptr));
    if (kernel_limit == 0)
      throw std::runtime_error("Selected GPU reports a zero kernel work-group limit.");
  }
  const size_t lab_bytes = np * 3 * sizeof(float), center_bytes = size_t(nc) * 5 * sizeof(float), label_bytes = np * sizeof(int), sum_bytes = size_t(nc) * 5 * sizeof(float), count_bytes = size_t(nc) * sizeof(int);
  // Lab: 3 floats/pixel; labels: one int/pixel; centers and sums: 5 floats
  // per center; counts: one int/center. Validate per-allocation and aggregate
  // sizes before creating device memory.
  for (size_t z : {lab_bytes, center_bytes, label_bytes, sum_bytes, count_bytes})
    if (z > dev.max_allocation)
      throw std::runtime_error("Required OpenCL buffer exceeds selected device maximum allocation.");
  if (lab_bytes + 2 * center_bytes + label_bytes + sum_bytes + count_bytes > dev.global_memory)
    throw std::runtime_error("SLIC buffers exceed selected GPU global memory capacity.");
  // Lab is kernel-read-only; centers ping-pong, while labels/sums/counts are
  // written by kernels. Host transfers use explicit enqueue operations below.
  o.lab = clCreateBuffer(o.c, CL_MEM_READ_ONLY, lab_bytes, nullptr, &e);
  CL_CHECK(e);
  for (auto &b : o.centers)
  {
    b = clCreateBuffer(o.c, CL_MEM_READ_WRITE, center_bytes, nullptr, &e);
    CL_CHECK(e);
  }
  o.labels = clCreateBuffer(o.c, CL_MEM_READ_WRITE, label_bytes, nullptr, &e);
  CL_CHECK(e);
  o.sums = clCreateBuffer(o.c, CL_MEM_READ_WRITE, sum_bytes, nullptr, &e);
  CL_CHECK(e);
  o.counts = clCreateBuffer(o.c, CL_MEM_READ_WRITE, count_bytes, nullptr, &e);
  CL_CHECK(e);
  auto t0 = Clock::now();
  pipeline_start = t0;
  // Queue both nonblocking writes before waiting once. Their source arrays stay
  // alive through clFinish, as required for CL_FALSE host transfers.
  CL_CHECK(clEnqueueWriteBuffer(o.q, o.lab, CL_FALSE, 0, lab_bytes, lab.ptr<float>(), 0, nullptr, nullptr));
  CL_CHECK(clEnqueueWriteBuffer(o.q, o.centers[0], CL_FALSE, 0, center_bytes, c0.data(), 0, nullptr, nullptr));
  CL_CHECK(clFinish(o.q));
  auto t1 = Clock::now();
  const float weight = (compactness / step) * (compactness / step);
  size_t global_pixels = np, global_centers = nc;
  cl_mem current = o.centers[0], next = o.centers[1];
  EventOwner event_owner;
  event_owner.events.reserve(size_t(iterations) * 4);
  SLICGPUResult r;
  std::vector<int> snapshot_labels;
  if (capture_iterations)
    snapshot_labels.resize(np);
  for (int it = 0; it < iterations; ++it)
  {
    // All four launches are enqueued without clFinish between them. In-order
    // queue semantics guarantee clear -> assign -> accumulate -> update.
    // Set each kernel's buffer/scalar arguments, then launch over pixels or
    // centers according to its work-item mapping.
    cl_event ev = nullptr;
    CL_CHECK(clSetKernelArg(o.clear, 0, sizeof(cl_mem), &o.sums));
    CL_CHECK(clSetKernelArg(o.clear, 1, sizeof(cl_mem), &o.counts));
    CL_CHECK(clSetKernelArg(o.clear, 2, sizeof(int), &nc));
    CL_CHECK(clEnqueueNDRangeKernel(o.q, o.clear, 1, nullptr, &global_centers, nullptr, 0, nullptr, &ev));
    event_owner.add(ev, EventOwner::Kernel::Clear);
    int arg = 0;
    CL_CHECK(clSetKernelArg(o.assign, arg++, sizeof(cl_mem), &o.lab));
    CL_CHECK(clSetKernelArg(o.assign, arg++, sizeof(cl_mem), &current));
    CL_CHECK(clSetKernelArg(o.assign, arg++, sizeof(cl_mem), &o.labels));
    CL_CHECK(clSetKernelArg(o.assign, arg++, sizeof(int), &w));
    CL_CHECK(clSetKernelArg(o.assign, arg++, sizeof(int), &h));
    CL_CHECK(clSetKernelArg(o.assign, arg++, sizeof(int), &nc));
    CL_CHECK(clSetKernelArg(o.assign, arg++, sizeof(float), &weight));
    CL_CHECK(clSetKernelArg(o.assign, arg++, sizeof(float), &sx));
    CL_CHECK(clSetKernelArg(o.assign, arg++, sizeof(float), &sy));
    ev = nullptr;
    CL_CHECK(clEnqueueNDRangeKernel(o.q, o.assign, 1, nullptr, &global_pixels, nullptr, 0, nullptr, &ev));
    event_owner.add(ev, EventOwner::Kernel::Assign);
    arg = 0;
    CL_CHECK(clSetKernelArg(o.accum, arg++, sizeof(cl_mem), &o.lab));
    CL_CHECK(clSetKernelArg(o.accum, arg++, sizeof(cl_mem), &o.labels));
    CL_CHECK(clSetKernelArg(o.accum, arg++, sizeof(cl_mem), &current));
    CL_CHECK(clSetKernelArg(o.accum, arg++, sizeof(cl_mem), &o.sums));
    CL_CHECK(clSetKernelArg(o.accum, arg++, sizeof(cl_mem), &o.counts));
    CL_CHECK(clSetKernelArg(o.accum, arg++, sizeof(int), &w));
    CL_CHECK(clSetKernelArg(o.accum, arg++, sizeof(int), &h));
    CL_CHECK(clSetKernelArg(o.accum, arg++, sizeof(int), &nc));
    CL_CHECK(clSetKernelArg(o.accum, arg++, sizeof(float), &sx));
    CL_CHECK(clSetKernelArg(o.accum, arg++, sizeof(float), &sy));
    ev = nullptr;
    CL_CHECK(clEnqueueNDRangeKernel(o.q, o.accum, 1, nullptr, &global_centers, nullptr, 0, nullptr, &ev));
    event_owner.add(ev, EventOwner::Kernel::Accumulate);
    arg = 0;
    CL_CHECK(clSetKernelArg(o.update, arg++, sizeof(cl_mem), &o.sums));
    CL_CHECK(clSetKernelArg(o.update, arg++, sizeof(cl_mem), &o.counts));
    CL_CHECK(clSetKernelArg(o.update, arg++, sizeof(cl_mem), &current));
    CL_CHECK(clSetKernelArg(o.update, arg++, sizeof(cl_mem), &next));
    CL_CHECK(clSetKernelArg(o.update, arg++, sizeof(int), &nc));
    ev = nullptr;
    CL_CHECK(clEnqueueNDRangeKernel(o.q, o.update, 1, nullptr, &global_centers, nullptr, 0, nullptr, &ev));
    event_owner.add(ev, EventOwner::Kernel::Update);

    // Optional GUI snapshots. The blocking read waits for this iteration's
    // queued kernels, but does not alter the labels or center buffers.
    if (capture_iterations)
    {
      CL_CHECK(clEnqueueReadBuffer(o.q, o.labels, CL_TRUE, 0, label_bytes,
                                   snapshot_labels.data(), 0, nullptr, nullptr));
      cv::Mat full_labels(h, w, CV_32S, snapshot_labels.data());
      const double scale = std::min(1.0, 1600.0 / static_cast<double>(w));
      cv::Mat preview_labels;
      cv::resize(full_labels, preview_labels, cv::Size(), scale, scale,
                 cv::INTER_NEAREST);
      r.iteration_labels.push_back(preview_labels.clone());
    }
    std::swap(current, next);
  }
  CL_CHECK(clFinish(o.q));
  // Read event timestamps only after completion. Events were retained for each
  // kernel launch and are released together by EventOwner on every exit path.
  cl_ulong kernel_ns[4] = {0, 0, 0, 0};
  for (const EventOwner::Entry &entry : event_owner.events)
  {
    // Each event carries the kernel identity recorded at enqueue time; no
    // assumption about vector position is needed to associate its duration.
    cl_ulong a = 0, b = 0;
    CL_CHECK(clGetEventProfilingInfo(entry.event, CL_PROFILING_COMMAND_START, sizeof(a), &a, nullptr));
    CL_CHECK(clGetEventProfilingInfo(entry.event, CL_PROFILING_COMMAND_END, sizeof(b), &b, nullptr));
    kernel_ns[static_cast<size_t>(entry.kernel)] += b - a;
  }
  event_owner.releaseAll();
  auto kstop = Clock::now();
  r.width = w;
  r.height = h;
  r.labels.resize(np);
  // Only final labels are needed on the host; a blocking read completes the
  // device-to-host copy before CPU connectivity enforcement begins.
  CL_CHECK(clEnqueueReadBuffer(o.q, o.labels, CL_TRUE, 0, label_bytes, r.labels.data(), 0, nullptr, nullptr));
  auto t2 = Clock::now();
  r.upload_time_ms = ms(t0, t1);
  r.download_time_ms = ms(kstop, t2);
  r.clear_time_ms = double(kernel_ns[0]) * 1.0e-6;
  r.assign_time_ms = double(kernel_ns[1]) * 1.0e-6;
  r.accumulate_time_ms = double(kernel_ns[2]) * 1.0e-6;
  r.update_time_ms = double(kernel_ns[3]) * 1.0e-6;
  r.kernel_time_ms = r.clear_time_ms + r.assign_time_ms + r.accumulate_time_ms + r.update_time_ms;
  r.iterations = iterations;
  for (int v : r.labels)
    if (v < 0 || v >= nc)
      throw std::runtime_error("OpenCL SLIC produced an invalid pixel label.");
  auto cs = Clock::now();
  // Only the final labels cross back. Connectivity remains the established CPU
  // implementation, and its time is kept separate from device kernel time.
  int reassigned = 0;
  r.num_superpixels = enforceSLICConnectivity(r.labels, w, h, &reassigned);
  auto ce = Clock::now();
  r.connectivity_time_ms = ms(cs, ce);
  r.reassigned_pixels = reassigned;
  r.pipeline_time_ms = ms(pipeline_start, ce);
  r.execution_time_ms = r.pipeline_time_ms;
  for (int v : r.labels)
    if (v < 0 || v >= nc)
      throw std::runtime_error("Connectivity enforcement produced an invalid label.");
  return r;
}
