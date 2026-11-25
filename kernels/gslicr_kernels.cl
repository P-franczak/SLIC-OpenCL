// OpenCL C 1.2 kernels for the separate gslicr-inspired variant. Center IDs
// are stable row-major grid coordinates; no CUDA or vendor-specific primitive
// is used. All kernel ordering is supplied by the host's in-order queue.

// One work-item clears the five float sums and integer count for one cluster.
// -----------------------------------------------------------------------------
// Iteration stages 1-2: reset per-center sums, then assign each pixel a stable ID.
// -----------------------------------------------------------------------------
__kernel void gslicr_clear_accumulators(__global float *sums,
                                        __global int *counts,
                                        const int center_count) {
  const int c = (int)get_global_id(0);
  if (c >= center_count)
    return;
  for (int k = 0; k < 5; ++k)
    sums[c * 5 + k] = 0.0f;
  counts[c] = 0;
}

// One work-item per pixel. Candidate centers are exactly the row-major 3x3
// neighborhood around the pixel's fixed regular-grid cell. The center's x/y
// means may move, but its grid ID and candidate neighborhood do not.
__kernel void gslicr_assign_pixels(__global const float *lab,
                                   __global const float *centers,
                                   __global int *labels, const int width,
                                   const int height, const int grid_columns,
                                   const int grid_rows, const float spacing_x,
                                   const float spacing_y,
                                   const float spatial_weight) {
  const int p = (int)get_global_id(0);
  if (p >= width * height)
    return;
  const int x = p % width;
  const int y = p / width;
  const int cell_x =
      clamp((int)(((long)x * grid_columns) / width), 0, grid_columns - 1);
  const int cell_y =
      clamp((int)(((long)y * grid_rows) / height), 0, grid_rows - 1);
  const float L = lab[p * 3 + 0], A = lab[p * 3 + 1], B = lab[p * 3 + 2];
  float best_distance = 3.402823466e+38F;
  int best_center = -1;

  // Ascending grid row and column gives deterministic tie handling. Strict
  // less-than retains the first center on equal distances.
  for (int gy = max(0, cell_y - 1); gy <= min(grid_rows - 1, cell_y + 1);
       ++gy) {
    for (int gx = max(0, cell_x - 1); gx <= min(grid_columns - 1, cell_x + 1);
         ++gx) {
      const int c = gy * grid_columns + gx;
      const int o = c * 5;
      const float dL = L - centers[o + 0];
      const float dA = A - centers[o + 1];
      const float dB = B - centers[o + 2];
      const float dx = (float)x - centers[o + 3];
      const float dy = (float)y - centers[o + 4];
      const float distance =
          dL * dL + dA * dA + dB * dB + spatial_weight * (dx * dx + dy * dy);
      if (distance < best_distance) {
        best_distance = distance;
        best_center = c;
      }
    }
  }
  labels[p] = best_center;
}

// One work-group handles one image tile. Work-items load the tile's Lab values
// and labels into local memory, then a subset of lanes reduces one candidate
// center apiece over those local records. Each tile emits compact partials only
// for centers that can be candidates for one of its pixels. Slot capacity is
// computed by the host from the actual grid/tile geometry.
// -----------------------------------------------------------------------------
// Reference accumulation: each tile work-group scans its local pixel records.
// -----------------------------------------------------------------------------
__kernel void gslicr_tiled_accumulate(
    __global const float *lab, __global const int *labels,
    __global int *partial_center_ids, __global float *partial_sums,
    __global int *partial_counts, const int width, const int height,
    const int grid_columns, const int grid_rows, const float spacing_x,
    const float spacing_y, const int tile_width, const int tile_height,
    const int slot_capacity, __local float *local_l, __local float *local_a,
    __local float *local_b, __local int *local_labels,
    __global int *tile_status) {
  const int lx = (int)get_local_id(0), ly = (int)get_local_id(1);
  const int local_width = (int)get_local_size(0);
  const int local_height = (int)get_local_size(1);
  const int lane = ly * local_width + lx;
  const int tile_pixels = local_width * local_height;
  const int tile_x = (int)get_group_id(0) * tile_width;
  const int tile_y = (int)get_group_id(1) * tile_height;
  const int x = tile_x + lx, y = tile_y + ly;
  const int in_image = x < width && y < height;
  const int p = y * width + x;

  // Edge-tile lanes still participate in the barrier, with neutral values.
  local_l[lane] = in_image ? lab[p * 3 + 0] : 0.0f;
  local_a[lane] = in_image ? lab[p * 3 + 1] : 0.0f;
  local_b[lane] = in_image ? lab[p * 3 + 2] : 0.0f;
  local_labels[lane] = in_image ? labels[p] : -1;
  barrier(CLK_LOCAL_MEM_FENCE);

  const int last_x = min(width - 1, tile_x + tile_width - 1);
  const int last_y = min(height - 1, tile_y + tile_height - 1);
  const int cell_x0 =
      clamp((int)(((long)tile_x * grid_columns) / width), 0, grid_columns - 1);
  const int cell_x1 =
      clamp((int)(((long)last_x * grid_columns) / width), 0, grid_columns - 1);
  const int cell_y0 =
      clamp((int)(((long)tile_y * grid_rows) / height), 0, grid_rows - 1);
  const int cell_y1 =
      clamp((int)(((long)last_y * grid_rows) / height), 0, grid_rows - 1);
  const int min_cx = max(0, cell_x0 - 1),
            max_cx = min(grid_columns - 1, cell_x1 + 1);
  const int min_cy = max(0, cell_y0 - 1),
            max_cy = min(grid_rows - 1, cell_y1 + 1);
  const int candidate_columns = max_cx - min_cx + 1;
  const int candidate_rows = max_cy - min_cy + 1;
  const int candidate_count = candidate_columns * candidate_rows;
  const int tile_id =
      (int)get_group_id(1) * (int)get_num_groups(0) + (int)get_group_id(0);
  const int total_tiles = (int)get_num_groups(0) * (int)get_num_groups(1);
  if (tile_id < 0 || tile_id >= total_tiles)
    return;
  if (lane == 0)
    tile_status[tile_id] = candidate_count > slot_capacity ? 1 : 0;

  // Slots beyond this tile's candidate list are explicitly invalidated so a
  // later iteration/reduction can never observe stale partial data.
  for (int slot = lane; slot < slot_capacity; slot += tile_pixels) {
    const size_t record =
        (size_t)tile_id * (size_t)slot_capacity + (size_t)slot;
    if (record >= (size_t)total_tiles * (size_t)slot_capacity) {
      continue;
    }
    if (slot >= candidate_count) {
      partial_center_ids[record] = -1;
      for (int k = 0; k < 5; ++k)
        partial_sums[record * 5 + k] = 0.0f;
      partial_counts[record] = 0;
      continue;
    }
    const int gx = min_cx + slot % candidate_columns;
    const int gy = min_cy + slot / candidate_columns;
    const int center_id = gy * grid_columns + gx;
    float sl = 0.0f, sa = 0.0f, sb = 0.0f, sx = 0.0f, sy = 0.0f;
    int count = 0;
    for (int i = 0; i < tile_pixels; ++i) {
      if (local_labels[i] != center_id)
        continue;
      const int px = tile_x + i % local_width;
      const int py = tile_y + i / local_width;
      sl += local_l[i];
      sa += local_a[i];
      sb += local_b[i];
      sx += (float)px;
      sy += (float)py;
      ++count;
    }
    partial_center_ids[record] = center_id;
    partial_sums[record * 5 + 0] = sl;
    partial_sums[record * 5 + 1] = sa;
    partial_sums[record * 5 + 2] = sb;
    partial_sums[record * 5 + 3] = sx;
    partial_sums[record * 5 + 4] = sy;
    partial_counts[record] = count;
  }
}

// Experimental path: one work-group per (tile, center-slot) pair. Each lane
// tests one tile pixel; local-memory tree reduction produces one partial record.
// -----------------------------------------------------------------------------
// Experimental accumulation: parallel pixel contributions per tile/center pair.
// -----------------------------------------------------------------------------
__kernel void gslicr_tiled_accumulate_parallel(__global const float* lab,
                                              __global const int* labels,
                                              __global int* partial_center_ids,
                                              __global float* partial_sums,
                                              __global int* partial_counts,
                                              const int width, const int height,
                                              const int grid_columns, const int grid_rows,
                                              const int tile_width, const int tile_height,
                                              const int slot_capacity,
                                              __local float* local_l,
                                              __local float* local_a,
                                              __local float* local_b,
                                              __local float* local_x,
                                              __local float* local_y,
                                              __local int* local_count,
                                              __global int* tile_status)
{
    const int tx = (int)get_group_id(0), ty = (int)get_group_id(1);
    const int slot = (int)get_group_id(2);
    const int tiles_x = (int)get_num_groups(0), tiles_y = (int)get_num_groups(1);
    const int tile_id = ty * tiles_x + tx, total_tiles = tiles_x * tiles_y;
    const int lx = (int)get_local_id(0), ly = (int)get_local_id(1);
    const int local_width = (int)get_local_size(0);
    const int lane = ly * local_width + lx;
    const int lane_count = (int)get_local_size(0) * (int)get_local_size(1);
    const int tile_x = tx * tile_width, tile_y = ty * tile_height;
    const int last_x = min(width - 1, tile_x + tile_width - 1);
    const int last_y = min(height - 1, tile_y + tile_height - 1);
    const int cell_x0 = clamp((int)(((long)tile_x * grid_columns) / width), 0, grid_columns - 1);
    const int cell_x1 = clamp((int)(((long)last_x * grid_columns) / width), 0, grid_columns - 1);
    const int cell_y0 = clamp((int)(((long)tile_y * grid_rows) / height), 0, grid_rows - 1);
    const int cell_y1 = clamp((int)(((long)last_y * grid_rows) / height), 0, grid_rows - 1);
    const int min_cx = max(0, cell_x0 - 1), max_cx = min(grid_columns - 1, cell_x1 + 1);
    const int min_cy = max(0, cell_y0 - 1), max_cy = min(grid_rows - 1, cell_y1 + 1);
    const int candidate_columns = max_cx - min_cx + 1;
    const int candidate_rows = max_cy - min_cy + 1;
    const int candidate_count = candidate_columns * candidate_rows;
    if (tile_id < 0 || tile_id >= total_tiles || slot < 0 || slot >= slot_capacity) return;
    if (slot == 0 && lane == 0)
        tile_status[tile_id] = candidate_count > slot_capacity ? 1 : 0;
    // Padded slots are uniform across the group and need no output: final_reduce
    // only visits the candidate_count records for this tile.
    if (slot >= candidate_count) return;

    const int center_id = (min_cy + slot / candidate_columns) * grid_columns +
                          min_cx + slot % candidate_columns;
    const int x = tile_x + lx, y = tile_y + ly;
    const int in_image = x < width && y < height;
    const int p = in_image ? y * width + x : 0;
    const int matches = in_image && labels[p] == center_id;
    local_l[lane] = matches ? lab[p * 3 + 0] : 0.0f;
    local_a[lane] = matches ? lab[p * 3 + 1] : 0.0f;
    local_b[lane] = matches ? lab[p * 3 + 2] : 0.0f;
    local_x[lane] = matches ? (float)x : 0.0f;
    local_y[lane] = matches ? (float)y : 0.0f;
    local_count[lane] = matches ? 1 : 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Host tile choices have power-of-two lane counts, so this tree covers all lanes.
    for (int stride = lane_count / 2; stride > 0; stride >>= 1)
    {
        if (lane < stride)
        {
            local_l[lane] += local_l[lane + stride];
            local_a[lane] += local_a[lane + stride];
            local_b[lane] += local_b[lane + stride];
            local_x[lane] += local_x[lane + stride];
            local_y[lane] += local_y[lane + stride];
            local_count[lane] += local_count[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const size_t record = (size_t)tile_id * (size_t)slot_capacity + (size_t)slot;
    const size_t total_records = (size_t)total_tiles * (size_t)slot_capacity;
    if (record >= total_records) return;
    if (lane == 0)
    {
        partial_center_ids[record] = center_id;
        partial_sums[record * 5 + 0] = local_l[0];
        partial_sums[record * 5 + 1] = local_a[0];
        partial_sums[record * 5 + 2] = local_b[0];
        partial_sums[record * 5 + 3] = local_x[0];
        partial_sums[record * 5 + 4] = local_y[0];
        partial_counts[record] = local_count[0];
    }
}

// One work-item per center. It visits only tiles intersecting the base cells
// from which this center can be selected (center grid coordinate +/- 1), then
// combines that tile's sparse partial record. Output records are disjoint.
// -----------------------------------------------------------------------------
// Shared final reduction and center update stages.
// -----------------------------------------------------------------------------
__kernel void gslicr_reduce_tiles(__global const int *partial_center_ids,
                                  __global const float *partial_sums,
                                  __global const int *partial_counts,
                                  __global float *sums, __global int *counts,
                                  const int width, const int height,
                                  const int grid_columns, const int grid_rows,
                                  const float spacing_x, const float spacing_y,
                                  const int tile_width, const int tile_height,
                                  const int tiles_x, const int slot_capacity) {
  const int c = (int)get_global_id(0);
  const int center_count = grid_columns * grid_rows;
  if (c >= center_count)
    return;
  const int cx = c % grid_columns, cy = c / grid_columns;
  const int min_cell_x = max(0, cx - 1),
            max_cell_x = min(grid_columns - 1, cx + 1);
  const int min_cell_y = max(0, cy - 1),
            max_cell_y = min(grid_rows - 1, cy + 1);
  const int pixel_x0 =
      (int)(((long)min_cell_x * width + grid_columns - 1) / grid_columns);
  const int pixel_x1_exclusive =
      min(width, (int)(((long)(max_cell_x + 1) * width + grid_columns - 1) /
                       grid_columns));
  const int pixel_y0 =
      (int)(((long)min_cell_y * height + grid_rows - 1) / grid_rows);
  const int pixel_y1_exclusive =
      min(height,
          (int)(((long)(max_cell_y + 1) * height + grid_rows - 1) / grid_rows));
  const int pixel_x1 = pixel_x1_exclusive - 1;
  const int pixel_y1 = pixel_y1_exclusive - 1;
  const int tile_x0 = pixel_x0 / tile_width, tile_x1 = pixel_x1 / tile_width;
  const int tile_y0 = pixel_y0 / tile_height, tile_y1 = pixel_y1 / tile_height;
  float sl = 0.0f, sa = 0.0f, sb = 0.0f, sx = 0.0f, sy = 0.0f;
  int count = 0;

  for (int ty = tile_y0; ty <= tile_y1; ++ty) {
    for (int tx = tile_x0; tx <= tile_x1; ++tx) {
      const int tile_x = tx * tile_width, tile_y = ty * tile_height;
      const int last_x = min(width - 1, tile_x + tile_width - 1);
      const int last_y = min(height - 1, tile_y + tile_height - 1);
      const int cell_x0 = clamp((int)(((long)tile_x * grid_columns) / width), 0,
                                grid_columns - 1);
      const int cell_x1 = clamp((int)(((long)last_x * grid_columns) / width), 0,
                                grid_columns - 1);
      const int cell_y0 =
          clamp((int)(((long)tile_y * grid_rows) / height), 0, grid_rows - 1);
      const int cell_y1 =
          clamp((int)(((long)last_y * grid_rows) / height), 0, grid_rows - 1);
      const int min_cx = max(0, cell_x0 - 1),
                max_cx = min(grid_columns - 1, cell_x1 + 1);
      const int min_cy = max(0, cell_y0 - 1),
                max_cy = min(grid_rows - 1, cell_y1 + 1);
      const int candidate_columns = max_cx - min_cx + 1;
      const int candidate_rows = max_cy - min_cy + 1;
      const int candidate_count = candidate_columns * candidate_rows;
      const int tile_id = ty * tiles_x + tx;
      for (int slot = 0; slot < candidate_count && slot < slot_capacity;
           ++slot) {
        const size_t record =
            (size_t)tile_id * (size_t)slot_capacity + (size_t)slot;
        if (partial_center_ids[record] != c)
          continue;
        sl += partial_sums[record * 5 + 0];
        sa += partial_sums[record * 5 + 1];
        sb += partial_sums[record * 5 + 2];
        sx += partial_sums[record * 5 + 3];
        sy += partial_sums[record * 5 + 4];
        count += partial_counts[record];
      }
    }
  }
  sums[c * 5 + 0] = sl;
  sums[c * 5 + 1] = sa;
  sums[c * 5 + 2] = sb;
  sums[c * 5 + 3] = sx;
  sums[c * 5 + 4] = sy;
  counts[c] = count;
}

// Separate old/new center buffers make updates race-free. Empty centers retain
// their previous record, identically to the CPU gslicr implementation.
__kernel void gslicr_update_centers(__global const float *sums,
                                    __global const int *counts,
                                    __global const float *old_centers,
                                    __global float *new_centers,
                                    const int center_count) {
  const int c = (int)get_global_id(0);
  if (c >= center_count)
    return;
  const int o = c * 5, count = counts[c];
  for (int k = 0; k < 5; ++k)
    new_centers[o + k] =
        count > 0 ? sums[o + k] / (float)count : old_centers[o + k];
}
