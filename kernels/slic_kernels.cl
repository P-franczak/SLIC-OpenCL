/*
 * SLIC GPU kernels, written in the OpenCL C 1.2 baseline.
 * Host layouts: Lab pixels are packed [L,a,b] floats; centers are packed
 * [L,a,b,x,y] floats; labels and counts are 32-bit signed integers; sums
 * contain five floats per center in the same order as the center record.
 * All launches are one-dimensional and pass local_work_size == nullptr, so
 * the runtime chooses a device-appropriate local size. The host uses an
 * in-order queue: kernel enqueue order supplies the global synchronization
 * boundaries between clear, assignment, accumulation, and update.
 */

/* clear_accumulators
 * Purpose: initialize five floating sums and one integer count per center at
 * the beginning of every iteration. Prior iteration values must not leak into
 * the new means.
 * Inputs/outputs: sums[c*5..c*5+4] and counts[c], both written in place.
 * Mapping: global id 0 is one center; global size is the number of centers.
 * Each work-item writes an exclusive record, so no atomics are needed.
 */
__kernel void clear_accumulators(__global float* sums, __global int* counts, const int n) {
    int c=(int)get_global_id(0); if(c>=n)return;
    for(int k=0;k<5;++k)sums[c*5+k]=0.0f; counts[c]=0;
}

/* assign_pixels
 * Purpose: assign each image pixel to the eligible center with minimum SLIC
 * distance. Inputs are the packed Lab image and current [L,a,b,x,y] centers;
 * output is one integer center index per pixel.
 * Mapping: global id p maps to x=p%w, y=p/w. Out-of-range padded work-items
 * return immediately (the host currently launches exactly w*h work-items).
 * For each pixel, every center is tested. A center is eligible precisely
 * when the pixel lies in [floor(cx-sx),ceil(cx+sx)] x
 * [floor(cy-sy),ceil(cy+sy)], clipped to the image as in the CPU reference.
 * Testing all centers preserves eligibility even after centers move; it also
 * makes candidate rejection O(pixels*centers) even though only eligible pairs
 * need the distance calculation.
 * Distance: D^2 = dLab^2 + (compactness/S)^2 * dXY^2, where S=sqrt(sx*sy),
 * dLab^2=(L-Lc)^2+(a-ac)^2+(b-bc)^2, and dXY^2=(x-xc)^2+(y-yc)^2.
 * Strict '<' retains the first center encountered on a tie, matching CPU
 * center iteration order. A pixel with no eligible center receives -1; host
 * validation rejects that result before connectivity enforcement.
 * Access/synchronization: each work-item reads image/centers and writes one
 * distinct label. The following in-order kernel sees all completed labels.
 */
__kernel void assign_pixels(__global const float* lab,__global const float* centers,
 __global int* labels,const int w,const int h,const int n,const float weight,
 const float sx,const float sy) {
    int p=(int)get_global_id(0); if(p>=w*h)return;
    int x=p%w,y=p/w,best=-1; float best_d=3.402823466e+38F;
    float L=lab[p*3],A=lab[p*3+1],B=lab[p*3+2];
    for(int c=0;c<n;++c){int o=c*5;float cx=centers[o+3],cy=centers[o+4];
        int xmin=max(0,(int)floor(cx-sx)),xmax=min(w-1,(int)ceil(cx+sx));
        int ymin=max(0,(int)floor(cy-sy)),ymax=min(h-1,(int)ceil(cy+sy));
        if(x<xmin||x>xmax||y<ymin||y>ymax)continue;
        float dl=L-centers[o],da=A-centers[o+1],db=B-centers[o+2];
        float dx=(float)x-cx,dy=(float)y-cy;
        float d=dl*dl+da*da+db*db+weight*(dx*dx+dy*dy);
        if(d<best_d){best_d=d;best=c;}
    }
    labels[p]=best;
}

/* accumulate_clusters
 * Purpose: calculate the five property sums and population count for each
 * cluster without atomics. Inputs are Lab pixels, labels, and the centers used
 * by assign_pixels. Outputs are sums[c*5..c*5+4] and counts[c].
 * Mapping: global id is one center. It traverses that center's clipped
 * assignment rectangle using row-major p=y*w+x indexing, checks labels[p],
 * and includes only pixels whose label equals c. The Lab triplet contributes
 * to L/a/b sums; x and y contribute to the coordinate sums.
 * The rectangle is the same eligibility bound used by assignment, so no
 * pixel assigned to c is skipped. Distinct work-items write disjoint cluster
 * records; this avoids races and all vendor/optional atomic capabilities.
 * Cost is sum_c A_c label checks, where A_c is the clipped rectangle area.
 * With a regular grid and ordinary center movement this is roughly a few
 * image scans (about four pixels per image pixel before clipping), but heavy
 * rectangle overlap can increase work; the simple per-center traversal also
 * reloads overlapping label/image regions. It is bounded above by O(P*C).
 */
__kernel void accumulate_clusters(__global const float* lab,__global const int* labels,
 __global const float* centers,__global float* sums,__global int* counts,
 const int w,const int h,const int n,const float sx,const float sy) {
    int c=(int)get_global_id(0);if(c>=n)return;
    int o=c*5;float cx=centers[o+3],cy=centers[o+4];
    int xmin=max(0,(int)floor(cx-sx)),xmax=min(w-1,(int)ceil(cx+sx));
    int ymin=max(0,(int)floor(cy-sy)),ymax=min(h-1,(int)ceil(cy+sy));
    float sl=0,sa=0,sb=0,sumx=0,sumy=0;int count=0;
    for(int y=ymin;y<=ymax;++y)for(int x=xmin;x<=xmax;++x){int p=y*w+x;if(labels[p]==c){sl+=lab[p*3];sa+=lab[p*3+1];sb+=lab[p*3+2];sumx+=(float)x;sumy+=(float)y;++count;}}
    sums[o]=sl;sums[o+1]=sa;sums[o+2]=sb;sums[o+3]=sumx;sums[o+4]=sumy;counts[c]=count;
}

/* update_centers
 * Purpose: convert sums/counts into the mean [L,a,b,x,y] center record.
 * Inputs: current sums, counts, and old centers. Output: a separate new-center
 * buffer. Mapping is one work-item per center, so each output record is unique.
 * Empty centers preserve all five old values rather than dividing by zero.
 * The host swaps old/new cl_mem handles after each launch (ping-pong); this
 * prevents a work-item from overwriting a center another operation still reads.
 * The next assignment is queued after this kernel in the same in-order queue.
 */
__kernel void update_centers(__global const float* sums,__global const int* counts,
 __global const float* old_centers,__global float* new_centers,const int n) {
    int c=(int)get_global_id(0);if(c>=n)return;int o=c*5,count=counts[c];
    for(int k=0;k<5;++k)new_centers[o+k]=count>0?sums[o+k]/(float)count:old_centers[o+k];
}
