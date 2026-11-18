// OpenCL C 1.2. All accumulation is performed without atomics.
__kernel void clear_accumulators(__global float* sums, __global int* counts, const int n) {
    int c=(int)get_global_id(0); if(c>=n)return;
    for(int k=0;k<5;++k)sums[c*5+k]=0.0f; counts[c]=0;
}

// Each pixel checks every center's *current* CPU-equivalent search rectangle.
// This intentionally avoids an assumed fixed neighborhood after centers move.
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

// Portable no-atomic reduction: each work item scans its center's assignment rectangle.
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

__kernel void update_centers(__global const float* sums,__global const int* counts,
 __global const float* old_centers,__global float* new_centers,const int n) {
    int c=(int)get_global_id(0);if(c>=n)return;int o=c*5,count=counts[c];
    for(int k=0;k<5;++k)new_centers[o+k]=count>0?sums[o+k]/(float)count:old_centers[o+k];
}
