
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cfloat>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

using namespace std::chrono;


#define TPB          256   
#define TPB_RED      256   
#define MAX_K        128   
#define CONV_EPS     1e-5f 


__constant__ float d_cen_const[MAX_K * 2];


#define CUDA_CHECK(call) do {                                          \
    cudaError_t _e = (call);                                           \
    if (_e != cudaSuccess) {                                           \
        fprintf(stderr, "CUDA error %s:%d  %s\n",                     \
                __FILE__, __LINE__, cudaGetErrorString(_e));           \
        exit(1);                                                       \
    }                                                                  \
} while(0)



bool read_points_SoA(const char* file, float* pts, int N)
{
    FILE* fp = fopen(file, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", file); return false; }
    for (int i = 0; i < N; i++) {
        float x, y;
        if (fscanf(fp, "%f %f", &x, &y) != 2) {
            fprintf(stderr, "Read error at point %d\n", i);
            fclose(fp); return false;
        }
        pts[i]   = x;   
        pts[N+i] = y;   
    }
    fclose(fp);
    return true;
}



void init_centroids_pp(const float* pts, float* cen, int N, int K, unsigned seed)
{
    srand(seed);
    int first = rand() % N;
    cen[0] = pts[first]; cen[1] = pts[N + first];   

    float* dist = new float[N];
    for (int i = 0; i < N; i++) dist[i] = FLT_MAX;

    for (int k = 1; k < K; k++) {
      
        float cx = cen[2*(k-1)], cy = cen[2*(k-1)+1];
        double sum = 0;
        for (int i = 0; i < N; i++) {
            float dx = pts[i] - cx, dy = pts[N+i] - cy;
            float d = dx*dx + dy*dy;
            if (d < dist[i]) dist[i] = d;
            sum += dist[i];
        }
        double r = ((double)rand() / RAND_MAX) * sum;
        double acc = 0; int chosen = 0;
        for (int i = 0; i < N; i++) {
            acc += dist[i];
            if (acc >= r) { chosen = i; break; }
        }
        cen[2*k]   = pts[chosen];
        cen[2*k+1] = pts[N + chosen];
    }
    delete[] dist;
}


__global__ void kernel_assign(const float* __restrict__ d_x,
                               const float* __restrict__ d_y,
                               int* __restrict__ d_assign,
                               int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;


    float px = d_x[i];
    float py = d_y[i];

    float best_d = FLT_MAX;
    int   best_k = 0;

    for (int k = 0; k < K; k++) {
      
        float dx = px - d_cen_const[2*k];
        float dy = py - d_cen_const[2*k+1];
        float d  = dx*dx + dy*dy;   // [C2] squared distance
        if (d < best_d) { best_d = d; best_k = k; }
    }
    d_assign[i] = best_k;
}


__global__ void kernel_partial_reduce(const float* __restrict__ d_x,
                                       const float* __restrict__ d_y,
                                       const int*   __restrict__ d_assign,
                                       float* d_partial_sum,
                                       int*   d_partial_cnt,
                                       int N, int K)
{
    extern __shared__ float shmem[];      
    float* sh_sx = shmem;                    
    float* sh_sy = shmem + K;                 
    int*   sh_ct = (int*)(shmem + 2*K);       
  
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        sh_sx[k] = 0.f; sh_sy[k] = 0.f; sh_ct[k] = 0;
    }
    __syncthreads();

  
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int k = d_assign[i];
        atomicAdd(&sh_sx[k], d_x[i]);
        atomicAdd(&sh_sy[k], d_y[i]);
        atomicAdd(&sh_ct[k], 1);
    }
    __syncthreads();

 
    int blk = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        d_partial_sum[blk * 2*K + 2*k]   = sh_sx[k];
        d_partial_sum[blk * 2*K + 2*k+1] = sh_sy[k];
        d_partial_cnt[blk * K + k]        = sh_ct[k];
    }
}



float host_reduce_centroids(const float* partial_sum, const int* partial_cnt,
                             float* cen, int nblocks, int K)
{
    float max_shift = 0.f;
    for (int k = 0; k < K; k++) {
        float sx = 0, sy = 0; int sc = 0;
        for (int b = 0; b < nblocks; b++) {
            sx += partial_sum[b * 2*K + 2*k];
            sy += partial_sum[b * 2*K + 2*k+1];
            sc += partial_cnt[b * K + k];
        }
        if (sc > 0) {
            float nx = sx / sc, ny = sy / sc;
            float dx = nx - cen[2*k], dy = ny - cen[2*k+1];
            float shift = sqrtf(dx*dx + dy*dy);
            if (shift > max_shift) max_shift = shift;
            cen[2*k] = nx; cen[2*k+1] = ny;
        }
    }
    return max_shift;
}


int main(int argc, char* argv[])
{
    if (argc < 5) {
        fprintf(stderr,
            "Usage: %s <file> <N> <K> <max_iter>\n", argv[0]);
        return 1;
    }
    const char* file = argv[1];
    int N        = atoi(argv[2]);
    int K        = atoi(argv[3]);
    int max_iter = atoi(argv[4]);

    if (K > MAX_K) {
        fprintf(stderr, "K=%d exceeds MAX_K=%d. Recompile with larger MAX_K.\n",
                K, MAX_K);
        return 1;
    }

   
    float* h_pts    = new float[2*N];    
    float* h_cen    = new float[2*K];
    int*   h_assign = new int[N];
    memset(h_assign, -1, N * sizeof(int));

    printf("Reading %d points from %s …\n", N, file);
    if (!read_points_SoA(file, h_pts, N)) return 1;
    init_centroids_pp(h_pts, h_cen, N, K, 42);

  
    float *d_x, *d_y;
    int   *d_assign;
    CUDA_CHECK(cudaMalloc(&d_x,      N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,      N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_assign, N * sizeof(int)));

   
    int nblocks_assign = (N + TPB - 1) / TPB;
    float *d_partial_sum;
    int   *d_partial_cnt;
    CUDA_CHECK(cudaMalloc(&d_partial_sum, nblocks_assign * 2*K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_cnt, nblocks_assign * K   * sizeof(int)));

    float* h_partial_sum = new float[nblocks_assign * 2*K];
    int*   h_partial_cnt = new int  [nblocks_assign * K];

  
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    printf("Transferring datapoints to GPU …\n");
    CUDA_CHECK(cudaEventRecord(ev_start));
    CUDA_CHECK(cudaMemcpy(d_x, h_pts,     N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_pts + N, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float ms_transfer_init;
    CUDA_CHECK(cudaEventElapsedTime(&ms_transfer_init, ev_start, ev_stop));
    printf("Initial H→D transfer: %.3f ms\n", ms_transfer_init);

    
    size_t shmem_bytes = (2*K * sizeof(float)) + (K * sizeof(int));

   
    float ms_assign_total  = 0.f;
    float ms_reduce_total  = 0.f;
    float ms_memcpy_total  = 0.f;

    printf("Starting K-Means iterations (K=%d, max_iter=%d) …\n", K, max_iter);

    auto wall_start = high_resolution_clock::now();

    for (int iter = 0; iter < max_iter; iter++) {
       
        CUDA_CHECK(cudaMemcpyToSymbol(d_cen_const, h_cen,
                                       2*K * sizeof(float)));

     
        CUDA_CHECK(cudaEventRecord(ev_start));
        kernel_assign<<<nblocks_assign, TPB>>>(d_x, d_y, d_assign, N, K);
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms_a; CUDA_CHECK(cudaEventElapsedTime(&ms_a, ev_start, ev_stop));
        ms_assign_total += ms_a;

     
        CUDA_CHECK(cudaEventRecord(ev_start));
        kernel_partial_reduce<<<nblocks_assign, TPB_RED, shmem_bytes>>>(
            d_x, d_y, d_assign,
            d_partial_sum, d_partial_cnt,
            N, K);
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms_r; CUDA_CHECK(cudaEventElapsedTime(&ms_r, ev_start, ev_stop));
        ms_reduce_total += ms_r;

       
        CUDA_CHECK(cudaEventRecord(ev_start));
        CUDA_CHECK(cudaMemcpy(h_partial_sum, d_partial_sum,
                               nblocks_assign * 2*K * sizeof(float),
                               cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_partial_cnt, d_partial_cnt,
                               nblocks_assign * K   * sizeof(int),
                               cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms_cp; CUDA_CHECK(cudaEventElapsedTime(&ms_cp, ev_start, ev_stop));
        ms_memcpy_total += ms_cp;

        float shift = host_reduce_centroids(h_partial_sum, h_partial_cnt,
                                             h_cen, nblocks_assign, K);
        if (shift < CONV_EPS) {
            printf("[CUDA] Converged at iteration %d (shift=%.2e)\n",
                   iter+1, shift);
            break;
        }
    }

    auto wall_end = high_resolution_clock::now();
    double wall_s = duration_cast<microseconds>(wall_end - wall_start).count() / 1e6;

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

 
    printf("\n=== CUDA K-MEANS RESULTS ===\n");
    printf("N=%-8d  K=%-3d  max_iter=%d\n", N, K, max_iter);
    printf("Wall time         : %.6f s\n", wall_s);
    printf("Assign kernel avg : %.3f ms/iter\n", ms_assign_total / max_iter);
    printf("Reduce kernel avg : %.3f ms/iter\n", ms_reduce_total / max_iter);
    printf("D→H memcpy avg    : %.3f ms/iter\n", ms_memcpy_total / max_iter);
    printf("\nFinal centroids:\n");
    for (int k = 0; k < K; k++)
        printf("  C%-3d : (%.4f, %.4f)\n", k, h_cen[2*k], h_cen[2*k+1]);

  
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_assign);
    cudaFree(d_partial_sum); cudaFree(d_partial_cnt);
    delete[] h_pts; delete[] h_cen; delete[] h_assign;
    delete[] h_partial_sum; delete[] h_partial_cnt;

    return 0;
}
