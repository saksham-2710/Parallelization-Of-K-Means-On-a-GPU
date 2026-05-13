

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <ctime>
#include <chrono>
#include <cfloat>
#include <string>
#include <iostream>

using namespace std;
using namespace std::chrono;



static inline double sq_dist_2d(const double* A, int i,
                                 const double* B, int j)
{
    double dx = A[2*i]   - B[2*j];
    double dy = A[2*i+1] - B[2*j+1];
    return dx*dx + dy*dy;
}

bool read_points(const char* file, double* pts, int N)
{
    FILE* fp = fopen(file, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", file); return false; }
    for (int i = 0; i < N; i++)
        if (fscanf(fp, "%lf %lf", &pts[2*i], &pts[2*i+1]) != 2) {
            fprintf(stderr, "Read error at point %d\n", i); fclose(fp); return false;
        }
    fclose(fp);
    return true;
}

void init_centroids(const double* pts, double* cen, int N, int K, unsigned seed)
{
    srand(seed);
   
    int idx = rand() % N;
    cen[0] = pts[2*idx]; cen[1] = pts[2*idx+1];

    
    double* dist = new double[N];
    for (int k = 1; k < K; k++) {
        double sum = 0;
        for (int i = 0; i < N; i++) {
            double best = DBL_MAX;
            for (int j = 0; j < k; j++) {
                double d = sq_dist_2d(pts, i, cen, j);
                if (d < best) best = d;
            }
            dist[i] = best;
            sum += best;
        }
        double r = ((double)rand() / RAND_MAX) * sum;
        double acc = 0;
        int chosen = 0;
        for (int i = 0; i < N; i++) {
            acc += dist[i];
            if (acc >= r) { chosen = i; break; }
        }
        cen[2*k]   = pts[2*chosen];
        cen[2*k+1] = pts[2*chosen+1];
    }
    delete[] dist;
}



double kmeans_sequential(const double* pts, double* cen,
                          int* assign, int N, int K, int max_iter)
{
    double* sum   = new double[2*K];
    int*    cnt   = new int[K];

    auto t0 = high_resolution_clock::now();

    for (int iter = 0; iter < max_iter; iter++) {
     
        bool changed = false;
        for (int i = 0; i < N; i++) {
            double best_d = DBL_MAX;
            int    best_k = 0;
            for (int k = 0; k < K; k++) {
                double d = sq_dist_2d(pts, i, cen, k);
                if (d < best_d) { best_d = d; best_k = k; }
            }
            if (assign[i] != best_k) { assign[i] = best_k; changed = true; }
        }

        
        memset(sum, 0, 2*K*sizeof(double));
        memset(cnt, 0, K*sizeof(int));
        for (int i = 0; i < N; i++) {
            int k = assign[i];
            sum[2*k]   += pts[2*i];
            sum[2*k+1] += pts[2*i+1];
            cnt[k]++;
        }
        for (int k = 0; k < K; k++) if (cnt[k] > 0) {
            cen[2*k]   = sum[2*k]   / cnt[k];
            cen[2*k+1] = sum[2*k+1] / cnt[k];
        }

        if (!changed) {
            fprintf(stderr, "[SEQ] Converged at iter %d\n", iter+1);
            break;
        }
    }

    auto t1 = high_resolution_clock::now();
    delete[] sum; delete[] cnt;
    return duration_cast<microseconds>(t1-t0).count() / 1e6;
}



int main(int argc, char* argv[])
{
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <file> <N> <K> <max_iter>\n", argv[0]);
        return 1;
    }
    const char* file = argv[1];
    int N        = atoi(argv[2]);
    int K        = atoi(argv[3]);
    int max_iter = atoi(argv[4]);

    double* pts    = new double[2*N];
    double* cen    = new double[2*K];
    int*    assign = new int[N];
    memset(assign, -1, N*sizeof(int));

    if (!read_points(file, pts, N)) return 1;
    init_centroids(pts, cen, N, K, 42);

    double elapsed = kmeans_sequential(pts, cen, assign, N, K, max_iter);

    printf("=== SEQUENTIAL K-MEANS ===\n");
    printf("N=%d  K=%d  max_iter=%d\n", N, K, max_iter);
    printf("Elapsed: %.6f s\n", elapsed);
    printf("Final centroids:\n");
    for (int k = 0; k < K; k++)
        printf("  C%d: (%.4f, %.4f)\n", k, cen[2*k], cen[2*k+1]);

    delete[] pts; delete[] cen; delete[] assign;
    return 0;
}
