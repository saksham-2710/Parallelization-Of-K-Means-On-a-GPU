
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cfloat>
#include <omp.h>
#include <vector>


static inline double sq_dist(const double* A, int i,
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
        fscanf(fp, "%lf %lf", &pts[2*i], &pts[2*i+1]);
    fclose(fp);
    return true;
}


void init_centroids(const double* pts, double* cen, int N, int K, unsigned seed)
{
    srand(seed);
    int first = rand() % N;
    cen[0] = pts[2*first]; cen[1] = pts[2*first+1];

    std::vector<double> dist(N, DBL_MAX);
    for (int k = 1; k < K; k++) {
        double sum = 0;
  
        #pragma omp parallel for reduction(+:sum) schedule(static)
        for (int i = 0; i < N; i++) {
            double d = sq_dist(pts, i, cen, k-1);
            if (d < dist[i]) dist[i] = d;
            sum += dist[i];
        }
        double r = ((double)rand() / RAND_MAX) * sum;
        double acc = 0; int chosen = 0;
        for (int i = 0; i < N; i++) {
            acc += dist[i];
            if (acc >= r) { chosen = i; break; }
        }
        cen[2*k]   = pts[2*chosen];
        cen[2*k+1] = pts[2*chosen+1];
    }
}

double kmeans_omp(const double* pts, double* cen,
                   int* assign, int N, int K, int max_iter,
                   int nthreads)
{
    omp_set_num_threads(nthreads);

    double t0 = omp_get_wtime();

    for (int iter = 0; iter < max_iter; iter++) {
        int changed = 0;

      
        #pragma omp parallel for reduction(+:changed) schedule(static)
        for (int i = 0; i < N; i++) {
            double best_d = DBL_MAX;
            int    best_k = 0;
            for (int k = 0; k < K; k++) {
                double d = sq_dist(pts, i, cen, k);
                if (d < best_d) { best_d = d; best_k = k; }
            }
            if (assign[i] != best_k) { assign[i] = best_k; changed++; }
        }

       
        int T = omp_get_max_threads();
        
        std::vector<double> L_sum(T * 2*K, 0.0);
        std::vector<int>    L_cnt(T * K,   0);

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            double* my_sum = &L_sum[tid * 2*K];
            int*    my_cnt = &L_cnt[tid * K];

            #pragma omp for schedule(static)
            for (int i = 0; i < N; i++) {
                int k = assign[i];
                my_sum[2*k]   += pts[2*i];
                my_sum[2*k+1] += pts[2*i+1];
                my_cnt[k]++;
            }
        }

        
        for (int k = 0; k < K; k++) {
            double sx = 0, sy = 0; int sc = 0;
            for (int t = 0; t < T; t++) {
                sx += L_sum[t*2*K + 2*k];
                sy += L_sum[t*2*K + 2*k+1];
                sc += L_cnt[t*K + k];
            }
            if (sc > 0) { cen[2*k] = sx/sc; cen[2*k+1] = sy/sc; }
        }

        if (!changed) {
            fprintf(stderr, "[OMP-%d] Converged at iter %d\n", nthreads, iter+1);
            break;
        }
    }

    return omp_get_wtime() - t0;
}


int main(int argc, char* argv[])
{
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <file> <N> <K> <max_iter> [threads=8]\n", argv[0]);
        return 1;
    }
    const char* file = argv[1];
    int N        = atoi(argv[2]);
    int K        = atoi(argv[3]);
    int max_iter = atoi(argv[4]);
    int nthreads = (argc >= 6) ? atoi(argv[5]) : 8;

    double* pts    = new double[2*N];
    double* cen    = new double[2*K];
    int*    assign = new int[N];
    memset(assign, -1, N*sizeof(int));

    if (!read_points(file, pts, N)) return 1;
    init_centroids(pts, cen, N, K, 42);

    double elapsed = kmeans_omp(pts, cen, assign, N, K, max_iter, nthreads);

    printf("=== OPENMP K-MEANS (%d threads) ===\n", nthreads);
    printf("N=%d  K=%d  max_iter=%d\n", N, K, max_iter);
    printf("Elapsed: %.6f s\n", elapsed);
    printf("Final centroids:\n");
    for (int k = 0; k < K; k++)
        printf("  C%d: (%.4f, %.4f)\n", k, cen[2*k], cen[2*k+1]);

    delete[] pts; delete[] cen; delete[] assign;
    return 0;
}
