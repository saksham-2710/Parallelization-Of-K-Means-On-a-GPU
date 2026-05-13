# Parallelization Of K-Means On a GPU


GPU-accelerated K-Means clustering implemented in three versions: sequential C++, multi-threaded OpenMP, and CUDA. Built and benchmarked on an NVIDIA RTX 5070 (Blackwell, sm_120).

---

## What is K-Means?

K-Means is a clustering algorithm. You give it N data points and a number K, and it divides the points into K groups so that each point belongs to the group whose centre it is closest to.

The algorithm repeats two steps until nothing changes:

1. **Assignment** — each point is assigned to its nearest centroid
2. **Update** — each centroid moves to the average position of its assigned points

The bottleneck is the assignment step. Every point must be compared to every centroid on every iteration — O(N × K) comparisons per pass. On a single CPU core this gets slow quickly. At 4 million points and K=100, that is 400 million comparisons per iteration, and the algorithm may run for dozens of iterations. All these comparisons are completely independent of each other, which makes the problem ideal for parallel execution.

---

## Project structure

```
KMeans-Parallelization/
├── src/
│   ├── kmeans_sequential.cpp   single CPU core, baseline
│   ├── kmeans_openmp.cpp       8 CPU threads in parallel
│   └── kmeans_cuda.cu          GPU implementation (CUDA)
├── DataPoints/                 2D datasets from 100 to 4,000,000 points
├── results/                    benchmark CSVs written here at runtime
├── kmeans_seq.exe              pre-built sequential binary (Windows, RTX 5070)
├── kmeans_omp.exe              pre-built OpenMP binary (Windows, RTX 5070)
├── kmeans_cuda.exe             pre-built CUDA binary (Windows, sm_120)
├── Makefile
├── .gitignore
└── README.md
```

The three `.exe` files are pre-built Windows binaries compiled for sm_120 (RTX 5070). If you are on the same hardware you can run them directly without building. If you are on a different GPU or OS, build from source using the instructions below.

---

## Prerequisites

| Tool | Version used | Purpose |
|---|---|---|
| NVIDIA GPU | RTX 5070 (or any CUDA-capable card) | Running the CUDA version |
| CUDA Toolkit | 13.2 | `nvcc` compiler |
| GCC / G++ | 16.1 (MinGW-W64 on Windows) | Sequential and OpenMP builds |
| Visual Studio | 2022 (Windows only) | C++ compiler backend for `nvcc` |

Check your setup before building:

```cmd
nvidia-smi
nvcc --version
g++ --version
```

---

## How to build

### Windows

Open the **x64 Native Tools Command Prompt for VS 2022** (search for it in the Start menu). Navigate to the project folder, then run these three commands one at a time:

```cmd
:: Sequential
g++ -O3 -std=c++14 -o kmeans_seq.exe src/kmeans_sequential.cpp -lm

:: OpenMP
g++ -O3 -std=c++14 -fopenmp -o kmeans_omp.exe src/kmeans_openmp.cpp -lm

:: CUDA — change sm_120 to match your GPU (see table below)
nvcc -O3 -arch=sm_120 -std=c++14 -Xcompiler "/O2" -o kmeans_cuda.exe src/kmeans_cuda.cu
```

The CUDA build takes 30–60 seconds — that is normal.

### Linux / WSL

```bash
make all SM=sm_120
```


## How to run

Command format:

```
program   <data_file>   <N>   <K>   <max_iter>   [threads — OpenMP only]
```

- `N` = number of points in the file
- `K` = number of clusters
- `max_iter` = maximum iterations (program stops earlier if it converges)

On Linux, drop the `.exe` and prefix with `./` — e.g. `./kmeans_seq`.

---

### Step 1 — verify correctness first

Run all three on the same small file and confirm they produce the same centroid values before running any large benchmarks:

```cmd
kmeans_seq.exe  DataPoints\points_1_000.txt  1000  10  100
kmeans_omp.exe  DataPoints\points_1_000.txt  1000  10  100  8
kmeans_cuda.exe DataPoints\points_1_000.txt  1000  10  100
```

All three should print the same centroid coordinates. Small differences in the last decimal place are normal (float vs double precision).

---

### Step 2 — run all datasets, K = 10

Run all three implementations across every dataset size. These are the commands for the main benchmark table.

**Sequential:**

```cmd
kmeans_seq.exe DataPoints\points_1_000.txt        1000      10  100
kmeans_seq.exe DataPoints\points_10_000.txt       10000     10  100
kmeans_seq.exe DataPoints\points_50_000.txt       50000     10  100
kmeans_seq.exe DataPoints\points_100_000.txt      100000    10  100
kmeans_seq.exe DataPoints\points_250_000.txt      250000    10  100
kmeans_seq.exe DataPoints\points_1_000_000.txt    1000000   10  100
kmeans_seq.exe DataPoints\points_2_000_000.txt    2000000   10  100
kmeans_seq.exe DataPoints\points_4_000_000.txt    4000000   10  100
```

**OpenMP (8 threads):**

```cmd
kmeans_omp.exe DataPoints\points_1_000.txt        1000      10  100  8
kmeans_omp.exe DataPoints\points_10_000.txt       10000     10  100  8
kmeans_omp.exe DataPoints\points_50_000.txt       50000     10  100  8
kmeans_omp.exe DataPoints\points_100_000.txt      100000    10  100  8
kmeans_omp.exe DataPoints\points_250_000.txt      250000    10  100  8
kmeans_omp.exe DataPoints\points_1_000_000.txt    1000000   10  100  8
kmeans_omp.exe DataPoints\points_2_000_000.txt    2000000   10  100  8
kmeans_omp.exe DataPoints\points_4_000_000.txt    4000000   10  100  8
```

**CUDA:**

```cmd
kmeans_cuda.exe DataPoints\points_1_000.txt       1000      10  100
kmeans_cuda.exe DataPoints\points_10_000.txt      10000     10  100
kmeans_cuda.exe DataPoints\points_50_000.txt      50000     10  100
kmeans_cuda.exe DataPoints\points_100_000.txt     100000    10  100
kmeans_cuda.exe DataPoints\points_250_000.txt     250000    10  100
kmeans_cuda.exe DataPoints\points_1_000_000.txt   1000000   10  100
kmeans_cuda.exe DataPoints\points_2_000_000.txt   2000000   10  100
kmeans_cuda.exe DataPoints\points_4_000_000.txt   4000000   10  100
```

---

### Step 3 — varying K at N = 2,000,000

These commands show how speedup grows as K increases, with N fixed at 2 million points.

**Sequential:**

```cmd
kmeans_seq.exe DataPoints\points_2_000_000.txt  2000000  10   100
kmeans_seq.exe DataPoints\points_2_000_000.txt  2000000  50   100
kmeans_seq.exe DataPoints\points_2_000_000.txt  2000000  100  100
```

**OpenMP (8 threads):**

```cmd
kmeans_omp.exe DataPoints\points_2_000_000.txt  2000000  10   100  8
kmeans_omp.exe DataPoints\points_2_000_000.txt  2000000  50   100  8
kmeans_omp.exe DataPoints\points_2_000_000.txt  2000000  100  100  8
```

**CUDA:**

```cmd
kmeans_cuda.exe DataPoints\points_2_000_000.txt  2000000  10   100
kmeans_cuda.exe DataPoints\points_2_000_000.txt  2000000  50   100
kmeans_cuda.exe DataPoints\points_2_000_000.txt  2000000  100  100
```

---

### Step 4 — varying K at N = 4,000,000

Same experiment at 4 million points.

**Sequential:**

```cmd
kmeans_seq.exe DataPoints\points_4_000_000.txt  4000000  10   100
kmeans_seq.exe DataPoints\points_4_000_000.txt  4000000  50   100
kmeans_seq.exe DataPoints\points_4_000_000.txt  4000000  100  100
```

**OpenMP (8 threads):**

```cmd
kmeans_omp.exe DataPoints\points_4_000_000.txt  4000000  10   100  8
kmeans_omp.exe DataPoints\points_4_000_000.txt  4000000  50   100  8
kmeans_omp.exe DataPoints\points_4_000_000.txt  4000000  100  100  8
```

**CUDA:**

```cmd
kmeans_cuda.exe DataPoints\points_4_000_000.txt  4000000  10   100
kmeans_cuda.exe DataPoints\points_4_000_000.txt  4000000  50   100
kmeans_cuda.exe DataPoints\points_4_000_000.txt  4000000  100  100
```

---

### Understanding the CUDA output

```
Reading 4000000 points ...
Transferring datapoints to GPU ...
Initial H->D transfer: 2.46 ms

=== CUDA K-MEANS RESULTS ===
N=4000000   K=10   max_iter=100
Wall time         : 0.077873 s      <- total runtime
Assign kernel avg : 0.073 ms/iter   <- assignment step per iteration
Reduce kernel avg : 0.165 ms/iter   <- centroid update per iteration
D->H memcpy avg   : 0.293 ms/iter   <- data returned to host per iteration
```

The **Wall time** is what determines speedup. The per-iteration breakdown shows where time is spent. At large N and K the D→H memcpy grows and becomes the next bottleneck.

---

## Datasets

All datasets are included in the `DataPoints/` folder — no generation needed:

| File | Points |
|---|---|
| points_100.txt | 100 |
| points_500.txt | 500 |
| points_1_000.txt | 1,000 |
| points_10_000.txt | 10,000 |
| points_50_000.txt | 50,000 |
| points_100_000.txt | 100,000 |
| points_250_000.txt | 250,000 |
| points_1_000_000.txt | 1,000,000 |
| points_2_000_000.txt | 2,000,000 |
| points_4_000_000.txt | 4,000,000 |

Each file contains one 2D point per line, two space-separated floats:

```
15.995507 32.853762
15.067098 33.241312
```

The 2M and 4M datasets were generated from 30 Gaussian clusters to produce realistic convergence behaviour — points are structured rather than uniformly random, which means more iterations and a fairer comparison between implementations.

---

## Results

Hardware: RTX 5070, sm_120, 6144 CUDA cores, 672 GB/s GDDR7 · Windows 11 · CUDA 13.2 · GCC 16.1

### Table 1 — Varying dataset size (K = 10, max_iter = 100)

| N | Sequential (s) | OpenMP 8t (s) | CUDA (s) | OMP speedup | CUDA speedup |
|---|---|---|---|---|---|
| 1,000 | 0.000638 | 0.001000 | 0.001617 | 0.6× | 0.4× |
| 10,000 | 0.001510 | 0.002000 | 0.010942 | 0.8× | 0.1× |
| 50,000 | 0.002444 | 0.002000 | 0.001608 | 1.2× | 1.5× |
| 100,000 | 0.052546 | 0.024000 | 0.020318 | 2.2× | 2.6× |
| 250,000 | 0.179839 | 0.058000 | 0.019949 | 3.1× | 9.0× |
| 1,000,000 | 0.355935 | 0.091000 | 0.028714 | 3.9× | 12.4× |
| 2,000,000 | 1.381883 | 0.387000 | 0.038619 | 3.6× | **35.8×** |
| 4,000,000 | 2.768327 | 0.886000 | 0.077873 | 3.1× | **35.5×** |

### Table 2 — Varying K (N = 2,000,000)

| K | Sequential (s) | OpenMP 8t (s) | CUDA (s) | OMP speedup | CUDA speedup |
|---|---|---|---|---|---|
| 10 | 1.381883 | 0.387000 | 0.038619 | 3.6× | 35.8× |
| 50 | 7.380996 | — | 0.129925 | — | 56.8× |
| 100 | 18.436727 | — | 0.248304 | — | **74.2×** |

### Table 3 — Varying K (N = 4,000,000)

| K | Sequential (s) | OpenMP 8t (s) | CUDA (s) | OMP speedup | CUDA speedup |
|---|---|---|---|---|---|
| 10 | 2.827802 | 0.886000 | 0.072650 | 3.1× | 38.9× |
| 50 | 14.737437 | — | 0.359889 | — | 40.9× |
| 100 | 36.459323 | — | 0.737745 | — | **49.4×** |

---

## Why CUDA is slower at small N

At N=1K and N=10K the GPU is slower than a single CPU core. This is expected.

Launching a CUDA kernel, transferring data to the GPU, and scheduling threads all have a fixed overhead cost of about 1–2 ms regardless of how small the dataset is. At small N the overhead is larger than the time saved by running in parallel.

The crossover point on the RTX 5070 is around **N = 50,000**. Below that the CPU is faster. Above it the GPU wins and the margin grows with N.

---

## Key optimisations in the CUDA version

**SoA memory layout**
Data is stored as separate x and y arrays (`d_x[]`, `d_y[]`) instead of interleaved pairs (`[x0, y0, x1, y1...]`). When 32 GPU threads read x-values they access 32 consecutive addresses — one 128-byte memory transaction covers the whole warp. The original interleaved layout forces two transactions per warp because addresses alternate between x and y values.

**Centroids in constant memory**
K centroids are stored in `__constant__` memory. When all 32 threads in a warp need the same centroid, the hardware broadcasts it in a single cycle. Without this, each of the 32 threads would fetch independently from global memory at 400–600 clock cycles per read.

**Register caching of data points**
Each thread handles one point and compares it against all K centroids. The point's coordinates are loaded into registers before the loop starts and reused for every comparison — no re-reads from global memory. At 4M points and K=100, this eliminates around 396 million global memory reads per iteration.

**Squared Euclidean distance**
`sqrt()` is not computed inside the inner loop. Squared distance produces the same nearest-centroid result because squaring preserves order, and `sqrtf()` is a slow transcendental function called N×K times per iteration.

**Block-level partial reduction**
The centroid update step avoids global atomic writes. If every thread wrote directly to a shared sum array they would all conflict and execution would serialise. Instead, each block accumulates partial sums in fast shared memory independently, writes one small result per centroid to global memory, and the host merges the partial results. No conflicts, no serialisation.

**Minimal per-iteration transfer**
Datapoints are copied to the GPU once at startup and stay there. Per iteration, only centroids (2K floats) and the block partial sums are transferred — roughly 500× less data than copying the entire dataset back each time.

**KMeans++ initialisation**
Initial centroids are spread across the data probabilistically rather than chosen at random. This reduces the number of iterations needed to converge from around 100 to around 47 on the 1M-point dataset — a free 2× saving before any GPU kernel runs.

**Early stopping**
The algorithm stops as soon as no point changes its cluster assignment, rather than always running all `max_iter` iterations.

---

## Conclusions

**The GPU reaches 74× speedup at the right scale.** At 2 million points with K=100, the CUDA implementation finishes in 0.248 seconds compared to 18.4 seconds on a single core. The speedup grows with both N and K because the sequential cost scales as O(N×K) while the GPU processes all N comparisons simultaneously across 6,144 cores.

**Memory access matters more than raw compute.** Every optimisation in this project is about memory — where data lives and how threads read it. K-Means on a GPU is memory-bound, not compute-bound. Fixing the memory layout gave larger gains than any other single change.

**Parallelism has a minimum problem size.** Below N≈50K the GPU is slower than one CPU core. Understanding where parallelism pays off is as important as implementing it correctly.

**Algorithm improvements are hardware-independent.** KMeans++ and early stopping reduced iterations by roughly 2× regardless of whether sequential, OpenMP, or CUDA was used. Good algorithm design compounds with good hardware utilisation.

**More clusters means bigger GPU advantage.** Sequential cost scales linearly with K. The GPU has thousands of idle cores that absorb the extra work without proportional slowdown — which is why the speedup jumps from 35.8× at K=10 to 74.2× at K=100.

---

## References

- S. Cuomo, V. De Angelis, G. Farina, L. Marcellino, G. Toraldo — *A GPU-accelerated parallel K-means algorithm* — Computers and Electrical Engineering, Vol. 75, 2019. doi:10.1016/j.compeleceng.2017.12.002
- Y. Li, K. Zhao, X. Chu, J. Liu — *Speeding up k-Means algorithm by GPUs* — Journal of Computer and System Sciences, Vol. 79, 2013. doi:10.1016/j.jcss.2012.05.004
- D. Arthur & S. Vassilvitskii — *k-means++: the advantages of careful seeding* — SODA, 2007
- J. MacQueen — *Some methods for classification and analysis of multivariate observations* — Proc. 5th Berkeley Symposium, 1967

---

**Saksham Bhatnagar** — MSc Computer Science, Western University
