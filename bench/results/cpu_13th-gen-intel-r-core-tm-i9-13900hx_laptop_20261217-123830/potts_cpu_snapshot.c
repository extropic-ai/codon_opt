/* Native CPU implementation of the paper's Potts annealing run, and of the exact
 * dynamic-programming solution of the chain part of the objective, for the CPU energy
 * baseline (see bench/README.md, "The CPU baseline"). Driven by cpu_baseline.py.
 *
 * One annealing run is the algorithm of potts/model.py (run_annealing) with the settings in
 * the tables file: for each inverse temperature beta, update the linear GC coefficient from
 * the current GC fraction (problem.adapt_gc_coeff), then do one Gibbs sweep, even positions
 * first and odd positions second. Positions of one parity are conditionally independent, so
 * visiting them one after another is the same sweep as the block update of the JAX code.
 * Weights follow the THRML convention: a state's probability is proportional to exp(weight).
 *
 *   potts_cpu TABLES sample N SEED OUT    run N chains, write final states (N x L bytes)
 *   potts_cpu TABLES dp OUT               write the exact optimum of usage + repeat terms
 *   potts_cpu TABLES time potts|dp T      print READY; then for each line "SECONDS" on stdin
 *                                         run back-to-back on T threads for that long and
 *                                         print "RUNS ELAPSED_SECONDS"
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define KP 8 /* states per position padded to the vector width; at most 6 are valid */

typedef struct {
    int L, kmax, n_betas;
    double target_gc, weight_gc, adapt_mult;
    double *betas;
    int32_t *K;   /* [L] number of valid codons */
    float *h;     /* [L][kmax] unary weights at GC coefficient 0 */
    float *g;     /* [L][kmax] GC count of each codon */
    float *J;     /* [L-1][kmax][kmax] weights between positions p and p+1 */
    /* per-beta tables for the sampler, rows padded to KP */
    float *bh;    /* [n_betas][L][KP]      beta * h, invalid states -1e30 */
    float *bg;    /* [n_betas][L][KP]      beta * g */
    float *bJl;   /* [n_betas][L][kmax][KP] beta * J[p-1][x_left][k], zero for p = 0 */
    float *bJr;   /* [n_betas][L][kmax][KP] beta * J[p][k][x_right], zero for p = L-1 */
} Tables;

static void die(const char *msg) {
    fprintf(stderr, "potts_cpu: %s\n", msg);
    exit(1);
}

static void read_exact(void *dst, size_t size, size_t n, FILE *f) {
    if (fread(dst, size, n, f) != n) die("tables file is truncated");
}

static void load_tables(const char *path, Tables *t) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open tables file");
    int32_t head[3];
    double params[3];
    read_exact(head, sizeof(int32_t), 3, f);
    read_exact(params, sizeof(double), 3, f);
    t->L = head[0], t->kmax = head[1], t->n_betas = head[2];
    t->target_gc = params[0], t->weight_gc = params[1], t->adapt_mult = params[2];
    int L = t->L, km = t->kmax, nb = t->n_betas;
    if (km > KP) die("too many states per position");
    t->betas = malloc(nb * sizeof(double));
    t->K = malloc(L * sizeof(int32_t));
    t->h = malloc((size_t)L * km * sizeof(float));
    t->g = malloc((size_t)L * km * sizeof(float));
    t->J = malloc((size_t)(L - 1) * km * km * sizeof(float));
    read_exact(t->betas, sizeof(double), nb, f);
    read_exact(t->K, sizeof(int32_t), L, f);
    read_exact(t->h, sizeof(float), (size_t)L * km, f);
    read_exact(t->g, sizeof(float), (size_t)L * km, f);
    read_exact(t->J, sizeof(float), (size_t)(L - 1) * km * km, f);
    fclose(f);

    t->bh = aligned_alloc(64, (size_t)nb * L * KP * sizeof(float));
    t->bg = aligned_alloc(64, (size_t)nb * L * KP * sizeof(float));
    t->bJl = aligned_alloc(64, (size_t)nb * L * km * KP * sizeof(float));
    t->bJr = aligned_alloc(64, (size_t)nb * L * km * KP * sizeof(float));
    for (int b = 0; b < nb; b++) {
        float beta = (float)t->betas[b];
        for (int p = 0; p < L; p++) {
            float *bh = t->bh + ((size_t)b * L + p) * KP, *bg = t->bg + ((size_t)b * L + p) * KP;
            for (int k = 0; k < KP; k++) {
                int valid = k < t->K[p];
                bh[k] = valid ? beta * t->h[p * km + k] : -1e30f;
                bg[k] = valid ? beta * t->g[p * km + k] : 0.0f;
            }
            for (int j = 0; j < km; j++) {
                float *l = t->bJl + (((size_t)b * L + p) * km + j) * KP;
                float *r = t->bJr + (((size_t)b * L + p) * km + j) * KP;
                for (int k = 0; k < KP; k++) {
                    l[k] = (p > 0 && k < km) ? beta * t->J[((size_t)(p - 1) * km + j) * km + k] : 0.0f;
                    r[k] = (p < L - 1 && k < km) ? beta * t->J[((size_t)p * km + k) * km + j] : 0.0f;
                }
            }
        }
    }
}

/* xoshiro256++ (Blackman and Vigna), seeded with splitmix64 */
typedef struct {
    uint64_t s[4];
} Rng;

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t rng_next(Rng *r) {
    uint64_t *s = r->s, result = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
    s[2] ^= s[0], s[3] ^= s[1], s[1] ^= s[2], s[0] ^= s[3], s[2] ^= t, s[3] = rotl(s[3], 45);
    return result;
}

static void rng_seed(Rng *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
}

static inline float rng_uniform(Rng *r) { return (float)(rng_next(r) >> 40) * 0x1.0p-24f; } /* [0, 1) */

/* Gibbs update of position p given its neighbours, at annealing step b. */
static inline void update_position(const Tables *t, int b, int p, float lam, uint8_t *x, Rng *rng) {
    const int L = t->L, km = t->kmax;
    const size_t row = (size_t)b * L + p;
    const float *bh = t->bh + row * KP, *bg = t->bg + row * KP;
    const float *jl = t->bJl + (row * km + x[p - 1]) * KP; /* x has one padding byte on each side */
    const float *jr = t->bJr + (row * km + x[p + 1]) * KP;
    float w[KP], m = -1e30f;
    for (int k = 0; k < KP; k++) {
        w[k] = bh[k] + lam * bg[k] + jl[k] + jr[k];
        m = w[k] > m ? w[k] : m;
    }
    /* exp(-80) is about 1.8e-35: states that far below the best one never get drawn, and the
     * clamp keeps the argument in range for the vector expf of glibc's libmvec. */
#pragma omp simd
    for (int k = 0; k < KP; k++) {
        float d = w[k] - m;
        w[k] = expf(d > -80.0f ? d : -80.0f);
    }
    float c[KP], s = 0.0f;
    for (int k = 0; k < KP; k++) c[k] = (s += w[k]);
    float u = rng_uniform(rng) * s;
    int choice = 0;
    for (int k = 0; k < KP - 1; k++) choice += c[k] <= u;
    x[p] = (uint8_t)choice;
}

/* One complete annealing run from a random initial state. x points at L bytes with one
 * padding byte before and after. */
static void anneal(const Tables *t, Rng *rng, uint8_t *x) {
    const int L = t->L, km = t->kmax;
    x[-1] = 0, x[L] = 0;
    for (int p = 0; p < L; p++) x[p] = (uint8_t)(rng_uniform(rng) * (float)t->K[p]);
    double coeff = 0.0;
    for (int b = 0; b < t->n_betas; b++) {
        float gc = 0.0f;
        for (int p = 0; p < L; p++) gc += t->g[p * km + x[p]];
        double err = gc / (3.0 * L) - t->target_gc;
        double coeff_true = -2.0 * t->weight_gc * err / (3.0 * L);
        double lo = coeff < coeff_true ? coeff : coeff_true, hi = coeff < coeff_true ? coeff_true : coeff;
        double moved = coeff - err * t->adapt_mult;
        coeff = moved < lo ? lo : (moved > hi ? hi : moved);
        for (int p = 0; p < L; p += 2) update_position(t, b, p, (float)coeff, x, rng);
        for (int p = 1; p < L; p += 2) update_position(t, b, p, (float)coeff, x, rng);
    }
}

/* Exact maximiser of the sum of unary and nearest-neighbour weights (Viterbi). This ignores
 * the global GC term, which is negligible at the paper's standard weights. */
static void solve_dp(const Tables *t, uint8_t *x, uint8_t *back) {
    const int L = t->L, km = t->kmax;
    float best[KP], next[KP];
    for (int k = 0; k < km; k++) best[k] = k < t->K[0] ? t->h[k] : -1e30f;
    for (int p = 1; p < L; p++) {
        const float *J = t->J + (size_t)(p - 1) * km * km, *h = t->h + (size_t)p * km;
        for (int k = 0; k < km; k++) {
            float m = -1e30f;
            int arg = 0;
            for (int j = 0; j < km; j++) {
                float v = best[j] + J[j * km + k];
                if (v > m) m = v, arg = j;
            }
            next[k] = k < t->K[p] ? m + h[k] : -1e30f;
            back[(size_t)p * km + k] = (uint8_t)arg;
        }
        memcpy(best, next, km * sizeof(float));
    }
    int arg = 0;
    for (int k = 1; k < km; k++)
        if (best[k] > best[arg]) arg = k;
    x[L - 1] = (uint8_t)arg;
    for (int p = L - 1; p > 0; p--) x[p - 1] = back[(size_t)p * km + x[p]];
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void write_file(const char *path, const uint8_t *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(data, 1, n, f) != n) die("cannot write output file");
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 4) die("usage: potts_cpu TABLES sample N SEED OUT | dp OUT | time potts|dp THREADS");
    Tables t;
    load_tables(argv[1], &t);
    const int L = t.L;

    if (!strcmp(argv[2], "sample") && argc == 6) {
        long n = atol(argv[3]);
        uint64_t seed = strtoull(argv[4], NULL, 10);
        uint8_t *out = malloc((size_t)n * L);
#pragma omp parallel
        {
            uint8_t *buf = malloc(L + 2);
            Rng rng;
#pragma omp for schedule(static)
            for (long i = 0; i < n; i++) {
                rng_seed(&rng, seed + (uint64_t)i);
                anneal(&t, &rng, buf + 1);
                memcpy(out + (size_t)i * L, buf + 1, L);
            }
            free(buf);
        }
        write_file(argv[5], out, (size_t)n * L);
    } else if (!strcmp(argv[2], "dp") && argc == 4) {
        uint8_t *x = malloc(L), *back = malloc((size_t)L * t.kmax);
        solve_dp(&t, x, back);
        write_file(argv[3], x, L);
    } else if (!strcmp(argv[2], "time") && argc == 5) {
        int use_dp = !strcmp(argv[3], "dp"), threads = atoi(argv[4]);
        omp_set_num_threads(threads);
        printf("READY\n");
        fflush(stdout);
        double seconds;
        unsigned long round = 0;
        while (scanf("%lf", &seconds) == 1) {
            long total = 0;
            double start = now_s(), stop = start + seconds;
            round++;
#pragma omp parallel reduction(+ : total)
            {
                uint8_t *buf = malloc(L + 2), *back = malloc((size_t)L * t.kmax);
                Rng rng;
                rng_seed(&rng, 0x5eedULL + 1000003ULL * round + (uint64_t)omp_get_thread_num());
                volatile unsigned sink = 0;
                do {
                    if (use_dp)
                        solve_dp(&t, buf + 1, back);
                    else
                        anneal(&t, &rng, buf + 1);
                    sink += buf[1 + (total % L)];
                    total++;
                } while (now_s() < stop);
                free(buf), free(back);
            }
            printf("%ld %.9f\n", total, now_s() - start);
            fflush(stdout);
        }
    } else {
        die("bad arguments");
    }
    return 0;
}
