/* main_bench.c — host timing of the four filters over the reference stream.
 * Secondary to the on-target M4 cycle counts; useful for quick comparison.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "csv_load.h"
#include "../src/quatmath.h"
#include "../src/quest.h"
#include "../src/zeta.h"
#include "../src/mahony.h"
#include "../src/madgwick.h"
#include "../src/madgwick_plain.h"
#include "../src/mekf.h"

#define SIGMA_G2 1e-4
#define SIGMA_A  0.002
#define SIGMA_M  0.03
#define DT       0.01
#define REPS     50

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "reference.csv";
    csv_t csv;
    if (csv_load(path, &csv) != 0) return 2;
    const int n = csv.n;
    printf("bench over %d steps x %d reps (%s precision)\n",
           n, REPS, sizeof(zf_real) == 8 ? "double" : "float");

    /* pre-extract sensor stream in zf_real */
    zf_real (*w)[3] = malloc((size_t)n * sizeof *w);
    zf_real (*a)[3] = malloc((size_t)n * sizeof *a);
    zf_real (*m)[3] = malloc((size_t)n * sizeof *m);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < 3; k++) {
            w[i][k] = (zf_real)csv.data[(size_t)i*CSV_COLS + C_W + k];
            a[i][k] = (zf_real)csv.data[(size_t)i*CSV_COLS + C_A + k];
            m[i][k] = (zf_real)csv.data[(size_t)i*CSV_COLS + C_M + k];
        }

    const zf_real g_w[3] = { 0, 0, -1 };
    zf_real m_w[3] = { (zf_real)0.2, 0, (zf_real)-0.4 };
    { zf_real nn = vec3_norm(m_w); m_w[0] /= nn; m_w[1] /= nn; m_w[2] /= nn; }
    const zf_real aw[2] = { (zf_real)(1.0/(SIGMA_A*SIGMA_A)),
                            (zf_real)(1.0/(SIGMA_M*SIGMA_M)) };

    volatile zf_real sink = 0;  /* defeat dead-code elimination */

    /* --- zeta (predict + QUEST + Fisher + update) --- */
    double t0 = now_ns();
    for (int rep = 0; rep < REPS; rep++) {
        zeta_filter_t zf; zeta_init(&zf, (zf_real)SIGMA_G2);
        for (int i = 0; i < n; i++) {
            if (i > 0) zeta_predict(&zf, w[i], (zf_real)DT);
            zf_real b[2][3], r[2][3], qq[4];
            for (int k = 0; k < 3; k++) {
                b[0][k] = a[i][k]; b[1][k] = m[i][k];
                r[0][k] = g_w[k];  r[1][k] = m_w[k];
            }
            quest_solve(b, r, aw, qq);
            const zf_real kobs = kappa_obs_fisher(b, aw);
            const zf_real zo[4] = { kobs*qq[0], kobs*qq[1], kobs*qq[2], kobs*qq[3] };
            zeta_update(&zf, zo);
        }
        sink += zf.zeta[0];
    }
    const double t_zeta = (now_ns() - t0) / ((double)n * REPS);

    /* --- mahony --- */
    t0 = now_ns();
    for (int rep = 0; rep < REPS; rep++) {
        mahony_filter_t mh; mahony_init(&mh, (zf_real)8.0, (zf_real)0.0);
        for (int i = 0; i < n; i++)
            mahony_update(&mh, w[i], a[i], m[i], g_w, m_w, (zf_real)DT);
        sink += mh.q[0];
    }
    const double t_mah = (now_ns() - t0) / ((double)n * REPS);

    /* --- madgwick (analytical MARG; accel negated: specific force) --- */
    t0 = now_ns();
    for (int rep = 0; rep < REPS; rep++) {
        madgwick_t mg; madgwick_init(&mg, (zf_real)0.13);
        for (int i = 0; i < n; i++) {
            const zf_real sf[3] = { -a[i][0], -a[i][1], -a[i][2] };
            madgwick_update(&mg, w[i], sf, m[i], (zf_real)DT);
        }
        sink += mg.q[0];
    }
    const double t_mad = (now_ns() - t0) / ((double)n * REPS);

    /* --- madgwick, plain-style --- */
    t0 = now_ns();
    for (int rep = 0; rep < REPS; rep++) {
        madgwick_plain_t mp; madgwick_plain_init(&mp, (zf_real)0.13);
        for (int i = 0; i < n; i++) {
            const zf_real sf[3] = { -a[i][0], -a[i][1], -a[i][2] };
            madgwick_plain_update(&mp, w[i], sf, m[i], (zf_real)DT);
        }
        sink += mp.q[0];
    }
    const double t_madp = (now_ns() - t0) / ((double)n * REPS);

    /* --- mekf --- */
    t0 = now_ns();
    for (int rep = 0; rep < REPS; rep++) {
        mekf_filter_t mk;
        mekf_init(&mk, (zf_real)SIGMA_G2, (zf_real)SIGMA_A, (zf_real)SIGMA_M, 0);
        for (int i = 0; i < n; i++) {
            mekf_predict(&mk, w[i], (zf_real)DT);
            mekf_update_joint(&mk, a[i], m[i], g_w, m_w);
        }
        sink += mk.q[0];
    }
    const double t_mekf = (now_ns() - t0) / ((double)n * REPS);

    printf("per predict+update cycle (host, -O2):\n");
    printf("  mahony    : %8.1f ns\n", t_mah);
    printf("  zeta      : %8.1f ns (incl. QUEST + kappa_obs)\n", t_zeta);
    printf("  madgwick  : %8.1f ns (analytical MARG)\n", t_mad);
    printf("  madg-plain: %8.1f ns (same math, plain style)\n", t_madp);
    printf("  mekf      : %8.1f ns\n", t_mekf);
    printf("  ratio mekf/zeta = %.2f\n", t_mekf / t_zeta);
    (void)sink;
    free(w); free(a); free(m);
    csv_free(&csv);
    return 0;
}
