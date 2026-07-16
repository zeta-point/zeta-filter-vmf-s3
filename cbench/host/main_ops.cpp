/* main_ops.cpp — exact dynamic operation counting.
 *
 * The filter sources are compiled as C++ with -DZF_COUNT_OPS, which turns
 * zf_real into an operator-counting wrapper. Each filter is run over the
 * reference stream and the executed scalar arithmetic operations are
 * reported per predict+update cycle — a measured replacement for the
 * operation-count *estimates* in the article's Table 3.
 *
 * Counted categories: add (incl. sub/neg), mul, div, sqrt, trig (sin/cos/
 * acos); comparisons are reported separately and excluded from the total,
 * matching the convention of Madgwick's published 277-operation figure.
 */
#include <stdio.h>
#include "csv_load.h"
#include "../src/quatmath.h"
#include "../src/quest.h"
#include "../src/zeta.h"
#include "../src/mahony.h"
#include "../src/madgwick.h"
#include "../src/madgwick_plain.h"
#include "../src/mekf.h"

zf_ops_counters zf_ops;  /* global counter definition */

#define SIGMA_G2 1e-4
#define SIGMA_A  0.002
#define SIGMA_M  0.03
#define DT       0.01

static zf_ops_counters snap;

static void reset(void) { zf_ops = zf_ops_counters(); snap = zf_ops; }

static void report(const char *name, int n)
{
    const double add = (double)(zf_ops.add - snap.add) / n;
    const double mul = (double)(zf_ops.mul - snap.mul) / n;
    const double div = (double)(zf_ops.div - snap.div) / n;
    const double sq  = (double)(zf_ops.sqrt_ - snap.sqrt_) / n;
    const double tr  = (double)(zf_ops.trig - snap.trig) / n;
    const double cmp = (double)(zf_ops.cmp - snap.cmp) / n;
    printf("%-9s %8.1f %8.1f %7.1f %7.1f %7.1f | %8.1f   (cmp %5.1f)\n",
           name, add, mul, div, sq, tr, add + mul + div + sq + tr, cmp);
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "reference.csv";
    csv_t csv;
    if (csv_load(path, &csv) != 0) return 2;
    const int n = csv.n;

    const zf_real g_w[3] = { zf_real(0), zf_real(0), zf_real(-1) };
    zf_real m_w[3] = { zf_real(0.2), zf_real(0), zf_real(-0.4) };
    { zf_real nn = vec3_norm(m_w); m_w[0] /= nn; m_w[1] /= nn; m_w[2] /= nn; }
    const zf_real aw[2] = { zf_real(1.0/(SIGMA_A*SIGMA_A)),
                            zf_real(1.0/(SIGMA_M*SIGMA_M)) };

    /* pre-extract stream (double -> zf_real conversion not counted) */
    static zf_real w[8192][3], a[8192][3], m[8192][3];
    for (int i = 0; i < n && i < 8192; i++)
        for (int k = 0; k < 3; k++) {
            w[i][k] = zf_real(csv.data[(size_t)i*CSV_COLS + C_W + k]);
            a[i][k] = zf_real(csv.data[(size_t)i*CSV_COLS + C_A + k]);
            m[i][k] = zf_real(csv.data[(size_t)i*CSV_COLS + C_M + k]);
        }

    printf("measured scalar arithmetic operations per predict+update cycle\n");
    printf("(%d cycles, recorded reference stream)\n\n", n);
    printf("%-9s %8s %8s %7s %7s %7s | %8s\n",
           "filter", "add/sub", "mul", "div", "sqrt", "trig", "TOTAL");

    /* --- mahony --- */
    {
        mahony_filter_t mh; mahony_init(&mh, zf_real(8.0), zf_real(0.0));
        reset();
        for (int i = 0; i < n; i++)
            mahony_update(&mh, w[i], a[i], m[i], g_w, m_w, zf_real(DT));
        report("mahony", n);
    }

    /* --- zeta: predict + QUEST + kappa_obs + update --- */
    {
        zeta_filter_t zf; zeta_init(&zf, zf_real(SIGMA_G2));
        reset();
        for (int i = 0; i < n; i++) {
            if (i > 0) zeta_predict(&zf, w[i], zf_real(DT));
            zf_real b[2][3], r[2][3], qq[4];
            for (int k = 0; k < 3; k++) {
                b[0][k] = a[i][k]; b[1][k] = m[i][k];
                r[0][k] = g_w[k];  r[1][k] = m_w[k];
            }
            quest_solve(b, r, aw, qq);
            zf_real kobs = kappa_obs_fisher(b, aw);
            zf_real zo[4] = { kobs*qq[0], kobs*qq[1], kobs*qq[2], kobs*qq[3] };
            zeta_update(&zf, zo);
        }
        report("zeta", n);
    }

    /* --- madgwick (analytical MARG) --- */
    {
        madgwick_t mg; madgwick_init(&mg, zf_real(0.13));
        reset();
        for (int i = 0; i < n; i++) {
            zf_real sf[3] = { -a[i][0], -a[i][1], -a[i][2] };
            madgwick_update(&mg, w[i], sf, m[i], zf_real(DT));
        }
        report("madgwick", n);
    }

    /* --- madgwick, plain-style (same math, helper-based code) --- */
    {
        madgwick_plain_t mp; madgwick_plain_init(&mp, zf_real(0.13));
        reset();
        for (int i = 0; i < n; i++) {
            zf_real sf[3] = { -a[i][0], -a[i][1], -a[i][2] };
            madgwick_plain_update(&mp, w[i], sf, m[i], zf_real(DT));
        }
        report("madg-pl", n);
    }

    /* --- mekf --- */
    {
        mekf_filter_t mk;
        mekf_init(&mk, zf_real(SIGMA_G2), zf_real(SIGMA_A), zf_real(SIGMA_M),
                  zf_real(0.0));
        reset();
        for (int i = 0; i < n; i++) {
            mekf_predict(&mk, w[i], zf_real(DT));
            mekf_update_joint(&mk, a[i], m[i], g_w, m_w);
        }
        report("mekf", n);
    }

    csv_free(&csv);
    return 0;
}
