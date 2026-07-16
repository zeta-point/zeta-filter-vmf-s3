/* main_verify.c — run the C filters over the reference stream and compare
 * per-step against the Python-produced expected outputs in reference.csv.
 *
 * Comparison metrics:
 *   quaternions: 1 - |<q_c, q_py>|  (sign/double-cover invariant)
 *   zeta state / kappa: relative error
 * Exit code 0 iff all maxima are below tolerance.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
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

#ifdef ZF_DOUBLE
#define TOL_Q     1e-9   /* 1-|dot| */
#define TOL_REL   1e-7   /* relative, kappa/zeta */
#else
#define TOL_Q     2e-4
#define TOL_REL   2e-2
#endif
#define TOL_Q_FD  1e-9   /* madgwick FD port is always double */

static double qdist(const zf_real qc[4], const double *qp)
{
    double d = 0;
    for (int i = 0; i < 4; i++) d += (double)qc[i] * qp[i];
    return 1.0 - fabs(d);
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "reference.csv";
    csv_t csv;
    if (csv_load(path, &csv) != 0) return 2;
    printf("loaded %s: %d steps (%s precision build)\n",
           path, csv.n, sizeof(zf_real) == 8 ? "double" : "float");

    const zf_real g_w[3] = { 0, 0, -1 };
    zf_real m_w[3] = { (zf_real)0.2, 0, (zf_real)-0.4 };
    { zf_real n = vec3_norm(m_w); m_w[0] /= n; m_w[1] /= n; m_w[2] /= n; }
    const double g_wd[3] = { 0, 0, -1 };
    double m_wd[3] = { 0.2, 0, -0.4 };
    { double n = sqrt(0.2*0.2 + 0.4*0.4); m_wd[0] /= n; m_wd[2] /= n; }

    const zf_real wa = (zf_real)(1.0 / (SIGMA_A * SIGMA_A));
    const zf_real wm = (zf_real)(1.0 / (SIGMA_M * SIGMA_M));

    zeta_filter_t zf;   zeta_init(&zf, (zf_real)SIGMA_G2);
    mahony_filter_t mh; mahony_init(&mh, (zf_real)8.0, (zf_real)0.0);
    madgwick_fd_t md;   madgwick_fd_init(&md, 0.13);
    madgwick_t mg;      madgwick_init(&mg, (zf_real)0.13);
    madgwick_plain_t mp; madgwick_plain_init(&mp, (zf_real)0.13);
    mekf_filter_t mk;   mekf_init(&mk, (zf_real)SIGMA_G2, (zf_real)SIGMA_A,
                                  (zf_real)SIGMA_M, (zf_real)0.0);

    double max_quest = 0, max_kobs = 0, max_zeta = 0, max_zk = 0;
    double max_mah = 0, max_fd = 0, max_mekf = 0, max_plain = 0;

    for (int i = 0; i < csv.n; i++) {
        const double *row = &csv.data[(size_t)i * CSV_COLS];
        zf_real w[3], a[3], m[3];
        double wd[3], ad[3], mdg[3];
        for (int k = 0; k < 3; k++) {
            w[k] = (zf_real)row[C_W + k]; wd[k] = row[C_W + k];
            a[k] = (zf_real)row[C_A + k]; ad[k] = row[C_A + k];
            m[k] = (zf_real)row[C_M + k]; mdg[k] = row[C_M + k];
        }

        /* --- zeta (predict from i>0, then QUEST + Fisher update) --- */
        if (i > 0) zeta_predict(&zf, w, (zf_real)DT);
        zf_real b[2][3], r[2][3];
        for (int k = 0; k < 3; k++) {
            b[0][k] = a[k]; b[1][k] = m[k];
            r[0][k] = g_w[k]; r[1][k] = m_w[k];
        }
        const zf_real aw[2] = { wa, wm };
        zf_real qq[4];
        quest_solve(b, r, aw, qq);
        const zf_real kobs = kappa_obs_fisher(b, aw);
        const zf_real zobs[4] = { kobs*qq[0], kobs*qq[1], kobs*qq[2], kobs*qq[3] };
        zeta_update(&zf, zobs);

        /* --- baselines --- */
        mahony_update(&mh, w, a, m, g_w, m_w, (zf_real)DT);
        madgwick_fd_update(&md, wd, ad, mdg, g_wd, m_wd, DT);
        {
            /* analytic MARG variants take specific force (accel negated) */
            const zf_real sf[3] = { -a[0], -a[1], -a[2] };
            madgwick_update(&mg, w, sf, m, (zf_real)DT);
            madgwick_plain_update(&mp, w, sf, m, (zf_real)DT);
        }
        mekf_predict(&mk, w, (zf_real)DT);
        mekf_update_joint(&mk, a, m, g_w, m_w);

        /* --- compare --- */
        double d = qdist(qq, &row[C_QQ]);
        if (d > max_quest) max_quest = d;

        double kref = row[C_KOBS];
        d = fabs((double)kobs - kref) / (kref > 1 ? kref : 1);
        if (d > max_kobs) max_kobs = d;

        double zn = 0, zdiff = 0;
        for (int k = 0; k < 4; k++) {
            zn += row[C_ZQ + k] * row[C_ZQ + k];
            const double dd = (double)zf.zeta[k] - row[C_ZQ + k];
            zdiff += dd * dd;
        }
        d = sqrt(zdiff) / (sqrt(zn) > 1 ? sqrt(zn) : 1);
        if (d > max_zeta) max_zeta = d;

        d = fabs((double)zeta_get_concentration(&zf) - row[C_ZK])
            / (row[C_ZK] > 1 ? row[C_ZK] : 1);
        if (d > max_zk) max_zk = d;

        d = qdist(mh.q, &row[C_MQ]);      if (d > max_mah)  max_mah = d;
        {
            double dd = 0;
            for (int k = 0; k < 4; k++) dd += md.q[k] * row[C_DQ + k];
            dd = 1.0 - fabs(dd);
            if (dd > max_fd) max_fd = dd;
        }
        d = qdist(mk.q, &row[C_KQ]);      if (d > max_mekf) max_mekf = d;

        /* plain-style vs original analytic Madgwick: identical math,
         * different code structure -> agreement to rounding */
        {
            double dd = 0;
            for (int k = 0; k < 4; k++) dd += (double)mp.q[k] * (double)mg.q[k];
            dd = 1.0 - fabs(dd);
            if (dd > max_plain) max_plain = dd;
        }
    }

    printf("max deviations vs Python (per-step):\n");
    printf("  quest q_obs      1-|dot| : %.3e  (tol %.1e)\n", max_quest, (double)TOL_Q);
    printf("  kappa_obs        rel     : %.3e  (tol %.1e)\n", max_kobs, (double)TOL_REL);
    printf("  zeta state       rel     : %.3e  (tol %.1e)\n", max_zeta, (double)TOL_REL);
    printf("  zeta kappa       rel     : %.3e  (tol %.1e)\n", max_zk, (double)TOL_REL);
    printf("  mahony q         1-|dot| : %.3e  (tol %.1e)\n", max_mah, (double)TOL_Q);
    printf("  madgwick-FD q    1-|dot| : %.3e  (tol %.1e)\n", max_fd, (double)TOL_Q_FD);
    printf("  mekf q           1-|dot| : %.3e  (tol %.1e)\n", max_mekf, (double)TOL_Q);
    printf("  madgwick plain/orig q    : %.3e  (tol %.1e)\n", max_plain, (double)TOL_Q);

    const int ok = max_quest < TOL_Q && max_kobs < TOL_REL && max_zeta < TOL_REL
                && max_zk < TOL_REL && max_mah < TOL_Q && max_fd < TOL_Q_FD
                && max_mekf < TOL_Q && max_plain < TOL_Q;
    printf(ok ? "VERIFY PASS\n" : "VERIFY FAIL\n");
    csv_free(&csv);
    return ok ? 0 : 1;
}
