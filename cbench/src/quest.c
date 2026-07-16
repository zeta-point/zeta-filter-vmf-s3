#include "quest.h"
#include "quatmath.h"

/* trace of the adjugate of a symmetric 3x3 (sum of 2x2 principal minors) */
static zf_real adj_trace_sym3(const zf_real S[3][3])
{
    return (S[1][1]*S[2][2] - S[1][2]*S[2][1])
         + (S[0][0]*S[2][2] - S[0][2]*S[2][0])
         + (S[0][0]*S[1][1] - S[0][1]*S[1][0]);
}

static zf_real det3(const zf_real S[3][3])
{
    return S[0][0]*(S[1][1]*S[2][2] - S[1][2]*S[2][1])
         - S[0][1]*(S[1][0]*S[2][2] - S[1][2]*S[2][0])
         + S[0][2]*(S[1][0]*S[2][1] - S[1][1]*S[2][0]);
}

void quest_solve(const zf_real b[2][3], const zf_real r[2][3],
                 const zf_real a[2], zf_real q_out[4])
{
    /* Normalize weights to sum 1: the optimal quaternion is invariant to
     * weight scale, and O(1) magnitudes keep the quartic well conditioned
     * in single precision. */
    const zf_real asum = a[0] + a[1];
    const zf_real an[2] = { a[0] / asum, a[1] / asum };

    /* attitude profile matrix B = sum a_i b_hat_i r_i^T */
    zf_real B[3][3] = {{0}};
    for (int i = 0; i < 2; i++) {
        zf_real n = vec3_norm(b[i]);
        zf_real bh[3] = { b[i][0], b[i][1], b[i][2] };
        if (n > (zf_real)1e-10) { bh[0] /= n; bh[1] /= n; bh[2] /= n; }
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++)
                B[j][k] += an[i] * bh[j] * r[i][k];
    }

    zf_real S[3][3];
    for (int j = 0; j < 3; j++)
        for (int k = 0; k < 3; k++)
            S[j][k] = B[j][k] + B[k][j];

    const zf_real sigma = B[0][0] + B[1][1] + B[2][2];
    const zf_real Z[3] = { B[1][2] - B[2][1], B[2][0] - B[0][2], B[0][1] - B[1][0] };

    const zf_real kap = adj_trace_sym3(S);
    const zf_real Delta = det3(S);

    zf_real SZ[3], SSZ[3];
    for (int j = 0; j < 3; j++)
        SZ[j] = S[j][0]*Z[0] + S[j][1]*Z[1] + S[j][2]*Z[2];
    for (int j = 0; j < 3; j++)
        SSZ[j] = S[j][0]*SZ[0] + S[j][1]*SZ[1] + S[j][2]*SZ[2];

    const zf_real ZZ  = Z[0]*Z[0] + Z[1]*Z[1] + Z[2]*Z[2];
    const zf_real ZSZ = Z[0]*SZ[0] + Z[1]*SZ[1] + Z[2]*SZ[2];
    const zf_real ZSSZ= Z[0]*SSZ[0] + Z[1]*SSZ[1] + Z[2]*SSZ[2];

    const zf_real ca = sigma*sigma - kap;
    const zf_real cb = sigma*sigma + ZZ;
    const zf_real cc = Delta + ZSZ;
    const zf_real cd = ZSSZ;

    /* Newton-Raphson on f(l) = l^4 - (a+b) l^2 - c l + (a b + c sigma - d),
     * starting from l0 = 1 (normalized weight sum; loss ~0 at optimum). */
    zf_real lam = (zf_real)1;
    for (int it = 0; it < 4; it++) {
        const zf_real l2 = lam*lam;
        const zf_real f  = l2*l2 - (ca+cb)*l2 - cc*lam + (ca*cb + cc*sigma - cd);
        const zf_real fp = (zf_real)4*l2*lam - (zf_real)2*(ca+cb)*lam - cc;
        if (ZF_FABS(fp) < ZF_EPS_NORM) break;
        const zf_real step = f / fp;
        lam -= step;
        if (ZF_FABS(step) <= ZF_FABS(lam) * (zf_real)1e-14) break;
    }

    /* optimal quaternion from the Rodrigues-parameter closed form */
    const zf_real alpha = lam*lam - sigma*sigma + kap;
    const zf_real beta  = lam - sigma;
    const zf_real gamma = (lam + sigma)*alpha - Delta;

    zf_real X[3];
    for (int j = 0; j < 3; j++)
        X[j] = alpha*Z[j] + beta*SZ[j] + SSZ[j];

    zf_real q[4] = { gamma, X[0], X[1], X[2] };
    quat_normalize(q);
    if (q[0] < (zf_real)0) { q[0] = -q[0]; q[1] = -q[1]; q[2] = -q[2]; q[3] = -q[3]; }
    q_out[0] = q[0]; q_out[1] = q[1]; q_out[2] = q[2]; q_out[3] = q[3];
}

zf_real kappa_obs_fisher(const zf_real b[2][3], const zf_real a[2])
{
    /* kappa_obs = 4 * lambda_min(F),  F = sum a_i (I - b_i b_i^T): the
     * conservative (minimax) isotropic projection of the QUEST Fisher
     * information — the largest isotropic information dominated by F on
     * every axis. For two vectors, lambda_min has the closed form
     *   [(a1+a2) - sqrt((a1+a2)^2 - 4 a1 a2 sin^2(delta))] / 2
     * with delta the angle between the unit measurements; evaluated in the
     * rationalized form below for single-precision stability. */
    const zf_real n0 = vec3_norm(b[0]);
    const zf_real n1 = vec3_norm(b[1]);
    if (n0 < (zf_real)1e-12 || n1 < (zf_real)1e-12)
        return (zf_real)0;
    const zf_real c = vec3_dot(b[0], b[1]) / (n0 * n1);
    zf_real s2 = (zf_real)1 - c * c;         /* sin^2(delta) */
    if (s2 <= (zf_real)1e-9)
        return (zf_real)0;  /* collinear: unobservable geometry */
    const zf_real S = a[0] + a[1];
    const zf_real x = (zf_real)4 * a[0] * a[1] * s2;
    zf_real disc = S * S - x;
    if (disc < (zf_real)0) disc = (zf_real)0;
    const zf_real lam_min = x / ((zf_real)2 * (S + ZF_SQRT(disc)));
    return (zf_real)4 * lam_min;
}
