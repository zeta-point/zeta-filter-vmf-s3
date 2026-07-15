/* madgwick_plain.c — the analytical MARG algorithm of madgwick.c
 * (Madgwick 2011), rewritten in the plain helper-based style used by the
 * other filters in this benchmark (mahony.c, mekf.c): reference-equation
 * structure, quatmath helpers, explicit loops, no hand-hoisted shared
 * subexpressions. Exists to make the cost comparison style-symmetric;
 * verified step-by-step against madgwick.c (identical mathematics, so the
 * two agree to rounding).
 *
 * For a unit prior quaternion the predicted body-frame direction of an
 * earth-frame reference v is written in the inhomogeneous form used by the
 * original algorithm,
 *     pred(q) = v + 2 qv x (qv x v) - 2 q0 (qv x v),
 * whose algebraic Jacobian in q (v held constant, as in the original) is
 *     d pred/d q0 = -2 c,                          c = qv x v,
 *     d pred/d qv = -2 [c]x - 2 [qv]x [v]x + 2 q0 [v]x.
 * The corrective step is s = J^T (pred - meas) summed over both reference
 * vectors, normalized, and applied against the gyro quaternion rate. */
#include "madgwick_plain.h"
#include "quatmath.h"

void madgwick_plain_init(madgwick_plain_t *f, zf_real beta)
{
    f->q[0] = (zf_real)1; f->q[1] = f->q[2] = f->q[3] = (zf_real)0;
    f->beta = beta;
}

static void skew(const zf_real v[3], zf_real S[3][3])
{
    S[0][0] = (zf_real)0; S[0][1] = -v[2];        S[0][2] = v[1];
    S[1][0] = v[2];       S[1][1] = (zf_real)0;   S[1][2] = -v[0];
    S[2][0] = -v[1];      S[2][1] = v[0];         S[2][2] = (zf_real)0;
}

static void mat3_mult(const zf_real A[3][3], const zf_real B[3][3],
                      zf_real C[3][3])
{
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            zf_real s = (zf_real)0;
            for (int k = 0; k < 3; k++) s += A[i][k] * B[k][j];
            C[i][j] = s;
        }
}

/* s += J^T (pred - meas) for one earth-frame reference vector v */
static void grad_accum(const zf_real q[4], const zf_real v[3],
                       const zf_real meas[3], zf_real s[4])
{
    const zf_real q0 = q[0];
    const zf_real qv[3] = { q[1], q[2], q[3] };

    zf_real c[3], cc[3], resid[3];
    vec3_cross(qv, v, c);
    vec3_cross(qv, c, cc);
    for (int i = 0; i < 3; i++)
        resid[i] = v[i] + (zf_real)2*cc[i] - (zf_real)2*q0*c[i] - meas[i];

    zf_real Cx[3][3], Qx[3][3], Vx[3][3], QV[3][3], J[3][4];
    skew(c, Cx);
    skew(qv, Qx);
    skew(v, Vx);
    mat3_mult(Qx, Vx, QV);
    for (int i = 0; i < 3; i++) {
        J[i][0] = (zf_real)-2 * c[i];
        for (int j = 0; j < 3; j++)
            J[i][j+1] = (zf_real)2 * (q0*Vx[i][j] - Cx[i][j] - QV[i][j]);
    }

    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 3; i++)
            s[j] += J[i][j] * resid[i];
}

void madgwick_plain_update(madgwick_plain_t *f, const zf_real omega[3],
                           const zf_real accel[3], const zf_real mag[3],
                           zf_real dt)
{
    /* rate of change of quaternion from gyroscope: 0.5 q ⊗ [0, ω] */
    const zf_real wq[4] = { (zf_real)0, omega[0], omega[1], omega[2] };
    zf_real qdot[4];
    quat_mult(f->q, wq, qdot);
    for (int i = 0; i < 4; i++) qdot[i] *= (zf_real)0.5;

    const zf_real an = vec3_norm(accel);
    const zf_real mn = vec3_norm(mag);
    if (an > (zf_real)1e-10 && mn > (zf_real)1e-10) {
        const zf_real a_n[3] = { accel[0]/an, accel[1]/an, accel[2]/an };
        const zf_real m_n[3] = { mag[0]/mn, mag[1]/mn, mag[2]/mn };

        /* earth-frame magnetic reference [bx, 0, bz] from the current
         * estimate. The published algorithm's residual rows carry the
         * half-magnitude convention of its "_2bx/_2bz" variables (the
         * resulting residual component parallel to the prediction is
         * radial and removed by the final normalization); the factor 0.5
         * reproduces it exactly, keeping this implementation
         * step-equivalent to madgwick.c. */
        zf_real h[3];
        quat_rotate(f->q, m_n, h);
        const zf_real b_e[3] = { (zf_real)0.5 * ZF_SQRT(h[0]*h[0] + h[1]*h[1]),
                                 (zf_real)0, (zf_real)0.5 * h[2] };
        const zf_real g_e[3] = { (zf_real)0, (zf_real)0, (zf_real)1 };

        zf_real s[4] = { (zf_real)0, (zf_real)0, (zf_real)0, (zf_real)0 };
        grad_accum(f->q, g_e, a_n, s);
        grad_accum(f->q, b_e, m_n, s);

        const zf_real sn = ZF_SQRT(s[0]*s[0] + s[1]*s[1]
                                   + s[2]*s[2] + s[3]*s[3]);
        if (sn > (zf_real)1e-12)
            for (int i = 0; i < 4; i++)
                qdot[i] -= f->beta * s[i] / sn;
    }

    for (int i = 0; i < 4; i++) f->q[i] += qdot[i] * dt;
    quat_normalize(f->q);
}
