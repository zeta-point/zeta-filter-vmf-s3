#include "madgwick.h"
#include <math.h>

void madgwick_init(madgwick_t *f, zf_real beta)
{
    f->q[0] = (zf_real)1; f->q[1] = f->q[2] = f->q[3] = (zf_real)0;
    f->beta = beta;
}

/* Original analytical-Jacobian MARG update (Madgwick 2011). */
void madgwick_update(madgwick_t *f, const zf_real omega[3],
                     const zf_real accel[3], const zf_real mag[3], zf_real dt)
{
    zf_real q0 = f->q[0], q1 = f->q[1], q2 = f->q[2], q3 = f->q[3];
    const zf_real gx = omega[0], gy = omega[1], gz = omega[2];
    zf_real ax = accel[0], ay = accel[1], az = accel[2];
    zf_real mx = mag[0], my = mag[1], mz = mag[2];

    /* rate of change of quaternion from gyroscope */
    zf_real qDot0 = (zf_real)0.5 * (-q1*gx - q2*gy - q3*gz);
    zf_real qDot1 = (zf_real)0.5 * ( q0*gx + q2*gz - q3*gy);
    zf_real qDot2 = (zf_real)0.5 * ( q0*gy - q1*gz + q3*gx);
    zf_real qDot3 = (zf_real)0.5 * ( q0*gz + q1*gy - q2*gx);

    zf_real an = ZF_SQRT(ax*ax + ay*ay + az*az);
    zf_real mn = ZF_SQRT(mx*mx + my*my + mz*mz);
    if (an > (zf_real)1e-10 && mn > (zf_real)1e-10) {
        ax /= an; ay /= an; az /= an;
        mx /= mn; my /= mn; mz /= mn;

        /* auxiliary variables */
        const zf_real _2q0mx = (zf_real)2*q0*mx, _2q0my = (zf_real)2*q0*my, _2q0mz = (zf_real)2*q0*mz;
        const zf_real _2q1mx = (zf_real)2*q1*mx;
        const zf_real _2q0 = (zf_real)2*q0, _2q1 = (zf_real)2*q1, _2q2 = (zf_real)2*q2, _2q3 = (zf_real)2*q3;
        const zf_real _2q0q2 = (zf_real)2*q0*q2, _2q2q3 = (zf_real)2*q2*q3;
        const zf_real q0q0 = q0*q0, q0q1 = q0*q1, q0q2 = q0*q2, q0q3 = q0*q3;
        const zf_real q1q1 = q1*q1, q1q2 = q1*q2, q1q3 = q1*q3;
        const zf_real q2q2 = q2*q2, q2q3 = q2*q3, q3q3 = q3*q3;

        /* reference direction of Earth's magnetic field */
        const zf_real hx = mx*q0q0 - _2q0my*q3 + _2q0mz*q2 + mx*q1q1 + _2q1*my*q2
                         + _2q1*mz*q3 - mx*q2q2 - mx*q3q3;
        const zf_real hy = _2q0mx*q3 + my*q0q0 - _2q0mz*q1 + _2q1mx*q2 - my*q1q1
                         + my*q2q2 + _2q2*mz*q3 - my*q3q3;
        const zf_real _2bx = ZF_SQRT(hx*hx + hy*hy);
        const zf_real _2bz = -_2q0mx*q2 + _2q0my*q1 + mz*q0q0 + _2q1mx*q3 - mz*q1q1
                           + _2q2*my*q3 - mz*q2q2 + mz*q3q3;
        const zf_real _4bx = (zf_real)2*_2bx, _4bz = (zf_real)2*_2bz;

        /* gradient descent corrective step (original formulation) */
        zf_real s0 = -_2q2*((zf_real)2*q1q3 - _2q0q2 - ax) + _2q1*((zf_real)2*q0q1 + _2q2q3 - ay)
            - _2bz*q2*(_2bx*((zf_real)0.5 - q2q2 - q3q3) + _2bz*(q1q3 - q0q2) - mx)
            + (-_2bx*q3 + _2bz*q1)*(_2bx*(q1q2 - q0q3) + _2bz*(q0q1 + q2q3) - my)
            + _2bx*q2*(_2bx*(q0q2 + q1q3) + _2bz*((zf_real)0.5 - q1q1 - q2q2) - mz);
        zf_real s1 = _2q3*((zf_real)2*q1q3 - _2q0q2 - ax) + _2q0*((zf_real)2*q0q1 + _2q2q3 - ay)
            - (zf_real)4*q1*((zf_real)1 - (zf_real)2*q1q1 - (zf_real)2*q2q2 - az)
            + _2bz*q3*(_2bx*((zf_real)0.5 - q2q2 - q3q3) + _2bz*(q1q3 - q0q2) - mx)
            + (_2bx*q2 + _2bz*q0)*(_2bx*(q1q2 - q0q3) + _2bz*(q0q1 + q2q3) - my)
            + (_2bx*q3 - _4bz*q1)*(_2bx*(q0q2 + q1q3) + _2bz*((zf_real)0.5 - q1q1 - q2q2) - mz);
        zf_real s2 = -_2q0*((zf_real)2*q1q3 - _2q0q2 - ax) + _2q3*((zf_real)2*q0q1 + _2q2q3 - ay)
            - (zf_real)4*q2*((zf_real)1 - (zf_real)2*q1q1 - (zf_real)2*q2q2 - az)
            + (-_4bx*q2 - _2bz*q0)*(_2bx*((zf_real)0.5 - q2q2 - q3q3) + _2bz*(q1q3 - q0q2) - mx)
            + (_2bx*q1 + _2bz*q3)*(_2bx*(q1q2 - q0q3) + _2bz*(q0q1 + q2q3) - my)
            + (_2bx*q0 - _4bz*q2)*(_2bx*(q0q2 + q1q3) + _2bz*((zf_real)0.5 - q1q1 - q2q2) - mz);
        zf_real s3 = _2q1*((zf_real)2*q1q3 - _2q0q2 - ax) + _2q2*((zf_real)2*q0q1 + _2q2q3 - ay)
            + (-_4bx*q3 + _2bz*q1)*(_2bx*((zf_real)0.5 - q2q2 - q3q3) + _2bz*(q1q3 - q0q2) - mx)
            + (-_2bx*q0 + _2bz*q2)*(_2bx*(q1q2 - q0q3) + _2bz*(q0q1 + q2q3) - my)
            + _2bx*q1*(_2bx*(q0q2 + q1q3) + _2bz*((zf_real)0.5 - q1q1 - q2q2) - mz);

        const zf_real sn = ZF_SQRT(s0*s0 + s1*s1 + s2*s2 + s3*s3);
        if (sn > (zf_real)1e-12) {
            qDot0 -= f->beta * s0 / sn;
            qDot1 -= f->beta * s1 / sn;
            qDot2 -= f->beta * s2 / sn;
            qDot3 -= f->beta * s3 / sn;
        }
    }

    q0 += qDot0 * dt; q1 += qDot1 * dt; q2 += qDot2 * dt; q3 += qDot3 * dt;
    const zf_real n = ZF_SQRT(q0*q0 + q1*q1 + q2*q2 + q3*q3);
    f->q[0] = q0/n; f->q[1] = q1/n; f->q[2] = q2/n; f->q[3] = q3/n;
}

/* ---------------------------------------------------------------------- */
/* Finite-difference variant: exact double-precision port of the Python
 * reference (simulation/run.py, class MadgwickFilter). Verification only. */

static void fd_quat_mult(const double q[4], const double p[4], double out[4])
{
    out[0] = q[0]*p[0] - q[1]*p[1] - q[2]*p[2] - q[3]*p[3];
    out[1] = q[0]*p[1] + q[1]*p[0] + q[2]*p[3] - q[3]*p[2];
    out[2] = q[0]*p[2] - q[1]*p[3] + q[2]*p[0] + q[3]*p[1];
    out[3] = q[0]*p[3] + q[1]*p[2] - q[2]*p[1] + q[3]*p[0];
}

static void fd_rotate_conj(const double q[4], const double v[3], double out[3])
{
    const double qc[4] = { q[0], -q[1], -q[2], -q[3] };
    const double vq[4] = { 0.0, v[0], v[1], v[2] };
    double t[4], r[4];
    fd_quat_mult(qc, vq, t);
    const double qcc[4] = { qc[0], -qc[1], -qc[2], -qc[3] };
    fd_quat_mult(t, qcc, r);
    out[0] = r[1]; out[1] = r[2]; out[2] = r[3];
}

static double fd_cost(const double q_in[4], const double accel[3], const double mag[3],
                      const double gravity_ref[3], const double mag_ref[3])
{
    double n = sqrt(q_in[0]*q_in[0] + q_in[1]*q_in[1] + q_in[2]*q_in[2] + q_in[3]*q_in[3]);
    const double q[4] = { q_in[0]/n, q_in[1]/n, q_in[2]/n, q_in[3]/n };

    double g_pred[3], m_pred[3];
    fd_rotate_conj(q, gravity_ref, g_pred);
    fd_rotate_conj(q, mag_ref, m_pred);

    const double an = sqrt(accel[0]*accel[0] + accel[1]*accel[1] + accel[2]*accel[2]);
    const double mn = sqrt(mag[0]*mag[0] + mag[1]*mag[1] + mag[2]*mag[2]);

    double c = 0.0;
    for (int i = 0; i < 3; i++) {
        const double dg = g_pred[i] - accel[i]/an;
        const double dm = m_pred[i] - mag[i]/mn;
        c += dg*dg + dm*dm;
    }
    return c;
}

void madgwick_fd_init(madgwick_fd_t *f, double beta)
{
    f->q[0] = 1.0; f->q[1] = f->q[2] = f->q[3] = 0.0;
    f->beta = beta;
}

void madgwick_fd_update(madgwick_fd_t *f, const double omega[3],
                        const double accel[3], const double mag[3],
                        const double gravity_ref[3], const double mag_ref[3],
                        double dt)
{
    const double an = sqrt(accel[0]*accel[0] + accel[1]*accel[1] + accel[2]*accel[2]);
    const double mn = sqrt(mag[0]*mag[0] + mag[1]*mag[1] + mag[2]*mag[2]);

    const double wq[4] = { 0.0, omega[0], omega[1], omega[2] };
    double qd[4];
    fd_quat_mult(f->q, wq, qd);
    for (int i = 0; i < 4; i++) qd[i] *= 0.5;

    if (an >= 1e-10 && mn >= 1e-10) {
        const double eps = 1e-6;
        double grad[4];
        const double c0 = fd_cost(f->q, accel, mag, gravity_ref, mag_ref);
        for (int j = 0; j < 4; j++) {
            double qp[4] = { f->q[0], f->q[1], f->q[2], f->q[3] };
            qp[j] += eps;
            grad[j] = (fd_cost(qp, accel, mag, gravity_ref, mag_ref) - c0) / eps;
        }
        const double gn = sqrt(grad[0]*grad[0] + grad[1]*grad[1] + grad[2]*grad[2] + grad[3]*grad[3]);
        if (gn > 1e-10)
            for (int j = 0; j < 4; j++) grad[j] /= gn;
        for (int j = 0; j < 4; j++) qd[j] -= f->beta * grad[j];
    }

    for (int j = 0; j < 4; j++) f->q[j] += qd[j] * dt;
    const double n = sqrt(f->q[0]*f->q[0] + f->q[1]*f->q[1] + f->q[2]*f->q[2] + f->q[3]*f->q[3]);
    for (int j = 0; j < 4; j++) f->q[j] /= n;
}
