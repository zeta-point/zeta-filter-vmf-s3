#include "quatmath.h"

zf_real vec3_dot(const zf_real a[3], const zf_real b[3])
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

zf_real vec3_norm(const zf_real a[3])
{
    return ZF_SQRT(vec3_dot(a, a));
}

void vec3_cross(const zf_real a[3], const zf_real b[3], zf_real out[3])
{
    out[0] = a[1]*b[2] - a[2]*b[1];
    out[1] = a[2]*b[0] - a[0]*b[2];
    out[2] = a[0]*b[1] - a[1]*b[0];
}

zf_real quat_dot(const zf_real a[4], const zf_real b[4])
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
}

zf_real quat_norm(const zf_real q[4])
{
    return ZF_SQRT(quat_dot(q, q));
}

void quat_mult(const zf_real q[4], const zf_real p[4], zf_real out[4])
{
    const zf_real w1 = q[0], x1 = q[1], y1 = q[2], z1 = q[3];
    const zf_real w2 = p[0], x2 = p[1], y2 = p[2], z2 = p[3];
    out[0] = w1*w2 - x1*x2 - y1*y2 - z1*z2;
    out[1] = w1*x2 + x1*w2 + y1*z2 - z1*y2;
    out[2] = w1*y2 - x1*z2 + y1*w2 + z1*x2;
    out[3] = w1*z2 + x1*y2 - y1*x2 + z1*w2;
}

void quat_conj(const zf_real q[4], zf_real out[4])
{
    out[0] = q[0]; out[1] = -q[1]; out[2] = -q[2]; out[3] = -q[3];
}

void quat_rotate(const zf_real q[4], const zf_real v[3], zf_real out[3])
{
    zf_real vq[4] = { (zf_real)0, v[0], v[1], v[2] };
    zf_real qc[4], t[4], r[4];
    quat_conj(q, qc);
    quat_mult(q, vq, t);
    quat_mult(t, qc, r);
    out[0] = r[1]; out[1] = r[2]; out[2] = r[3];
}

void quat_from_axis_angle(const zf_real axis[3], zf_real angle, zf_real out[4])
{
    const zf_real n = vec3_norm(axis);
    const zf_real s = ZF_SIN(angle / 2), c = ZF_COS(angle / 2);
    out[0] = c;
    out[1] = axis[0] / n * s;
    out[2] = axis[1] / n * s;
    out[3] = axis[2] / n * s;
}

void quat_normalize(zf_real q[4])
{
    const zf_real n = quat_norm(q);
    if (n < ZF_EPS_NORM) {
        q[0] = (zf_real)1; q[1] = q[2] = q[3] = (zf_real)0;
        return;
    }
    q[0] /= n; q[1] /= n; q[2] /= n; q[3] /= n;
}

zf_real quat_error_angle(const zf_real q_true[4], const zf_real q_est[4])
{
    zf_real qc[4], e[4];
    quat_conj(q_true, qc);
    quat_mult(qc, q_est, e);
    zf_real w = ZF_FABS(e[0]);
    if (w > (zf_real)1) w = (zf_real)1;
    return (zf_real)2 * ZF_ACOS(w);
}

void quat_integrate(zf_real q[4], const zf_real omega[3], zf_real dt)
{
    const zf_real angle = vec3_norm(omega) * dt;
    if (angle > ZF_EPS_ANG) {
        zf_real dq[4], qn[4];
        quat_from_axis_angle(omega, angle, dq);
        quat_mult(q, dq, qn);
        q[0] = qn[0]; q[1] = qn[1]; q[2] = qn[2]; q[3] = qn[3];
        quat_normalize(q);
    }
}
