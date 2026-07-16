#include "mahony.h"
#include "quatmath.h"

void mahony_init(mahony_filter_t *f, zf_real kp, zf_real ki)
{
    f->q[0] = (zf_real)1; f->q[1] = f->q[2] = f->q[3] = (zf_real)0;
    f->bias[0] = f->bias[1] = f->bias[2] = (zf_real)0;
    f->kp = kp; f->ki = ki;
}

static void integrate_rate(zf_real q[4], const zf_real w[3], zf_real dt)
{
    /* q <- normalize(q + 0.5 q ⊗ [0,w] dt)  — matches the Python reference */
    const zf_real wq[4] = { (zf_real)0, w[0], w[1], w[2] };
    zf_real qd[4];
    quat_mult(q, wq, qd);
    q[0] += (zf_real)0.5 * qd[0] * dt;
    q[1] += (zf_real)0.5 * qd[1] * dt;
    q[2] += (zf_real)0.5 * qd[2] * dt;
    q[3] += (zf_real)0.5 * qd[3] * dt;
    quat_normalize(q);
}

void mahony_update(mahony_filter_t *f, const zf_real omega[3],
                   const zf_real accel[3], const zf_real mag[3],
                   const zf_real gravity_ref[3], const zf_real mag_ref[3],
                   zf_real dt)
{
    const zf_real an = vec3_norm(accel);
    const zf_real mn = vec3_norm(mag);
    if (an < (zf_real)1e-10 || mn < (zf_real)1e-10) {
        integrate_rate(f->q, omega, dt);
        return;
    }

    const zf_real a_body[3] = { accel[0]/an, accel[1]/an, accel[2]/an };
    const zf_real m_body[3] = { mag[0]/mn, mag[1]/mn, mag[2]/mn };

    zf_real qc[4], v_pred[3], w_pred[3];
    quat_conj(f->q, qc);
    quat_rotate(qc, gravity_ref, v_pred);
    quat_rotate(qc, mag_ref, w_pred);

    zf_real e_a[3], e_m[3], e[3];
    vec3_cross(a_body, v_pred, e_a);
    vec3_cross(m_body, w_pred, e_m);
    e[0] = e_a[0] + e_m[0]; e[1] = e_a[1] + e_m[1]; e[2] = e_a[2] + e_m[2];

    zf_real w_corr[3];
    for (int i = 0; i < 3; i++) {
        f->bias[i] += f->ki * e[i] * dt;
        w_corr[i] = omega[i] + f->kp * e[i] + f->bias[i];
    }

    integrate_rate(f->q, w_corr, dt);
}
