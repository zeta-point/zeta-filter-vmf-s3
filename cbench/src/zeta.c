#include "zeta.h"
#include "quatmath.h"

void zeta_init(zeta_filter_t *f, zf_real sigma_g_sq)
{
    f->zeta[0] = f->zeta[1] = f->zeta[2] = f->zeta[3] = (zf_real)0;
    f->sigma_g_sq = sigma_g_sq;
    f->alpha = (zf_real)2 / (zf_real)3;
}

void zeta_predict(zeta_filter_t *f, const zf_real omega[3], zf_real dt)
{
    const zf_real kappa = quat_norm(f->zeta);
    if (kappa < ZF_EPS_NORM)
        return;  /* zero state: total uncertainty, nothing to predict */

    zf_real mu[4] = { f->zeta[0]/kappa, f->zeta[1]/kappa,
                      f->zeta[2]/kappa, f->zeta[3]/kappa };

    quat_integrate(mu, omega, dt);  /* unitary rotation of the direction */

    /* exact rational decay of the magnitude (Riccati concentration dynamics) */
    const zf_real kappa_new = kappa / ((zf_real)1 + f->alpha * f->sigma_g_sq * kappa * dt);

    f->zeta[0] = kappa_new * mu[0];
    f->zeta[1] = kappa_new * mu[1];
    f->zeta[2] = kappa_new * mu[2];
    f->zeta[3] = kappa_new * mu[3];
}

void zeta_update(zeta_filter_t *f, const zf_real zeta_obs[4])
{
    /* antipodal selection, then additive natural-parameter fusion */
    const zf_real d = quat_dot(f->zeta, zeta_obs);
    const zf_real s = (d < (zf_real)0) ? (zf_real)-1 : (zf_real)1;
    f->zeta[0] += s * zeta_obs[0];
    f->zeta[1] += s * zeta_obs[1];
    f->zeta[2] += s * zeta_obs[2];
    f->zeta[3] += s * zeta_obs[3];
}

void zeta_get_quaternion(const zeta_filter_t *f, zf_real q[4])
{
    const zf_real n = quat_norm(f->zeta);
    if (n < ZF_EPS_NORM) {
        q[0] = (zf_real)1; q[1] = q[2] = q[3] = (zf_real)0;
        return;
    }
    q[0] = f->zeta[0]/n; q[1] = f->zeta[1]/n; q[2] = f->zeta[2]/n; q[3] = f->zeta[3]/n;
}

zf_real zeta_get_concentration(const zeta_filter_t *f)
{
    return quat_norm(f->zeta);
}
