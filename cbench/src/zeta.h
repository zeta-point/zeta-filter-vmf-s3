/* zeta.h — the Zeta filter: vMF natural-parameter attitude filter on S^3. */
#ifndef ZETA_H
#define ZETA_H

#include "zf_types.h"

typedef struct {
    zf_real zeta[4];      /* state: kappa * mu in R^4 */
    zf_real sigma_g_sq;   /* gyro continuous-time noise intensity (rad^2/s) */
    zf_real alpha;        /* 2/(p-1) = 2/3 on S^3 */
} zeta_filter_t;

void zeta_init(zeta_filter_t *f, zf_real sigma_g_sq);
void zeta_predict(zeta_filter_t *f, const zf_real omega[3], zf_real dt);
void zeta_update(zeta_filter_t *f, const zf_real zeta_obs[4]);
void zeta_get_quaternion(const zeta_filter_t *f, zf_real q[4]);
zf_real zeta_get_concentration(const zeta_filter_t *f);

#endif /* ZETA_H */
