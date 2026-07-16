/* mekf.h — Multiplicative EKF, 6-state error model (attitude + gyro bias),
 * joint two-vector update with 6x6 gain and Joseph-form covariance update.
 * Mirrors simulation/run.py (class MEKFFilter, update_joint path).
 */
#ifndef MEKF_H
#define MEKF_H

#include "zf_types.h"

typedef struct {
    zf_real q[4];
    zf_real bias[3];
    zf_real P[6][6];
    zf_real Qc[6][6];
    zf_real r_accel;   /* sigma_a^2 */
    zf_real r_mag;     /* sigma_m^2 */
} mekf_filter_t;

void mekf_init(mekf_filter_t *f, zf_real sigma_g_sq, zf_real sigma_a,
               zf_real sigma_m, zf_real sigma_bg_sq);
void mekf_predict(mekf_filter_t *f, const zf_real omega[3], zf_real dt);
void mekf_update_joint(mekf_filter_t *f, const zf_real accel[3], const zf_real mag[3],
                       const zf_real gravity_ref[3], const zf_real mag_ref[3]);

#endif /* MEKF_H */
