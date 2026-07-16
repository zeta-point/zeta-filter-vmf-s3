/* madgwick.h — Madgwick MARG filters, two variants:
 *
 * 1. madgwick_t / madgwick_update: the original analytical-Jacobian MARG
 *    algorithm (Madgwick, Harrison & Vaidyanathan 2011) whose ~277 op/cycle
 *    figure is cited in the article. Used for cycle counting. Assumes the
 *    accelerometer measures specific force ("up" at rest) and derives the
 *    magnetic reference b = [bx, 0, bz] from the measurement itself.
 *
 * 2. madgwick_fd_t / madgwick_fd_update: double-precision port of the
 *    finite-difference gradient variant used by the Python reference
 *    implementation (simulation/run.py) — for per-step output verification
 *    only, never benchmarked.
 */
#ifndef MADGWICK_H
#define MADGWICK_H

#include "zf_types.h"

typedef struct {
    zf_real q[4];
    zf_real beta;
} madgwick_t;

void madgwick_init(madgwick_t *f, zf_real beta);
/* omega rad/s; accel = specific force (negate simulated gravity-direction
 * readings); mag in any consistent units. */
void madgwick_update(madgwick_t *f, const zf_real omega[3],
                     const zf_real accel[3], const zf_real mag[3], zf_real dt);

typedef struct {
    double q[4];
    double beta;
} madgwick_fd_t;

void madgwick_fd_init(madgwick_fd_t *f, double beta);
void madgwick_fd_update(madgwick_fd_t *f, const double omega[3],
                        const double accel[3], const double mag[3],
                        const double gravity_ref[3], const double mag_ref[3],
                        double dt);

#endif /* MADGWICK_H */
