/* quest.h — QUEST attitude determination (two vector observations) and the
 * Fisher-information measurement concentration kappa_obs = 12 / tr(F^-1).
 */
#ifndef QUEST_H
#define QUEST_H

#include "zf_types.h"

/* Solve Wahba's problem for n=2 weighted vector pairs via the classical QUEST
 * characteristic-equation + Newton-Raphson approach (Shuster & Oh 1981).
 * b: body-frame measurements (normalized internally), r: unit reference
 * vectors, a: weights a_i = 1/sigma_i^2. Output q_obs scalar-first, q[0]>=0. */
void quest_solve(const zf_real b[2][3], const zf_real r[2][3],
                 const zf_real a[2], zf_real q_out[4]);

/* kappa_obs = 12 / tr(F^-1),  F = sum_i a_i (I - b_i b_i^T)  (3x3).
 * Returns 0 when the geometry is degenerate (collinear vectors). */
zf_real kappa_obs_fisher(const zf_real b[2][3], const zf_real a[2]);

#endif /* QUEST_H */
