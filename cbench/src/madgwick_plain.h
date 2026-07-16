#ifndef MADGWICK_PLAIN_H
#define MADGWICK_PLAIN_H

#include "zf_types.h"

/* Plain-style implementation of the analytical MARG gradient-descent
 * filter (Madgwick 2011): identical mathematics to madgwick.c, written in
 * the same helper-based, unshared style as the other filters in this
 * benchmark. See madgwick_plain.c for details. */

typedef struct {
    zf_real q[4];
    zf_real beta;
} madgwick_plain_t;

void madgwick_plain_init(madgwick_plain_t *f, zf_real beta);
void madgwick_plain_update(madgwick_plain_t *f, const zf_real omega[3],
                           const zf_real accel[3], const zf_real mag[3],
                           zf_real dt);

#endif
