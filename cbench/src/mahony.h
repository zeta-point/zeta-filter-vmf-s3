/* mahony.h — Mahony explicit complementary filter (PI, two vector aids). */
#ifndef MAHONY_H
#define MAHONY_H

#include "zf_types.h"

typedef struct {
    zf_real q[4];
    zf_real bias[3];
    zf_real kp, ki;
} mahony_filter_t;

void mahony_init(mahony_filter_t *f, zf_real kp, zf_real ki);
void mahony_update(mahony_filter_t *f, const zf_real omega[3],
                   const zf_real accel[3], const zf_real mag[3],
                   const zf_real gravity_ref[3], const zf_real mag_ref[3],
                   zf_real dt);

#endif /* MAHONY_H */
