/* quatmath.h — quaternion and small-vector operations.
 * Hamilton convention, scalar-first q = [w, x, y, z]. Mirrors simulation/run.py.
 */
#ifndef QUATMATH_H
#define QUATMATH_H

#include "zf_types.h"

zf_real vec3_dot(const zf_real a[3], const zf_real b[3]);
zf_real vec3_norm(const zf_real a[3]);
void    vec3_cross(const zf_real a[3], const zf_real b[3], zf_real out[3]);

zf_real quat_dot(const zf_real a[4], const zf_real b[4]);
zf_real quat_norm(const zf_real q[4]);
void    quat_mult(const zf_real q[4], const zf_real p[4], zf_real out[4]);
void    quat_conj(const zf_real q[4], zf_real out[4]);
void    quat_rotate(const zf_real q[4], const zf_real v[3], zf_real out[3]);
void    quat_from_axis_angle(const zf_real axis[3], zf_real angle, zf_real out[4]);
void    quat_normalize(zf_real q[4]);
/* Angular error (rad) between two unit quaternions, double-cover aware. */
zf_real quat_error_angle(const zf_real q_true[4], const zf_real q_est[4]);
/* Integrate quaternion by body rate omega over dt: q <- normalize(q ⊗ dq(omega*dt)) */
void    quat_integrate(zf_real q[4], const zf_real omega[3], zf_real dt);

#endif /* QUATMATH_H */
