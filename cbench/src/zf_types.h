/* zf_types.h — precision selection for the filter benchmark.
 *
 * Default: single-precision float (Cortex-M4F FPv4-SP has no double FPU).
 * Build with -DZF_DOUBLE for the double-precision verification build.
 */
#ifndef ZF_TYPES_H
#define ZF_TYPES_H

#include <math.h>

#if defined(ZF_COUNT_OPS) && defined(__cplusplus)
/* Operation-counting build: zf_real is a wrapper class whose operators
 * increment global counters, so the exact number of scalar arithmetic
 * operations executed per filter cycle can be measured (not estimated).
 * Compile the C sources as C++ with -DZF_COUNT_OPS (see `make ops`).
 */
struct zf_ops_counters {
    unsigned long long add, mul, div, sqrt_, trig, cmp;
};
extern zf_ops_counters zf_ops;

struct zf_real {
    double v;
    zf_real() : v(0.0) {}
    zf_real(double x) : v(x) {}
    explicit operator double() const { return v; }
};

inline zf_real operator+(zf_real a, zf_real b) { zf_ops.add++; return zf_real(a.v + b.v); }
inline zf_real operator-(zf_real a, zf_real b) { zf_ops.add++; return zf_real(a.v - b.v); }
inline zf_real operator-(zf_real a)            { zf_ops.add++; return zf_real(-a.v); }
inline zf_real operator*(zf_real a, zf_real b) { zf_ops.mul++; return zf_real(a.v * b.v); }
inline zf_real operator/(zf_real a, zf_real b) { zf_ops.div++; return zf_real(a.v / b.v); }
inline zf_real &operator+=(zf_real &a, zf_real b) { zf_ops.add++; a.v += b.v; return a; }
inline zf_real &operator-=(zf_real &a, zf_real b) { zf_ops.add++; a.v -= b.v; return a; }
inline zf_real &operator*=(zf_real &a, zf_real b) { zf_ops.mul++; a.v *= b.v; return a; }
inline zf_real &operator/=(zf_real &a, zf_real b) { zf_ops.div++; a.v /= b.v; return a; }
inline bool operator<(zf_real a, zf_real b)  { zf_ops.cmp++; return a.v < b.v; }
inline bool operator>(zf_real a, zf_real b)  { zf_ops.cmp++; return a.v > b.v; }
inline bool operator<=(zf_real a, zf_real b) { zf_ops.cmp++; return a.v <= b.v; }
inline bool operator>=(zf_real a, zf_real b) { zf_ops.cmp++; return a.v >= b.v; }
inline bool operator==(zf_real a, zf_real b) { zf_ops.cmp++; return a.v == b.v; }
inline bool operator!=(zf_real a, zf_real b) { zf_ops.cmp++; return a.v != b.v; }

inline zf_real zf_sqrt(zf_real x) { zf_ops.sqrt_++; return zf_real(sqrt(x.v)); }
inline zf_real zf_sin(zf_real x)  { zf_ops.trig++;  return zf_real(sin(x.v)); }
inline zf_real zf_cos(zf_real x)  { zf_ops.trig++;  return zf_real(cos(x.v)); }
inline zf_real zf_acos(zf_real x) { zf_ops.trig++;  return zf_real(acos(x.v)); }
inline zf_real zf_fabs(zf_real x) { return zf_real(fabs(x.v)); }

#define ZF_SQRT(x)  zf_sqrt(x)
#define ZF_SIN(x)   zf_sin(x)
#define ZF_COS(x)   zf_cos(x)
#define ZF_ACOS(x)  zf_acos(x)
#define ZF_FABS(x)  zf_fabs(x)
#define ZF_EPS_NORM zf_real(1e-15)
#define ZF_EPS_ANG  zf_real(1e-12)

#elif defined(ZF_DOUBLE)
typedef double zf_real;
#define ZF_SQRT(x)  sqrt(x)
#define ZF_SIN(x)   sin(x)
#define ZF_COS(x)   cos(x)
#define ZF_ACOS(x)  acos(x)
#define ZF_FABS(x)  fabs(x)
#define ZF_EPS_NORM 1e-15
#define ZF_EPS_ANG  1e-12
#else
typedef float zf_real;
#define ZF_SQRT(x)  sqrtf(x)
#define ZF_SIN(x)   sinf(x)
#define ZF_COS(x)   cosf(x)
#define ZF_ACOS(x)  acosf(x)
#define ZF_FABS(x)  fabsf(x)
#define ZF_EPS_NORM 1e-15f
#define ZF_EPS_ANG  1e-12f
#endif

#endif /* ZF_TYPES_H */
