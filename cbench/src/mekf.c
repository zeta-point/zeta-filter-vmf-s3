#include "mekf.h"
#include "quatmath.h"
#include <string.h>

void mekf_init(mekf_filter_t *f, zf_real sigma_g_sq, zf_real sigma_a,
               zf_real sigma_m, zf_real sigma_bg_sq)
{
    for (int i = 0; i < 4; i++) f->q[i] = (zf_real)0;
    for (int i = 0; i < 3; i++) f->bias[i] = (zf_real)0;
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) { f->P[i][j] = (zf_real)0; f->Qc[i][j] = (zf_real)0; }
    f->q[0] = (zf_real)1;
    for (int i = 0; i < 3; i++) {
        f->P[i][i] = (zf_real)1;
        f->P[i+3][i+3] = (zf_real)0.01;
        f->Qc[i][i] = sigma_g_sq;
        f->Qc[i+3][i+3] = sigma_bg_sq;
    }
    f->r_accel = sigma_a * sigma_a;
    f->r_mag = sigma_m * sigma_m;
}

void mekf_predict(mekf_filter_t *f, const zf_real omega[3], zf_real dt)
{
    const zf_real w[3] = { omega[0] - f->bias[0], omega[1] - f->bias[1],
                           omega[2] - f->bias[2] };
    quat_integrate(f->q, w, dt);

    /* Phi = I + F dt with F = [[-skew(w), -I], [0, 0]] */
    zf_real Phi[6][6] = {{0}};
    for (int i = 0; i < 6; i++) Phi[i][i] = (zf_real)1;
    Phi[0][1] =  w[2]*dt; Phi[0][2] = -w[1]*dt;
    Phi[1][0] = -w[2]*dt; Phi[1][2] =  w[0]*dt;
    Phi[2][0] =  w[1]*dt; Phi[2][1] = -w[0]*dt;
    Phi[0][3] = -dt; Phi[1][4] = -dt; Phi[2][5] = -dt;

    /* P = Phi P Phi^T + Qc dt */
    zf_real T[6][6], Pn[6][6];
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            zf_real s = (zf_real)0;
            for (int k = 0; k < 6; k++) s += Phi[i][k] * f->P[k][j];
            T[i][j] = s;
        }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            zf_real s = (zf_real)0;
            for (int k = 0; k < 6; k++) s += T[i][k] * Phi[j][k];
            Pn[i][j] = s + f->Qc[i][j] * dt;
        }
    memcpy(f->P, Pn, sizeof(Pn));
}

/* Gauss-Jordan 6x6 inverse with partial pivoting. Returns 0 on success. */
static int inv6(const zf_real A[6][6], zf_real Ainv[6][6])
{
    zf_real M[6][12];
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) { M[i][j] = A[i][j]; M[i][j+6] = (zf_real)0; }
        M[i][i+6] = (zf_real)1;
    }
    for (int c = 0; c < 6; c++) {
        int piv = c;
        for (int rr = c+1; rr < 6; rr++)
            if (ZF_FABS(M[rr][c]) > ZF_FABS(M[piv][c])) piv = rr;
        if (ZF_FABS(M[piv][c]) < ZF_EPS_NORM) return -1;
        if (piv != c)
            for (int j = 0; j < 12; j++) { zf_real t = M[c][j]; M[c][j] = M[piv][j]; M[piv][j] = t; }
        const zf_real d = M[c][c];
        for (int j = 0; j < 12; j++) M[c][j] /= d;
        for (int rr = 0; rr < 6; rr++) {
            if (rr == c) continue;
            const zf_real fct = M[rr][c];
            if (fct == (zf_real)0) continue;
            for (int j = 0; j < 12; j++) M[rr][j] -= fct * M[c][j];
        }
    }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) Ainv[i][j] = M[i][j+6];
    return 0;
}

void mekf_update_joint(mekf_filter_t *f, const zf_real accel[3], const zf_real mag[3],
                       const zf_real gravity_ref[3], const zf_real mag_ref[3])
{
    const zf_real an = vec3_norm(accel);
    const zf_real mn = vec3_norm(mag);
    if (an < (zf_real)1e-10 || mn < (zf_real)1e-10) return;

    const zf_real a_body[3] = { accel[0]/an, accel[1]/an, accel[2]/an };
    const zf_real m_body[3] = { mag[0]/mn, mag[1]/mn, mag[2]/mn };

    zf_real qc[4], a_pred[3], m_pred[3];
    quat_conj(f->q, qc);
    quat_rotate(qc, gravity_ref, a_pred);
    quat_rotate(qc, mag_ref, m_pred);

    zf_real z[6];
    for (int i = 0; i < 3; i++) {
        z[i] = a_body[i] - a_pred[i];
        z[i+3] = m_body[i] - m_pred[i];
    }

    /* H(6x6): rows 0-2 = [skew(a_pred), 0], rows 3-5 = [skew(m_pred), 0] */
    zf_real H[6][6] = {{0}};
    H[0][1] = -a_pred[2]; H[0][2] =  a_pred[1];
    H[1][0] =  a_pred[2]; H[1][2] = -a_pred[0];
    H[2][0] = -a_pred[1]; H[2][1] =  a_pred[0];
    H[3][1] = -m_pred[2]; H[3][2] =  m_pred[1];
    H[4][0] =  m_pred[2]; H[4][2] = -m_pred[0];
    H[5][0] = -m_pred[1]; H[5][1] =  m_pred[0];

    zf_real Rn[6];
    for (int i = 0; i < 3; i++) {
        Rn[i] = f->r_accel / (an*an);
        Rn[i+3] = f->r_mag / (mn*mn);
    }

    /* S = H P H^T + R;  K = P H^T S^-1 */
    zf_real PHt[6][6], S[6][6], Sinv[6][6], K[6][6];
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            zf_real s = (zf_real)0;
            for (int k = 0; k < 6; k++) s += f->P[i][k] * H[j][k];
            PHt[i][j] = s;
        }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            zf_real s = (zf_real)0;
            for (int k = 0; k < 6; k++) s += H[i][k] * PHt[k][j];
            S[i][j] = s + (i == j ? Rn[i] : (zf_real)0);
        }
    if (inv6(S, Sinv) != 0) return;
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            zf_real s = (zf_real)0;
            for (int k = 0; k < 6; k++) s += PHt[i][k] * Sinv[k][j];
            K[i][j] = s;
        }

    zf_real dx[6];
    for (int i = 0; i < 6; i++) {
        zf_real s = (zf_real)0;
        for (int k = 0; k < 6; k++) s += K[i][k] * z[k];
        dx[i] = s;
    }

    quat_integrate(f->q, dx, (zf_real)1);  /* delta_theta as axis-angle over unit dt */
    f->bias[0] += dx[3]; f->bias[1] += dx[4]; f->bias[2] += dx[5];

    /* Joseph form: P = (I-KH) P (I-KH)^T + K R K^T */
    zf_real IKH[6][6], T[6][6], Pn[6][6];
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            zf_real s = (zf_real)0;
            for (int k = 0; k < 6; k++) s += K[i][k] * H[k][j];
            IKH[i][j] = (i == j ? (zf_real)1 : (zf_real)0) - s;
        }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            zf_real s = (zf_real)0;
            for (int k = 0; k < 6; k++) s += IKH[i][k] * f->P[k][j];
            T[i][j] = s;
        }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            zf_real s = (zf_real)0;
            for (int k = 0; k < 6; k++) s += T[i][k] * IKH[j][k];
            /* + K R K^T with diagonal R */
            zf_real krk = (zf_real)0;
            for (int k = 0; k < 6; k++) krk += K[i][k] * Rn[k] * K[j][k];
            Pn[i][j] = s + krk;
        }
    memcpy(f->P, Pn, sizeof(Pn));
}
