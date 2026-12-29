/*
 * Shared RFP partition parameters for the Cholesky routines
 * (curfpSpftrf, curfpDpftrf, curfpDpftrfOz, and curfp_oz::Layout).
 */
#ifndef CURFP_DPFTRF_PARAMS_H
#define CURFP_DPFTRF_PARAMS_H

#include "cuda/curfp/curfp_internal.h"

typedef struct {
    cublasFillMode_t fill11;
    int dim11;
    long off11;
    int lda11;

    cublasSideMode_t trsm_side;
    cublasFillMode_t trsm_fill;
    cublasOperation_t trsm_op;
    long trsm_a_off;
    long trsm_b_off;
    int trsm_m, trsm_n;
    int trsm_lda, trsm_ldb;

    cublasFillMode_t syrk_fill;
    cublasOperation_t syrk_op;
    int syrk_n, syrk_k;
    long syrk_a_off;
    int syrk_lda;
    long syrk_c_off;
    int syrk_ldc;

    cublasFillMode_t fill22;
    int dim22;
    long off22;
    int lda22;
    int info22_offset;
} dpftrf_params_t;

static inline void get_dpftrf_params(
    int nisodd, int normaltransr, int lower, int n, int n1, int n2, int nk, dpftrf_params_t *p
) {
    if (nisodd) {
        if (normaltransr) {
            if (lower) {
                p->fill11 = CUBLAS_FILL_MODE_LOWER;
                p->dim11 = n1;
                p->off11 = 0;
                p->lda11 = n;
                p->trsm_side = CUBLAS_SIDE_RIGHT;
                p->trsm_fill = CUBLAS_FILL_MODE_LOWER;
                p->trsm_op = CUBLAS_OP_T;
                p->trsm_m = n2;
                p->trsm_n = n1;
                p->trsm_a_off = 0;
                p->trsm_b_off = n1;
                p->trsm_lda = n;
                p->trsm_ldb = n;
                p->syrk_fill = CUBLAS_FILL_MODE_UPPER;
                p->syrk_op = CUBLAS_OP_N;
                p->syrk_n = n2;
                p->syrk_k = n1;
                p->syrk_a_off = n1;
                p->syrk_lda = n;
                p->syrk_c_off = n;
                p->syrk_ldc = n;
                p->fill22 = CUBLAS_FILL_MODE_UPPER;
                p->dim22 = n2;
                p->off22 = n;
                p->lda22 = n;
                p->info22_offset = n1;
            } else {
                p->fill11 = CUBLAS_FILL_MODE_LOWER;
                p->dim11 = n1;
                p->off11 = n2;
                p->lda11 = n;
                p->trsm_side = CUBLAS_SIDE_LEFT;
                p->trsm_fill = CUBLAS_FILL_MODE_LOWER;
                p->trsm_op = CUBLAS_OP_N;
                p->trsm_m = n1;
                p->trsm_n = n2;
                p->trsm_a_off = n2;
                p->trsm_b_off = 0;
                p->trsm_lda = n;
                p->trsm_ldb = n;
                p->syrk_fill = CUBLAS_FILL_MODE_UPPER;
                p->syrk_op = CUBLAS_OP_T;
                p->syrk_n = n2;
                p->syrk_k = n1;
                p->syrk_a_off = 0;
                p->syrk_lda = n;
                p->syrk_c_off = n1;
                p->syrk_ldc = n;
                p->fill22 = CUBLAS_FILL_MODE_UPPER;
                p->dim22 = n2;
                p->off22 = n1;
                p->lda22 = n;
                p->info22_offset = n1;
            }
        } else {
            if (lower) {
                p->fill11 = CUBLAS_FILL_MODE_UPPER;
                p->dim11 = n1;
                p->off11 = 0;
                p->lda11 = n1;
                p->trsm_side = CUBLAS_SIDE_LEFT;
                p->trsm_fill = CUBLAS_FILL_MODE_UPPER;
                p->trsm_op = CUBLAS_OP_T;
                p->trsm_m = n1;
                p->trsm_n = n2;
                p->trsm_a_off = 0;
                p->trsm_b_off = (long)n1 * n1;
                p->trsm_lda = n1;
                p->trsm_ldb = n1;
                p->syrk_fill = CUBLAS_FILL_MODE_LOWER;
                p->syrk_op = CUBLAS_OP_T;
                p->syrk_n = n2;
                p->syrk_k = n1;
                p->syrk_a_off = (long)n1 * n1;
                p->syrk_lda = n1;
                p->syrk_c_off = 1;
                p->syrk_ldc = n1;
                p->fill22 = CUBLAS_FILL_MODE_LOWER;
                p->dim22 = n2;
                p->off22 = 1;
                p->lda22 = n1;
                p->info22_offset = n1;
            } else {
                p->fill11 = CUBLAS_FILL_MODE_UPPER;
                p->dim11 = n1;
                p->off11 = (long)n2 * n2;
                p->lda11 = n2;
                p->trsm_side = CUBLAS_SIDE_RIGHT;
                p->trsm_fill = CUBLAS_FILL_MODE_UPPER;
                p->trsm_op = CUBLAS_OP_N;
                p->trsm_m = n2;
                p->trsm_n = n1;
                p->trsm_a_off = (long)n2 * n2;
                p->trsm_b_off = 0;
                p->trsm_lda = n2;
                p->trsm_ldb = n2;
                p->syrk_fill = CUBLAS_FILL_MODE_LOWER;
                p->syrk_op = CUBLAS_OP_N;
                p->syrk_n = n2;
                p->syrk_k = n1;
                p->syrk_a_off = 0;
                p->syrk_lda = n2;
                p->syrk_c_off = (long)n1 * n2;
                p->syrk_ldc = n2;
                p->fill22 = CUBLAS_FILL_MODE_LOWER;
                p->dim22 = n2;
                p->off22 = (long)n1 * n2;
                p->lda22 = n2;
                p->info22_offset = n1;
            }
        }
    } else {
        if (normaltransr) {
            if (lower) {
                p->fill11 = CUBLAS_FILL_MODE_LOWER;
                p->dim11 = nk;
                p->off11 = 1;
                p->lda11 = n + 1;
                p->trsm_side = CUBLAS_SIDE_RIGHT;
                p->trsm_fill = CUBLAS_FILL_MODE_LOWER;
                p->trsm_op = CUBLAS_OP_T;
                p->trsm_m = nk;
                p->trsm_n = nk;
                p->trsm_a_off = 1;
                p->trsm_b_off = nk + 1;
                p->trsm_lda = n + 1;
                p->trsm_ldb = n + 1;
                p->syrk_fill = CUBLAS_FILL_MODE_UPPER;
                p->syrk_op = CUBLAS_OP_N;
                p->syrk_n = nk;
                p->syrk_k = nk;
                p->syrk_a_off = nk + 1;
                p->syrk_lda = n + 1;
                p->syrk_c_off = 0;
                p->syrk_ldc = n + 1;
                p->fill22 = CUBLAS_FILL_MODE_UPPER;
                p->dim22 = nk;
                p->off22 = 0;
                p->lda22 = n + 1;
                p->info22_offset = nk;
            } else {
                p->fill11 = CUBLAS_FILL_MODE_LOWER;
                p->dim11 = nk;
                p->off11 = nk + 1;
                p->lda11 = n + 1;
                p->trsm_side = CUBLAS_SIDE_LEFT;
                p->trsm_fill = CUBLAS_FILL_MODE_LOWER;
                p->trsm_op = CUBLAS_OP_N;
                p->trsm_m = nk;
                p->trsm_n = nk;
                p->trsm_a_off = nk + 1;
                p->trsm_b_off = 0;
                p->trsm_lda = n + 1;
                p->trsm_ldb = n + 1;
                p->syrk_fill = CUBLAS_FILL_MODE_UPPER;
                p->syrk_op = CUBLAS_OP_T;
                p->syrk_n = nk;
                p->syrk_k = nk;
                p->syrk_a_off = 0;
                p->syrk_lda = n + 1;
                p->syrk_c_off = nk;
                p->syrk_ldc = n + 1;
                p->fill22 = CUBLAS_FILL_MODE_UPPER;
                p->dim22 = nk;
                p->off22 = nk;
                p->lda22 = n + 1;
                p->info22_offset = nk;
            }
        } else {
            if (lower) {
                p->fill11 = CUBLAS_FILL_MODE_UPPER;
                p->dim11 = nk;
                p->off11 = nk;
                p->lda11 = nk;
                p->trsm_side = CUBLAS_SIDE_LEFT;
                p->trsm_fill = CUBLAS_FILL_MODE_UPPER;
                p->trsm_op = CUBLAS_OP_T;
                p->trsm_m = nk;
                p->trsm_n = nk;
                p->trsm_a_off = nk;
                p->trsm_b_off = (long)nk * (nk + 1);
                p->trsm_lda = nk;
                p->trsm_ldb = nk;
                p->syrk_fill = CUBLAS_FILL_MODE_LOWER;
                p->syrk_op = CUBLAS_OP_T;
                p->syrk_n = nk;
                p->syrk_k = nk;
                p->syrk_a_off = (long)nk * (nk + 1);
                p->syrk_lda = nk;
                p->syrk_c_off = 0;
                p->syrk_ldc = nk;
                p->fill22 = CUBLAS_FILL_MODE_LOWER;
                p->dim22 = nk;
                p->off22 = 0;
                p->lda22 = nk;
                p->info22_offset = nk;
            } else {
                p->fill11 = CUBLAS_FILL_MODE_UPPER;
                p->dim11 = nk;
                p->off11 = (long)nk * (nk + 1);
                p->lda11 = nk;
                p->trsm_side = CUBLAS_SIDE_RIGHT;
                p->trsm_fill = CUBLAS_FILL_MODE_UPPER;
                p->trsm_op = CUBLAS_OP_N;
                p->trsm_m = nk;
                p->trsm_n = nk;
                p->trsm_a_off = (long)nk * (nk + 1);
                p->trsm_b_off = 0;
                p->trsm_lda = nk;
                p->trsm_ldb = nk;
                p->syrk_fill = CUBLAS_FILL_MODE_LOWER;
                p->syrk_op = CUBLAS_OP_N;
                p->syrk_n = nk;
                p->syrk_k = nk;
                p->syrk_a_off = 0;
                p->syrk_lda = nk;
                p->syrk_c_off = (long)nk * nk;
                p->syrk_ldc = nk;
                p->fill22 = CUBLAS_FILL_MODE_LOWER;
                p->dim22 = nk;
                p->off22 = (long)nk * nk;
                p->lda22 = nk;
                p->info22_offset = nk;
            }
        }
    }
}

#endif /* CURFP_DPFTRF_PARAMS_H */
