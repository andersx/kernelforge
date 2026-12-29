/*
 * curfp_potrf_info — reliable result of a cuSOLVER POTRF call.
 *
 * cuSOLVER (13.11, lower) reports a failure at every 64th row one position late, and reports
 * success, with a NaN in the factor, if it is the last row of the block. So besides the info value,
 * look for the first diagonal element of the factor that is not positive.
 */
#include "cuda/curfp/curfp_internal.h"

template <class T>
__global__ static void k_first_bad(const T *D, long ld, int c, int *out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < c; i += gridDim.x * blockDim.x)
        if (!(D[i + (long)i * ld] > (T)0)) atomicMin(out, i + 1); /* true for NaN as well */
}

template <class T>
static curfpStatus_t potrf_info(
    int c, const T *D, long ld, int *dev, int *info, cudaStream_t stream
) {
    int h[2] = {0, 0};
    int blocks = (c + 255) / 256;
    if (blocks > 1024) blocks = 1024;
    if (blocks < 1) blocks = 1;
    CURFP_CHECK_CUDA(cudaMemsetAsync(dev + 1, 0x7f, sizeof(int), stream)); /* > any index */
    k_first_bad<T><<<blocks, 256, 0, stream>>>(D, ld, c, dev + 1);
    CURFP_CHECK_CUDA(cudaGetLastError());
    CURFP_CHECK_CUDA(cudaMemcpyAsync(h, dev, sizeof(h), cudaMemcpyDeviceToHost, stream));
    CURFP_CHECK_CUDA(cudaStreamSynchronize(stream));
    *info = h[0];
    if (h[1] <= c && (h[0] <= 0 || h[1] < h[0])) *info = h[1];
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfp_potrf_info(
    int c, const float *D, long ld, int *dev, int *info, cudaStream_t stream
) {
    return potrf_info(c, D, ld, dev, info, stream);
}

curfpStatus_t curfp_potrf_info(
    int c, const double *D, long ld, int *dev, int *info, cudaStream_t stream
) {
    return potrf_info(c, D, ld, dev, info, stream);
}
