#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <assert.h>

// Utility: next power of two
inline int next_pow2(int v) {
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v++;
    return v;
}

// Kernel:
// - One block per pixel
// - Threads per block = padK (next pow2 of K), but only first K threads hold actual data
// Alphas layout: alphas[pixel_idx * K + i]
// Colors layout: colors[(pixel_idx * K + i) * 3 + c]
// Output: image[pixel_idx * 3 + c]
template<int PAD_K>
__global__ void splat_pixel_kernel(
    int H, int W, int K,
    const float* __restrict__ alphas,    // (H*W*K)
    const float* __restrict__ colors,    // (H*W*K*3)
    float* __restrict__ image            // (H*W*3)
) {
    extern __shared__ float s_mem[]; // shared mem dynamic; we will partition it
    // We'll allocate:
    // s_alpha[PAD_K]
    // s_b[PAD_K] = (1 - alpha)
    // s_scan[PAD_K] (for Blelloch)
    // s_col_r[PAD_K], s_col_g[PAD_K], s_col_b[PAD_K]
    float* s_alpha = s_mem;
    float* s_b = s_alpha + PAD_K;
    float* s_scan = s_b + PAD_K;
    float* s_col_r = s_scan + PAD_K;
    float* s_col_g = s_col_r + PAD_K;
    float* s_col_b = s_col_g + PAD_K;

    const int pixel_idx = blockIdx.x;
    const int t = threadIdx.x;

    // load data for this pixel
    int baseA = pixel_idx * K;
    int baseC = pixel_idx * K * 3;

    // initialize shared arrays (threads >= K set neutral values)
    float a_val = 0.0f;
    float r = 0.0f, g = 0.0f, bcol = 0.0f;
    if (t < K) {
        a_val = alphas[baseA + t];
        r = colors[(baseA + t) * 3 + 0];
        g = colors[(baseA + t) * 3 + 1];
        bcol = colors[(baseA + t) * 3 + 2];
        // clamp alpha
        if (a_val < 0.0f) a_val = 0.0f;
        if (a_val > 1.0f) a_val = 1.0f;
    } else {
        a_val = 0.0f;
        r = g = bcol = 0.0f;
    }

    // store alpha and b = 1 - alpha
    s_alpha[t] = a_val;
    s_b[t] = 1.0f - a_val;

    // prepare scan array: copy s_b to s_scan for Blelloch (we'll compute inclusive/exclusive product)
    s_scan[t] = s_b[t];

    __syncthreads();

    // ---- Blelloch scan (upsweep and downsweep) to compute exclusive product of s_b ----
    // After this, s_scan[t] will contain the exclusive product: product_{j < t} s_b[j]
    // This code assumes PAD_K is a power of two.
    // Upsweep (reduce)
    for (int offset = 1; offset < PAD_K; offset <<= 1) {
        int idx = (t + 1) * offset * 2 - 1;
        if (idx < PAD_K) {
            int left = idx - offset;
            // multiply the right node by left node (product)
            s_scan[idx] *= s_scan[left];
        }
        __syncthreads();
    }

    // Save total product at the end if needed (not used here explicitly)
    if (t == 0) {
        // set root to 1 to start downsweep (convert to exclusive)
        s_scan[PAD_K - 1] = 1.0f;
    }
    __syncthreads();

    // Downsweep
    for (int offset = PAD_K >> 1; offset >= 1; offset >>= 1) {
        int idx = (t + 1) * offset * 2 - 1;
        if (idx < PAD_K) {
            int left = idx - offset;
            float left_val = s_scan[left];
            float right_val = s_scan[idx];
            // right becomes right * left
            s_scan[left] = right_val;
            s_scan[idx] = right_val * left_val;
        }
        __syncthreads();
    }

    // Now s_scan[t] is exclusive product of s_b (i.e., product_{j < t} (1 - alpha_j) )
    float T_i = s_scan[t]; // exclusive product

    // load colors into shared arrays
    s_col_r[t] = r;
    s_col_g[t] = g;
    s_col_b[t] = bcol;

    __syncthreads();

    // compute contribution: alpha_i * T_i * color_i
    float contrib_r = s_alpha[t] * T_i * s_col_r[t];
    float contrib_g = s_alpha[t] * T_i * s_col_g[t];
    float contrib_b = s_alpha[t] * T_i * s_col_b[t];

    // parallel reduction to sum contributions across threads (PAD_K must be power of two)
    // We reuse s_col_r/g/b as reduction buffers.
    s_col_r[t] = contrib_r;
    s_col_g[t] = contrib_g;
    s_col_b[t] = contrib_b;
    __syncthreads();

    // tree reduction in shared mem
    for (int stride = PAD_K >> 1; stride > 0; stride >>= 1) {
        if (t < stride) {
            s_col_r[t] += s_col_r[t + stride];
            s_col_g[t] += s_col_g[t + stride];
            s_col_b[t] += s_col_b[t + stride];
        }
        __syncthreads();
    }

    // thread 0 writes the pixel color
    if (t == 0) {
        int outBase = pixel_idx * 3;
        image[outBase + 0] = s_col_r[0];
        image[outBase + 1] = s_col_g[0];
        image[outBase + 2] = s_col_b[0];
    }
}

// Host-side wrapper to launch the kernel
void launch_splat(
    int H, int W, int K,
    const float* d_alphas,   // device pointers
    const float* d_colors,
    float* d_image
) {
    int pixels = H * W;
    int padK = next_pow2(K);
    // choose blockDim = padK (but hardware limit per block must be respected)
    if (padK > 1024) {
        fprintf(stderr, "PAD_K too large: %d\n", padK);
        exit(1);
    }
    int blockDim = padK;
    int gridDim = pixels;

    // compute shared mem size (floats)
    size_t shared_floats = padK * ( /*s_alpha*/1 + /*s_b*/1 + /*s_scan*/1 + /*s_col_r*/1 + /*s_col_g*/1 + /*s_col_b*/1 );
    size_t shared_bytes = shared_floats * sizeof(float);

    // instantiate templated kernel for several common padding sizes (fast path)
    switch(padK) {
        case 1:
            splat_pixel_kernel<1><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
        case 2:
            splat_pixel_kernel<2><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
        case 4:
            splat_pixel_kernel<4><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
        case 8:
            splat_pixel_kernel<8><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
        case 16:
            splat_pixel_kernel<16><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
        case 32:
            splat_pixel_kernel<32><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
        case 64:
            splat_pixel_kernel<64><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
        case 128:
            splat_pixel_kernel<128><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
        case 256:
            splat_pixel_kernel<256><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
        case 512:
            splat_pixel_kernel<512><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
        case 1024:
            splat_pixel_kernel<1024><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
        default:
            // generic fallback (shouldn't get here due to next_pow2)
            splat_pixel_kernel<128><<<gridDim, blockDim, shared_bytes>>>(H,W,K,d_alphas,d_colors,d_image);
            break;
    }

    cudaDeviceSynchronize();
}

// Simple test host code that allocates random inputs and runs the kernel
int main(){
    const int H = 64;
    const int W = 64;
    const int K = 20; // max gaussians per pixel
    int pixels = H * W;

    size_t alphas_bytes = sizeof(float) * pixels * K;
    size_t colors_bytes = sizeof(float) * pixels * K * 3;
    size_t image_bytes = sizeof(float) * pixels * 3;

    // host buffers
    float* h_alphas = (float*)malloc(alphas_bytes);
    float* h_colors = (float*)malloc(colors_bytes);
    float* h_image = (float*)malloc(image_bytes);

    // fill with toy random data (in practice fill with per-pixel projected alphas/colors)
    for (int p = 0; p < pixels; ++p) {
        for (int i = 0; i < K; ++i) {
            // bias toward small alpha
            float a = (float)rand() / RAND_MAX * 0.3f;
            h_alphas[p * K + i] = a;
            h_colors[(p * K + i) * 3 + 0] = (float)rand() / RAND_MAX;
            h_colors[(p * K + i) * 3 + 1] = (float)rand() / RAND_MAX;
            h_colors[(p * K + i) * 3 + 2] = (float)rand() / RAND_MAX;
        }
    }

    // device buffers
    float *d_alphas, *d_colors, *d_image;
    cudaMalloc((void**)&d_alphas, alphas_bytes);
    cudaMalloc((void**)&d_colors, colors_bytes);
    cudaMalloc((void**)&d_image, image_bytes);
    cudaMemset(d_image, 0, image_bytes);

    cudaMemcpy(d_alphas, h_alphas, alphas_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_colors, h_colors, colors_bytes, cudaMemcpyHostToDevice);

    // launch
    launch_splat(H, W, K, d_alphas, d_colors, d_image);

    // copy back
    cudaMemcpy(h_image, d_image, image_bytes, cudaMemcpyDeviceToHost);

    // print first few pixels
    for (int p = 0; p < 10; ++p) {
        printf("pixel %d color = %f %f %f\n", p, h_image[p*3+0], h_image[p*3+1], h_image[p*3+2]);
    }

    // cleanup
    cudaFree(d_alphas);
    cudaFree(d_colors);
    cudaFree(d_image);
    free(h_alphas);
    free(h_colors);
    free(h_image);

    return 0;
}