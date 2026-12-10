// V3: CUDA preprocess (letterbox) and postprocess (YOLOv8 decode + NMS).
// Same inputs/outputs as the CPU code in src/real.c, which is linked in as the reference.
//
//   gcc -O2 -fopenmp -c src/real.c src/stages.c
//   nvcc -O2 -arch=sm_75 -fmad=false -Isrc cuda/v3_cuda.cu real.o stages.o -Xcompiler -fopenmp -lgomp -o v3_bench
//   ./v3_bench v3_data.bin            (v3_data.bin from cuda/make_v3_data.py)
//
// CUDA memory spaces used (course topics):
//   __constant__ : letterbox geometry + thresholds. Every thread reads the same values,
//                  so the constant cache broadcasts them in one transaction per warp.
//   __shared__   : NMS tiles. A block loads 64 boxes once and every thread compares its
//                  own box against all 64 (64x reuse instead of 64 global reads).
//   global       : frames, network input/output tensors, candidate lists, NMS bitmask.
// -fmad=false stops the compiler from fusing a*b+c into one FMA instruction, so the GPU does
// exactly the same float operations as the CPU code -> bit-identical results.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "real.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {                     \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); } } while (0)

struct Geo {
    int VW, VH, S, NEW_W, NEW_H, PAD_X, PAD_Y, ROWS, COLS;
    float SCALE, SX, SY, CONF, IOU;
};
__constant__ Geo G;

// ---------------------------------------------------------------- preprocess
// One thread per output pixel; blockIdx.z = frame index inside the batch.
// Identical arithmetic (and order of operations) to real_preprocess().
__global__ void letterbox_kernel(const unsigned char *__restrict__ frames, float *__restrict__ blobs) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= G.S || y >= G.S) return;
    const unsigned char *src = frames + (size_t)blockIdx.z * G.VW * G.VH * 3;
    float *R = blobs + (size_t)blockIdx.z * 3 * G.S * G.S, *Gr = R + G.S * G.S, *B = Gr + G.S * G.S;
    int o = y * G.S + x, iy = y - G.PAD_Y, ix = x - G.PAD_X;
    if (iy < 0 || iy >= G.NEW_H || ix < 0 || ix >= G.NEW_W) {
        const float pad = 114.0f / 255.0f;
        R[o] = pad; Gr[o] = pad; B[o] = pad;
        return;
    }
    float fx = (ix + 0.5f) * G.SX - 0.5f, fy = (iy + 0.5f) * G.SY - 0.5f;
    if (fx < 0) fx = 0;
    if (fy < 0) fy = 0;
    int x0 = (int)fx, y0 = (int)fy;
    int x1 = x0 + 1 < G.VW ? x0 + 1 : G.VW - 1, y1 = y0 + 1 < G.VH ? y0 + 1 : G.VH - 1;
    float ax = fx - x0, ay = fy - y0;
    const unsigned char *p00 = src + 3 * (y0 * G.VW + x0), *p01 = src + 3 * (y0 * G.VW + x1);
    const unsigned char *p10 = src + 3 * (y1 * G.VW + x0), *p11 = src + 3 * (y1 * G.VW + x1);
    float v[3];
    for (int c = 0; c < 3; c++)
        v[c] = (1 - ay) * ((1 - ax) * p00[c] + ax * p01[c]) + ay * ((1 - ax) * p10[c] + ax * p11[c]);
    B[o] = v[0] / 255.0f; Gr[o] = v[1] / 255.0f; R[o] = v[2] / 255.0f;
}

// ---------------------------------------------------------------- postprocess
// Candidates are stored as one 64-bit sort key: high 32 bits = inverted score bits (so an
// ascending sort gives descending score; positive floats order like their bit patterns),
// low 32 bits = anchor index (ties broken by index, exactly like the CPU qsort comparator).
__device__ __host__ inline uint64_t make_key(float score, int idx) {
    uint32_t bits;
    memcpy(&bits, &score, 4);
    return ((uint64_t)(0xFFFFFFFFu - bits) << 32) | (uint32_t)idx;
}
__device__ __host__ inline float key_score(uint64_t k) {
    uint32_t bits = 0xFFFFFFFFu - (uint32_t)(k >> 32);
    float s;
    memcpy(&s, &bits, 4);
    return s;
}
__device__ __host__ inline int key_idx(uint64_t k) { return (int)(uint32_t)k; }

// One thread per anchor: best class, then append to the candidate list if above threshold.
// Threads of a warp read consecutive anchors of the same class row -> coalesced loads.
__global__ void decode_kernel(const float *__restrict__ out, int *best_cls, uint64_t *keys, int *ncand) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= G.COLS) return;
    float bs = out[4 * G.COLS + i];
    int bc = 0;
    for (int c = 1; c < G.ROWS - 4; c++) {
        float s = out[(4 + c) * G.COLS + i];
        if (s > bs) { bs = s; bc = c; }
    }
    best_cls[i] = bc;
    if (bs > G.CONF) keys[atomicAdd(ncand, 1)] = make_key(bs, i);   // order is random here
}

// Boxes of the sorted candidates, in original-frame pixels (same formula as real.c).
__global__ void boxes_kernel(const float *__restrict__ out, const uint64_t *keys, const int *best_cls,
                             int n, float4 *boxes, int *cls) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    int i = key_idx(keys[k]);
    float cx = out[i], cy = out[G.COLS + i], w = out[2 * G.COLS + i], h = out[3 * G.COLS + i];
    float x1 = (cx - w / 2 - G.PAD_X) / G.SCALE, y1 = (cy - h / 2 - G.PAD_Y) / G.SCALE;
    float x2 = (cx + w / 2 - G.PAD_X) / G.SCALE, y2 = (cy + h / 2 - G.PAD_Y) / G.SCALE;
    x1 = fminf(fmaxf(x1, 0), (float)G.VW); x2 = fminf(fmaxf(x2, 0), (float)G.VW);
    y1 = fminf(fmaxf(y1, 0), (float)G.VH); y2 = fminf(fmaxf(y2, 0), (float)G.VH);
    boxes[k] = make_float4(x1, y1, x2, y2);
    cls[k] = best_cls[i];
}

__device__ inline float iou_dev(float4 a, float4 b) {     // same formula as iou() in real.c
    float ix = fminf(a.z, b.z) - fmaxf(a.x, b.x);
    float iy = fminf(a.w, b.w) - fmaxf(a.y, b.y);
    if (ix <= 0 || iy <= 0) return 0.0f;
    float inter = ix * iy;
    float ua = (a.z - a.x) * (a.w - a.y) + (b.z - b.x) * (b.w - b.y) - inter;
    return inter / ua;
}

#define TILE 64   // = bits in one unsigned long long
// Block (col, row) compares 64 "row" boxes with 64 "col" boxes. Bit j of mask[i][col] says:
// box i (higher score) suppresses box col*64+j (same class, IoU > threshold).
__global__ void nms_mask_kernel(int n, const float4 *__restrict__ boxes, const int *__restrict__ cls,
                                unsigned long long *mask, int col_blocks) {
    int row = blockIdx.y, col = blockIdx.x;
    if (col < row) return;                      // only later boxes can be suppressed
    int row_size = min(n - row * TILE, TILE), col_size = min(n - col * TILE, TILE);
    __shared__ float4 sbox[TILE];
    __shared__ int scls[TILE];
    int t = (int)threadIdx.x;
    if (t < col_size) {
        sbox[threadIdx.x] = boxes[col * TILE + threadIdx.x];
        scls[threadIdx.x] = cls[col * TILE + threadIdx.x];
    }
    __syncthreads();
    if (t < row_size) {
        int i = row * TILE + t;
        float4 b = boxes[i];
        int c = cls[i];
        unsigned long long bits = 0;
        for (int j = (row == col) ? t + 1 : 0; j < col_size; j++)
            if (scls[j] == c && iou_dev(b, sbox[j]) > G.IOU) bits |= 1ULL << j;
        mask[(size_t)i * col_blocks + col] = bits;
    }
}

// ---------------------------------------------------------------- helpers
struct Timer {
    cudaEvent_t a, b;
    Timer() { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    void start() { CK(cudaEventRecord(a)); }
    float stop() { CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); return ms; }
};
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s v3_data.bin\n", argv[0]); return 1; }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror(argv[1]); return 1; }
    int32_t hdr[6];
    if (fread(hdr, 4, 6, fp) != 6) { fprintf(stderr, "bad header\n"); return 1; }
    const int N = hdr[0], VW = hdr[1], VH = hdr[2], S = hdr[3], ROWS = hdr[4], COLS = hdr[5];
    const size_t FB = (size_t)VW * VH * 3, BB = (size_t)3 * S * S, OB = (size_t)ROWS * COLS;
    std::vector<unsigned char> frames(FB * N);
    std::vector<float> outs(OB * N);
    if (fread(frames.data(), 1, frames.size(), fp) != frames.size() ||
        fread(outs.data(), 4, outs.size(), fp) != outs.size()) { fprintf(stderr, "short file\n"); return 1; }
    fclose(fp);

    const float CONF = 0.25f, IOU = 0.45f;
    real_config(VW, VH, S, ROWS, COLS, CONF, IOU);
    Geo g;
    g.VW = VW; g.VH = VH; g.S = S; g.ROWS = ROWS; g.COLS = COLS; g.CONF = CONF; g.IOU = IOU;
    real_geometry(&g.NEW_W, &g.NEW_H, &g.PAD_X, &g.PAD_Y, &g.SCALE);
    g.SX = (float)VW / g.NEW_W; g.SY = (float)VH / g.NEW_H;       // as in real_preprocess()
    CK(cudaMemcpyToSymbol(G, &g, sizeof g));

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU %s, %d SMs, CC %d.%d | data: %d frames %dx%d -> %dx%d, output %dx%d\n",
           prop.name, prop.multiProcessorCount, prop.major, prop.minor, N, VW, VH, S, S, ROWS, COLS);
    FILE *csv = fopen("results_cuda.csv", "w");
    fprintf(csv, "stage,device,batch,pinned,threads,h2d_ms,kernel_ms,d2h_ms,host_ms,total_ms,batch_ms,check,hw\n");
    const char *HW = prop.name;

    // ================= CPU reference (and its timing) =================
    Frame *f = real_frame_alloc();
    std::vector<float> ref_blob(BB * N);
    std::vector<uint64_t> ref_sum(N);
    std::vector<int> ref_ndet(N);
    for (int nt : {1, 2}) {
        double tp = 0, tq = 0;
        for (int i = 0; i < N; i++) {
            memcpy(f->pix, &frames[FB * i], FB);
            double t0 = now_ms(); real_preprocess(f, nt); double t1 = now_ms();
            memcpy(f->out, &outs[OB * i], OB * 4);
            double t2 = now_ms(); real_postprocess(f, nt); double t3 = now_ms();
            tp += t1 - t0; tq += t3 - t2;
            if (nt == 1) { memcpy(&ref_blob[BB * i], f->blob, BB * 4); ref_sum[i] = real_checksum(f); ref_ndet[i] = f->ndet; }
        }
        printf("CPU %d thread(s): preprocess %.3f ms/frame, postprocess %.3f ms/frame\n", nt, tp / N, tq / N);
        fprintf(csv, "pre,cpu,1,0,%d,0,0,0,%.4f,%.4f,%.4f,reference,%s\n", nt, tp / N, tp / N, tp / N, HW);
        fprintf(csv, "post,cpu,1,0,%d,0,0,0,%.4f,%.4f,%.4f,reference,%s\n", nt, tq / N, tq / N, tq / N, HW);
    }

    // ================= GPU preprocess: batch sizes, pinned vs pageable =================
    const int BMAX = 32;
    unsigned char *d_frames; float *d_blobs;
    CK(cudaMalloc(&d_frames, FB * BMAX)); CK(cudaMalloc(&d_blobs, BB * 4 * BMAX));
    unsigned char *h_pin_f; float *h_pin_b;
    CK(cudaMallocHost(&h_pin_f, FB * BMAX)); CK(cudaMallocHost(&h_pin_b, BB * 4 * BMAX));
    std::vector<unsigned char> h_page_f(FB * BMAX);
    std::vector<float> h_page_b(BB * BMAX);
    dim3 blk(16, 16);
    letterbox_kernel<<<dim3((S + 15) / 16, (S + 15) / 16, 1), blk>>>(d_frames, d_blobs);   // warm-up
    CK(cudaDeviceSynchronize());

    printf("\n| GPU preprocess | batch | pinned | H2D ms/frame | kernel ms/frame | D2H ms/frame | total ms/frame | batch latency ms | output vs CPU |\n");
    printf("|---|---:|---|---:|---:|---:|---:|---:|---|\n");
    struct Cfg { int b; bool pin; };
    std::vector<Cfg> cfgs = {{1, false}, {8, false}, {1, true}, {2, true}, {4, true}, {8, true}, {16, true}, {32, true}};
    Timer tm;
    for (auto c : cfgs) {
        unsigned char *hf = c.pin ? h_pin_f : h_page_f.data();
        float *hb = c.pin ? h_pin_b : h_page_b.data();
        double th = 0, tk = 0, td = 0;
        long bad = 0; float maxdiff = 0;
        int nb = 0;
        for (int i0 = 0; i0 < N; i0 += c.b) {
            int b = std::min(c.b, N - i0);
            memcpy(hf, &frames[FB * i0], FB * b);               // staging copy, not timed
            tm.start(); CK(cudaMemcpy(d_frames, hf, FB * b, cudaMemcpyHostToDevice)); th += tm.stop();
            tm.start();
            letterbox_kernel<<<dim3((S + 15) / 16, (S + 15) / 16, b), blk>>>(d_frames, d_blobs);
            CK(cudaGetLastError());
            tk += tm.stop();
            tm.start(); CK(cudaMemcpy(hb, d_blobs, BB * 4 * b, cudaMemcpyDeviceToHost)); td += tm.stop();
            nb++;
            for (size_t k = 0; k < BB * b; k++) {
                float d = fabsf(hb[k] - ref_blob[BB * i0 + k]);
                if (d != 0) { bad++; maxdiff = std::max(maxdiff, d); }
            }
        }
        double tot = th + tk + td;
        char check[64];
        if (bad == 0) snprintf(check, sizeof check, "bit-identical");
        else snprintf(check, sizeof check, "%ld values differ (max %.2g)", bad, maxdiff);
        printf("| | %d | %s | %.4f | %.4f | %.4f | %.4f | %.3f | %s |\n", c.b, c.pin ? "yes" : "no",
               th / N, tk / N, td / N, tot / N, tot / nb, check);
        fprintf(csv, "pre,gpu,%d,%d,0,%.5f,%.5f,%.5f,0,%.5f,%.5f,%s,%s\n", c.b, c.pin ? 1 : 0,
                th / N, tk / N, td / N, tot / N, tot / nb, check, HW);
    }

    // ================= GPU postprocess: decode + sort + NMS =================
    float *d_out; int *d_best, *d_n, *d_cls; uint64_t *d_keys, *d_keys2; float4 *d_boxes;
    unsigned long long *d_mask;
    const int MAXC = COLS;                                   // every anchor could be a candidate
    const int MAXCB = (MAXC + TILE - 1) / TILE;
    CK(cudaMalloc(&d_out, OB * 4)); CK(cudaMalloc(&d_best, COLS * 4)); CK(cudaMalloc(&d_n, 4));
    CK(cudaMalloc(&d_keys, MAXC * 8)); CK(cudaMalloc(&d_keys2, MAXC * 8));
    CK(cudaMalloc(&d_boxes, MAXC * sizeof(float4))); CK(cudaMalloc(&d_cls, MAXC * 4));
    CK(cudaMalloc(&d_mask, (size_t)MAXC * MAXCB * 8));
    size_t tmp_bytes = 0;
    cub::DeviceRadixSort::SortKeys(nullptr, tmp_bytes, d_keys, d_keys2, MAXC);   // size query
    void *d_tmp; CK(cudaMalloc(&d_tmp, tmp_bytes));          // allocated once, reused every frame
    float *h_out; CK(cudaMallocHost(&h_out, OB * 4));
    std::vector<uint64_t> h_keys(MAXC);
    std::vector<float4> h_boxes(MAXC);
    std::vector<int> h_cls(MAXC);
    std::vector<unsigned long long> h_mask((size_t)MAXC * MAXCB), remv(MAXCB);

    double th = 0, tk = 0, td = 0, thost = 0;
    int same = 0, maxcand = 0;
    for (int it = -1; it < N; it++) {                        // it = -1: untimed warm-up
        int i = it < 0 ? 0 : it;
        memcpy(h_out, &outs[OB * i], OB * 4);
        tm.start(); CK(cudaMemcpy(d_out, h_out, OB * 4, cudaMemcpyHostToDevice)); float a = tm.stop();

        tm.start();
        CK(cudaMemsetAsync(d_n, 0, 4));
        decode_kernel<<<(COLS + 255) / 256, 256>>>(d_out, d_best, d_keys, d_n);
        int n;
        CK(cudaMemcpy(&n, d_n, 4, cudaMemcpyDeviceToHost));   // grid sizes below depend on n
        if (n > 1024) {
            // real.c keeps the first 1024 candidates in anchor order: rare, so do it on the host
            CK(cudaMemcpy(h_keys.data(), d_keys, (size_t)n * 8, cudaMemcpyDeviceToHost));
            std::sort(h_keys.begin(), h_keys.begin() + n,
                      [](uint64_t x, uint64_t y) { return key_idx(x) < key_idx(y); });
            n = 1024;
            CK(cudaMemcpy(d_keys, h_keys.data(), (size_t)n * 8, cudaMemcpyHostToDevice));
        }
        int cb = (n + TILE - 1) / TILE;
        if (n > 0) {
            cub::DeviceRadixSort::SortKeys(d_tmp, tmp_bytes, d_keys, d_keys2, n);
            boxes_kernel<<<(n + 127) / 128, 128>>>(d_out, d_keys2, d_best, n, d_boxes, d_cls);
            nms_mask_kernel<<<dim3(cb, cb), TILE>>>(n, d_boxes, d_cls, d_mask, cb);
            CK(cudaGetLastError());
        }
        float b = tm.stop();

        tm.start();
        if (n > 0) {
            CK(cudaMemcpy(h_keys.data(), d_keys2, (size_t)n * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_boxes.data(), d_boxes, (size_t)n * sizeof(float4), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_cls.data(), d_cls, (size_t)n * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_mask.data(), d_mask, (size_t)n * cb * 8, cudaMemcpyDeviceToHost));
        }
        float c = tm.stop();

        // final greedy pass over the bitmask: sequential by nature, tiny -> host
        double t0 = now_ms();
        std::fill(remv.begin(), remv.begin() + cb, 0ULL);
        int kept = 0;
        for (int k = 0; k < n && kept < MAX_DET; k++) {
            if (remv[k / TILE] >> (k % TILE) & 1ULL) continue;
            Det &d = f->det[kept++];
            d.x1 = h_boxes[k].x; d.y1 = h_boxes[k].y; d.x2 = h_boxes[k].z; d.y2 = h_boxes[k].w;
            d.score = key_score(h_keys[k]); d.cls = h_cls[k];
            for (int j = k / TILE; j < cb; j++) remv[j] |= h_mask[(size_t)k * cb + j];
        }
        f->ndet = kept;
        double t1 = now_ms();
        if (it < 0) continue;
        th += a; tk += b; td += c; thost += t1 - t0;
        maxcand = std::max(maxcand, n);
        if (kept == ref_ndet[i] && real_checksum(f) == ref_sum[i]) same++;
        else if (same == it) {                               // first mismatch: show details
            Frame *r = real_frame_alloc();
            memcpy(r->out, &outs[OB * i], OB * 4); real_postprocess(r, 1);
            printf("MISMATCH frame %d: CPU %d detections, GPU %d (candidates %d)\n", i, r->ndet, kept, n);
            for (int k = 0; k < std::max(r->ndet, kept) && k < 5; k++)
                printf("  #%d CPU cls %d [%.2f %.2f %.2f %.2f] %.4f | GPU cls %d [%.2f %.2f %.2f %.2f] %.4f\n", k,
                       r->det[k].cls, r->det[k].x1, r->det[k].y1, r->det[k].x2, r->det[k].y2, r->det[k].score,
                       f->det[k].cls, f->det[k].x1, f->det[k].y1, f->det[k].x2, f->det[k].y2, f->det[k].score);
            frame_free(r);
        }
    }
    double tot = th + tk + td + thost;
    printf("\n| GPU postprocess | H2D ms/frame | kernels ms/frame | D2H ms/frame | host greedy ms/frame | total ms/frame | detections vs CPU |\n");
    printf("|---|---:|---:|---:|---:|---:|---|\n");
    printf("| decode+sort+NMS | %.4f | %.4f | %.4f | %.4f | %.4f | %d/%d frames identical |\n",
           th / N, tk / N, td / N, thost / N, tot / N, same, N);
    printf("(max candidates in a frame: %d)\n", maxcand);
    fprintf(csv, "post,gpu,1,1,0,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%d/%d identical,%s\n",
            th / N, tk / N, td / N, thost / N, tot / N, tot / N, same, N, HW);
    fclose(csv);
    printf("\nwrote results_cuda.csv\n");
    return 0;
}
