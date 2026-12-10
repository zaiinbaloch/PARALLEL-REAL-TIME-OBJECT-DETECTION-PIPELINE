#include <stdlib.h>
#include <string.h>
#include "stages.h"

Frame *frame_alloc(void) {
    Frame *f = calloc(1, sizeof(Frame));
    f->pix  = malloc((size_t)FRAME_W * FRAME_H * 3);
    f->gray = malloc(sizeof(float) * FRAME_W * FRAME_H);
    f->tmp  = malloc(sizeof(float) * FRAME_W * FRAME_H);
    return f;
}

void frame_free(Frame *f) {           /* also frees real-video buffers (free(NULL) is fine) */
    free(f->pix); free(f->gray); free(f->tmp);
    free(f->blob); free(f->out); free(f->best_cls);
    free(f);
}

/* Synthetic "video": a deterministic moving pattern. Rows are independent. */
void stage_capture(Frame *f, long id, int nthreads) {
    f->id = id;
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1)
    for (int y = 0; y < FRAME_H; y++)
        for (int x = 0; x < FRAME_W; x++) {
            unsigned char *p = f->pix + 3 * (y * FRAME_W + x);
            p[0] = (unsigned char)((x + id * 3) & 255);
            p[1] = (unsigned char)((y * 2 + id) & 255);
            p[2] = (unsigned char)(((x ^ y) + id) & 255);
        }
}

/* RGB -> normalized gray: every pixel is independent (embarrassingly parallel). */
void stage_preprocess(Frame *f, int nthreads) {
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1)
    for (int i = 0; i < FRAME_W * FRAME_H; i++) {
        const unsigned char *p = f->pix + 3 * i;
        f->gray[i] = (0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]) / 255.0f;
    }
}

/* Fake detector: `work` passes of a 3x3 box filter, then a score.
 * `work` controls how heavy inference is (so you can make it the bottleneck).
 *
 * OpenMP (V2):
 *  - ONE parallel region per frame, not one per pass: the thread team is created
 *    once and reused for all `work` passes (less fork/join overhead).
 *  - Each pass splits rows across threads (omp for). Its implicit barrier makes
 *    sure pass k is finished before anyone reads it in pass k+1 (stencil dependency).
 *  - Every thread keeps private a/b pointers and swaps them identically.
 *  - The score is NOT a reduction(+): float addition is not associative, so a
 *    reduction would give slightly different sums for different thread counts and
 *    break the checksum. Instead each row is summed in a fixed order and the row
 *    sums are added in row order -> bit-identical for any number of threads. */
void stage_inference(Frame *f, int work, int nthreads) {
    const int n = FRAME_W * FRAME_H;
    float rowsum[FRAME_H];
    memcpy(f->tmp, f->gray, sizeof(float) * n);   /* borders stay constant */
    float *a0 = f->gray, *b0 = f->tmp;

    #pragma omp parallel num_threads(nthreads) if(nthreads > 1)
    {
        float *a = a0, *b = b0;                    /* private to each thread */
        for (int k = 0; k < work; k++) {
            #pragma omp for schedule(static)
            for (int y = 1; y < FRAME_H - 1; y++)
                for (int x = 1; x < FRAME_W - 1; x++) {
                    float s = 0.0f;
                    for (int dy = -1; dy <= 1; dy++)
                        for (int dx = -1; dx <= 1; dx++)
                            s += a[(y + dy) * FRAME_W + (x + dx)];
                    b[y * FRAME_W + x] = s * (1.0f / 9.0f);
                }
            /* implicit barrier here */
            float *t = a; a = b; b = t;
        }
        #pragma omp for schedule(static)
        for (int y = 0; y < FRAME_H; y++) {
            float s = 0.0f;
            for (int x = 0; x < FRAME_W; x++) s += a[y * FRAME_W + x];
            rowsum[y] = s;
        }
    }
    float sum = 0.0f;                              /* serial, fixed order */
    for (int y = 0; y < FRAME_H; y++) sum += rowsum[y];
    f->score = sum;
}

/* Draw a box whose position depends on the score. */
void stage_draw(Frame *f) {
    const int bw = 80, bh = 60;
    int bx = ((int)f->score) % (FRAME_W - bw);
    int by = ((int)(f->score * 7.0f)) % (FRAME_H - bh);
    if (bx < 0) bx = -bx;
    if (by < 0) by = -by;
    for (int x = bx; x < bx + bw; x++)
        for (int t = 0; t < 2; t++) {
            unsigned char *p1 = f->pix + 3 * ((by + t) * FRAME_W + x);
            unsigned char *p2 = f->pix + 3 * ((by + bh - 1 - t) * FRAME_W + x);
            p1[0] = 0; p1[1] = 255; p1[2] = 0;
            p2[0] = 0; p2[1] = 255; p2[2] = 0;
        }
    for (int y = by; y < by + bh; y++)
        for (int t = 0; t < 2; t++) {
            unsigned char *p1 = f->pix + 3 * (y * FRAME_W + bx + t);
            unsigned char *p2 = f->pix + 3 * (y * FRAME_W + bx + bw - 1 - t);
            p1[0] = 0; p1[1] = 255; p1[2] = 0;
            p2[0] = 0; p2[1] = 255; p2[2] = 0;
        }
}

/* FNV-1a over the output pixels: used to prove serial == parallel output.
 * Each step depends on the previous one, so this is inherently serial. */
uint64_t frame_checksum(const Frame *f) {
    uint64_t h = 1469598103934665603ULL;
    const size_t n = (size_t)FRAME_W * FRAME_H * 3;
    for (size_t i = 0; i < n; i++) { h ^= f->pix[i]; h *= 1099511628211ULL; }
    return h;
}
