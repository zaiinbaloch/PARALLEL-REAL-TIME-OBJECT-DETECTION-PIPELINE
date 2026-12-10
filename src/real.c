#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "real.h"

static int   VW, VH;            /* video frame size */
static int   S;                 /* network input size (square) */
static int   ROWS, COLS;        /* network output: ROWS = 4 + classes, COLS = anchors */
static float CONF, IOU;
static float SCALE;             /* letterbox scale (same for every frame) */
static int   NEW_W, NEW_H, PAD_X, PAD_Y;

void real_config(int w, int h, int s, int rows, int cols, float conf, float iou) {
    VW = w; VH = h; S = s; ROWS = rows; COLS = cols; CONF = conf; IOU = iou;
    /* same letterbox geometry as Ultralytics: keep aspect ratio, pad with gray 114 */
    float r = fminf((float)S / VW, (float)S / VH);
    SCALE = r;
    NEW_W = (int)lroundf(VW * r);
    NEW_H = (int)lroundf(VH * r);
    PAD_X = (int)lroundf((S - NEW_W) / 2.0f - 0.1f);
    PAD_Y = (int)lroundf((S - NEW_H) / 2.0f - 0.1f);
}

void real_geometry(int *new_w, int *new_h, int *pad_x, int *pad_y, float *scale) {
    *new_w = NEW_W; *new_h = NEW_H; *pad_x = PAD_X; *pad_y = PAD_Y; *scale = SCALE;
}

Frame *real_frame_alloc(void) {
    Frame *f = calloc(1, sizeof(Frame));
    f->pix      = malloc((size_t)VW * VH * 3);
    f->blob     = malloc(sizeof(float) * 3 * (size_t)S * S);
    f->out      = malloc(sizeof(float) * (size_t)ROWS * COLS);
    f->tmp      = malloc(sizeof(float) * (size_t)COLS);
    f->best_cls = malloc(sizeof(int) * (size_t)COLS);
    return f;
}

/* Letterbox with bilinear interpolation, written as plain loops so that every
 * output pixel is independent: rows go to OpenMP threads now, and in V3 every
 * pixel becomes one CUDA thread. */
void real_preprocess(Frame *f, int nthreads) {
    const unsigned char *src = f->pix;
    float *R = f->blob, *G = R + S * S, *B = G + S * S;
    const float pad = 114.0f / 255.0f;
    const float sx = (float)VW / NEW_W, sy = (float)VH / NEW_H;

    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1)
    for (int y = 0; y < S; y++) {
        int iy = y - PAD_Y;
        for (int x = 0; x < S; x++) {
            int ix = x - PAD_X, o = y * S + x;
            if (iy < 0 || iy >= NEW_H || ix < 0 || ix >= NEW_W) { R[o] = G[o] = B[o] = pad; continue; }
            /* source position of this pixel's centre */
            float fx = (ix + 0.5f) * sx - 0.5f, fy = (iy + 0.5f) * sy - 0.5f;
            if (fx < 0) fx = 0;
            if (fy < 0) fy = 0;
            int x0 = (int)fx, y0 = (int)fy;
            int x1 = x0 + 1 < VW ? x0 + 1 : VW - 1, y1 = y0 + 1 < VH ? y0 + 1 : VH - 1;
            float ax = fx - x0, ay = fy - y0;
            const unsigned char *p00 = src + 3 * (y0 * VW + x0), *p01 = src + 3 * (y0 * VW + x1);
            const unsigned char *p10 = src + 3 * (y1 * VW + x0), *p11 = src + 3 * (y1 * VW + x1);
            float v[3];
            for (int c = 0; c < 3; c++)
                v[c] = (1 - ay) * ((1 - ax) * p00[c] + ax * p01[c]) + ay * ((1 - ax) * p10[c] + ax * p11[c]);
            B[o] = v[0] / 255.0f; G[o] = v[1] / 255.0f; R[o] = v[2] / 255.0f;   /* BGR -> RGB */
        }
    }
}

typedef struct { float score; int idx; } Cand;

static int cand_cmp(const void *a, const void *b) {     /* score desc, then index asc */
    const Cand *x = a, *y = b;
    if (x->score > y->score) return -1;
    if (x->score < y->score) return 1;
    return x->idx - y->idx;                             /* deterministic tie-break */
}

static float iou(const Det *a, const Det *b) {
    float ix = fminf(a->x2, b->x2) - fmaxf(a->x1, b->x1);
    float iy = fminf(a->y2, b->y2) - fmaxf(a->y1, b->y1);
    if (ix <= 0 || iy <= 0) return 0.0f;
    float inter = ix * iy;
    float ua = (a->x2 - a->x1) * (a->y2 - a->y1) + (b->x2 - b->x1) * (b->y2 - b->y1) - inter;
    return inter / ua;
}

/* YOLOv8 output is (4 + classes) x anchors, stored row by row:
 * out[0..3][i] = box centre x, centre y, width, height (input pixels),
 * out[4+c][i]  = score of class c. */
void real_postprocess(Frame *f, int nthreads) {
    const float *out = f->out;
    float *best = f->tmp;
    int *bcls = f->best_cls;

    /* 1) best class per anchor: anchors are independent -> parallel */
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1)
    for (int i = 0; i < COLS; i++) {
        float bs = out[4 * COLS + i]; int bc = 0;
        for (int c = 1; c < ROWS - 4; c++) {
            float s = out[(4 + c) * COLS + i];
            if (s > bs) { bs = s; bc = c; }
        }
        best[i] = bs; bcls[i] = bc;
    }

    /* 2) keep candidates above the threshold, in anchor order (serial, cheap) */
    Cand cand[1024]; int nc = 0;
    for (int i = 0; i < COLS && nc < 1024; i++)
        if (best[i] > CONF) { cand[nc].score = best[i]; cand[nc].idx = i; nc++; }
    qsort(cand, (size_t)nc, sizeof(Cand), cand_cmp);

    /* 3) greedy NMS, per class (a box only suppresses boxes of the same class) */
    int n = 0;
    for (int k = 0; k < nc && n < MAX_DET; k++) {
        int i = cand[k].idx;
        float cx = out[i], cy = out[COLS + i], w = out[2 * COLS + i], h = out[3 * COLS + i];
        Det d;
        d.x1 = (cx - w / 2 - PAD_X) / SCALE; d.y1 = (cy - h / 2 - PAD_Y) / SCALE;
        d.x2 = (cx + w / 2 - PAD_X) / SCALE; d.y2 = (cy + h / 2 - PAD_Y) / SCALE;
        d.x1 = fminf(fmaxf(d.x1, 0), (float)VW); d.x2 = fminf(fmaxf(d.x2, 0), (float)VW);
        d.y1 = fminf(fmaxf(d.y1, 0), (float)VH); d.y2 = fminf(fmaxf(d.y2, 0), (float)VH);
        d.score = cand[k].score; d.cls = bcls[i];
        int keep = 1;
        for (int j = 0; j < n && keep; j++)
            if (f->det[j].cls == d.cls && iou(&f->det[j], &d) > IOU) keep = 0;
        if (keep) f->det[n++] = d;
    }
    f->ndet = n;
}

/* FNV-1a over (class, box rounded to whole pixels, score to 0.001). */
uint64_t real_checksum(const Frame *f) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < f->ndet; i++) {
        const Det *d = &f->det[i];
        int v[6] = { d->cls, (int)lroundf(d->x1), (int)lroundf(d->y1), (int)lroundf(d->x2),
                     (int)lroundf(d->y2), (int)lroundf(d->score * 1000.0f) };
        const unsigned char *b = (const unsigned char *)v;
        for (size_t k = 0; k < sizeof v; k++) { h ^= b[k]; h *= 1099511628211ULL; }
    }
    return h;
}
