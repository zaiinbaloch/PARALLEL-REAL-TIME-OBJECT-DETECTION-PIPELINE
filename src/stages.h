#ifndef STAGES_H
#define STAGES_H
#include <stdint.h>

#define FRAME_W 320
#define FRAME_H 240

#define MAX_DET 100

/* One detection, in original-frame pixel coordinates. */
typedef struct { float x1, y1, x2, y2, score; int cls; } Det;

typedef struct {
    long id;
    double t_start;        /* when capture began (for latency) */
    unsigned char *pix;    /* synthetic: W*H*3 RGB | video: w*h*3 BGR */
    float *gray;           /* synthetic: W*H normalized grayscale */
    float *tmp;            /* synthetic: filter scratch | video: best score per anchor */
    float score;           /* synthetic "detection" result */
    /* real-video mode only (NULL / 0 in synthetic mode) */
    float *blob;           /* 3 x S x S network input (RGB, 0..1, CHW) */
    float *out;            /* network output, rows x cols */
    int   *best_cls;       /* best class per anchor */
    Det    det[MAX_DET];   /* detections after NMS */
    int    ndet;
} Frame;

#ifdef __cplusplus
extern "C" {
#endif
Frame   *frame_alloc(void);
void     frame_free(Frame *f);

/* The four pipeline stages. Swap these bodies for real video decode,
 * resize/normalize, GPU/CNN inference and box drawing later.
 * nthreads = OpenMP threads used *inside* the stage (V2); 1 = plain serial.
 * Without -fopenmp the pragmas are ignored and everything runs serially. */
void     stage_capture(Frame *f, long id, int nthreads);
void     stage_preprocess(Frame *f, int nthreads);
void     stage_inference(Frame *f, int work, int nthreads);
void     stage_draw(Frame *f);          /* ~200 pixel writes: not worth parallelizing */

uint64_t frame_checksum(const Frame *f);
#ifdef __cplusplus
}
#endif
#endif
