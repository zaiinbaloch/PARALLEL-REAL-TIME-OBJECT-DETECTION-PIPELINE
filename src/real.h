#ifndef REAL_H
#define REAL_H
/* Real-video stages that are our own C code (no OpenCV), so they can be
 * parallelized with OpenMP now and ported to CUDA in V3:
 *   real_preprocess : letterbox resize + BGR->RGB + /255 + HWC->CHW
 *   real_postprocess: decode YOLOv8 output + confidence filter + per-class NMS */
#include <stdint.h>
#include "stages.h"
#ifdef __cplusplus
extern "C" {               /* so C++/CUDA code (V3) can link real.c as a reference */
#endif

/* Call once before any frame is allocated.
 * w,h = video size; S = network input size; rows x cols = network output shape. */
void     real_config(int w, int h, int S, int rows, int cols, float conf, float iou);
Frame   *real_frame_alloc(void);
void     real_preprocess(Frame *f, int nthreads);
void     real_postprocess(Frame *f, int nthreads);
uint64_t real_checksum(const Frame *f);   /* over the detections, not the pixels */
/* Letterbox geometry computed by real_config (V3 copies it to CUDA constant memory). */
void     real_geometry(int *new_w, int *new_h, int *pad_x, int *pad_y, float *scale);

#ifdef __cplusplus
}
#endif
#endif
