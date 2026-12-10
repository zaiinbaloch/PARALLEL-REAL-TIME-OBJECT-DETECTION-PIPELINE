#ifndef VIDEO_H
#define VIDEO_H
/* Thin C interface over OpenCV (implemented in video.cpp, C++).
 * Only built with USE_OPENCV=1. OpenCV does: video decode, the CNN forward pass,
 * drawing, and video writing. Preprocess and NMS are our own C code (real.c),
 * so that OpenMP (V2) and CUDA (V3) can parallelize them. */
#include "stages.h"      /* Det */
#ifdef __cplusplus
extern "C" {
#endif

typedef struct VideoSrc VideoSrc;
typedef struct VideoOut VideoOut;
typedef struct Detector Detector;

/* Open a video file. Reports its size and fps. NULL on failure. */
VideoSrc *video_open(const char *path, int *w, int *h, double *fps);
/* Decode the next frame into bgr (w*h*3 bytes). Rewinds at end of file,
 * so any --frames count works. Returns 0 on success. */
int       video_read(VideoSrc *v, unsigned char *bgr);
void      video_close(VideoSrc *v);

/* Load an ONNX detector (YOLOv8 layout: output 1 x (4+classes) x N).
 * One Detector per inference thread: a cv::dnn::Net must not be shared. */
Detector *det_load(const char *onnx_path, int in_size);
/* Output geometry: rows = 4 + number of classes, cols = number of anchors. */
void      det_shape(Detector *d, int *rows, int *cols);
/* Forward pass. in: 3 x S x S float (RGB, 0..1, CHW). out: rows*cols floats. */
void      det_forward(Detector *d, const float *in, float *out);
void      det_free(Detector *d);

/* Threads OpenCV may use inside one forward pass (1 = single-threaded). */
void      cv_set_threads(int n);
const char *cv_version(void);

/* Draw detections (boxes + "label score") onto a BGR image in place. */
void      draw_dets(unsigned char *bgr, int w, int h, const Det *d, int n);

/* Annotated output video (MJPG .avi). */
VideoOut *vout_open(const char *path, int w, int h, double fps);
void      vout_write(VideoOut *o, const unsigned char *bgr, int w, int h);
void      vout_close(VideoOut *o);

#ifdef __cplusplus
}
#endif
#endif
