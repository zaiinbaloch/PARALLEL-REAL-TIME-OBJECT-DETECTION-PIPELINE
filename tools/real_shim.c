/* test-only: expose real.c to Python via ctypes */
#include <string.h>
#include "real.h"
static Frame *F; static int W, H, SS, R, C;
void t_config(int w, int h, int s, int rows, int cols, float conf, float iou) {
    W = w; H = h; SS = s; R = rows; C = cols;
    real_config(w, h, s, rows, cols, conf, iou); F = real_frame_alloc();
}
void t_pre(const unsigned char *bgr, float *blob, int nt) {
    memcpy(F->pix, bgr, (size_t)W * H * 3); real_preprocess(F, nt);
    memcpy(blob, F->blob, sizeof(float) * 3 * SS * SS);
}
int t_post(const float *out, float *d6, int nt) {
    memcpy(F->out, out, sizeof(float) * R * C); real_postprocess(F, nt);
    for (int i = 0; i < F->ndet; i++) {
        d6[6*i]=F->det[i].x1; d6[6*i+1]=F->det[i].y1; d6[6*i+2]=F->det[i].x2;
        d6[6*i+3]=F->det[i].y2; d6[6*i+4]=F->det[i].score; d6[6*i+5]=(float)F->det[i].cls;
    }
    return F->ndet;
}
unsigned long long t_checksum(void) { return real_checksum(F); }
