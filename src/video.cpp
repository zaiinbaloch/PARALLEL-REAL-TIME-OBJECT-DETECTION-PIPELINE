// OpenCV backend for the real-video mode. Exposes the plain C API in video.h.
#include "video.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/dnn.hpp>
#include <cstdio>
#include <cstring>

static const char *COCO[80] = {
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier",
    "toothbrush" };

struct VideoSrc { cv::VideoCapture cap; std::string path; int w, h; };
struct VideoOut { cv::VideoWriter wr; };
struct Detector { cv::dnn::Net net; int size, rows, cols; };

extern "C" {

VideoSrc *video_open(const char *path, int *w, int *h, double *fps) {
    VideoSrc *v = new VideoSrc;
    v->path = path;
    if (!v->cap.open(path)) { delete v; return nullptr; }
    v->w = (int)v->cap.get(cv::CAP_PROP_FRAME_WIDTH);
    v->h = (int)v->cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    *w = v->w; *h = v->h;
    *fps = v->cap.get(cv::CAP_PROP_FPS);
    if (*fps <= 0) *fps = 25.0;
    return v;
}

int video_read(VideoSrc *v, unsigned char *bgr) {
    cv::Mat m;
    if (!v->cap.read(m) || m.empty()) {          // end of file: start again
        v->cap.release();                        // reopen (seeking is unreliable for some codecs)
        if (!v->cap.open(v->path) || !v->cap.read(m) || m.empty()) return -1;
    }
    if (m.cols != v->w || m.rows != v->h || m.type() != CV_8UC3) return -1;
    if (m.isContinuous()) std::memcpy(bgr, m.data, (size_t)v->w * v->h * 3);
    else for (int y = 0; y < v->h; y++) std::memcpy(bgr + (size_t)y * v->w * 3, m.ptr(y), (size_t)v->w * 3);
    return 0;
}

void video_close(VideoSrc *v) { delete v; }

Detector *det_load(const char *onnx_path, int in_size) {
    Detector *d = new Detector;
    try {
        d->net = cv::dnn::readNetFromONNX(onnx_path);
    } catch (const cv::Exception &e) {
        std::fprintf(stderr, "cannot load model %s: %s\n", onnx_path, e.what());
        delete d; return nullptr;
    }
#if CV_VERSION_MAJOR < 5          // OpenCV 5's new graph engine is CPU-only and warns on this
    d->net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    d->net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
#endif
    d->size = in_size;
    // one dummy pass to learn the output shape (and to do lazy initialisation now,
    // not inside the timed run)
    cv::Mat blob(std::vector<int>{1, 3, in_size, in_size}, CV_32F, cv::Scalar(0.5));
    d->net.setInput(blob);
    cv::Mat out = d->net.forward();
    if (out.dims != 3) {
        std::fprintf(stderr, "unexpected model output (dims=%d); export YOLOv8 with format=onnx\n", out.dims);
        delete d; return nullptr;
    }
    d->rows = out.size[1];
    d->cols = out.size[2];
    return d;
}

void det_shape(Detector *d, int *rows, int *cols) { *rows = d->rows; *cols = d->cols; }

void det_forward(Detector *d, const float *in, float *out) {
    int sz[4] = {1, 3, d->size, d->size};
    cv::Mat blob(4, sz, CV_32F, const_cast<float *>(in));   // wraps our buffer, no copy
    d->net.setInput(blob);
    cv::Mat o = d->net.forward();
    std::memcpy(out, o.ptr<float>(), sizeof(float) * (size_t)d->rows * d->cols);
}

void det_free(Detector *d) { delete d; }

void cv_set_threads(int n) { cv::setNumThreads(n); }
const char *cv_version(void) { return CV_VERSION; }

void draw_dets(unsigned char *bgr, int w, int h, const Det *d, int n) {
    cv::Mat img(h, w, CV_8UC3, bgr);                         // wraps our buffer
    for (int i = 0; i < n; i++) {
        cv::Point p1((int)d[i].x1, (int)d[i].y1), p2((int)d[i].x2, (int)d[i].y2);
        cv::rectangle(img, p1, p2, cv::Scalar(0, 255, 0), 2);
        char label[64];
        std::snprintf(label, sizeof label, "%s %.2f",
                      (d[i].cls >= 0 && d[i].cls < 80) ? COCO[d[i].cls] : "?", d[i].score);
        int base = 0;
        cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, &base);
        int ty = p1.y - 4 < ts.height ? p1.y + ts.height + 4 : p1.y - 4;
        cv::rectangle(img, cv::Point(p1.x, ty - ts.height - 2), cv::Point(p1.x + ts.width, ty + 2),
                      cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(img, label, cv::Point(p1.x, ty), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                    cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
}

VideoOut *vout_open(const char *path, int w, int h, double fps) {
    VideoOut *o = new VideoOut;
    if (!o->wr.open(path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, cv::Size(w, h))) {
        delete o; return nullptr;
    }
    return o;
}

void vout_write(VideoOut *o, const unsigned char *bgr, int w, int h) {
    cv::Mat img(h, w, CV_8UC3, const_cast<unsigned char *>(bgr));
    o->wr.write(img);
}

void vout_close(VideoOut *o) { delete o; }

}  // extern "C"
