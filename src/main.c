/* Real-time object detection pipeline.
 *   V0 serial    : one thread does every stage of every frame
 *   V1 pthreads  : capture -> preprocess -> inference(+postprocess) x N -> ordered sink
 *   V2 openmp    : serial frame loop, OpenMP threads *inside* each stage (data parallel)
 *      hybrid    : pthreads pipeline + OpenMP team inside each inference worker
 * Input: synthetic frames (default), or a real video + YOLOv8 ONNX model (USE_OPENCV build).
 *
 *   ./pdc --mode serial   --frames 1000 --work 20
 *   ./pdc --mode pthreads --frames 1000 --work 20 --workers 4 --qcap 8
 *   ./pdc --mode openmp   --frames 1000 --work 20 --omp 4
 *   ./pdc --mode pthreads --frames 1000 --work 20 --workers 2 --omp 4   (hybrid)
 *   ./pdc --mode pthreads --input vtest.avi --model yolov8n.onnx --frames 300 --workers 4
 *   ./pdc --mode serial   --input vtest.avi --model yolov8n.onnx --frames 795 --out annotated.avi
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "queue.h"
#include "stages.h"
#include "timing.h"
#include "real.h"
#ifdef USE_OPENCV
#include "video.h"
#endif

enum { ST_CAP, ST_PRE, ST_INF, ST_POST, ST_SINK, ST_N };
static const char *ST_NAME[ST_N] = { "capture", "preprocess", "inference", "postprocess", "sink" };

typedef struct { double busy[ST_N]; } Stats;   /* compute time only, not queue waits */

static long frames = 200;
static int  work = 20;
static int  omp_threads = 1;      /* OpenMP threads inside a stage (1 = none) */

/* real-video mode */
static int         g_video = 0;
static const char *g_input = "synthetic";
#ifdef USE_OPENCV
static VideoSrc   *g_src = NULL;
static VideoOut   *g_out = NULL;
static int         g_vw, g_vh;
#endif

/* ---- stage dispatch: synthetic or real video ---- */
static Frame *new_frame(void) { return g_video ? real_frame_alloc() : frame_alloc(); }

static void do_capture(Frame *f, long id, int nt) {
#ifdef USE_OPENCV
    if (g_video) {
        f->id = id;
        if (video_read(g_src, f->pix) != 0) { fprintf(stderr, "video read failed\n"); exit(1); }
        return;
    }
#endif
    stage_capture(f, id, nt);
}

static void do_preprocess(Frame *f, int nt) {
    if (g_video) real_preprocess(f, nt); else stage_preprocess(f, nt);
}

static void do_inference(Frame *f, void *det, int nt) {
#ifdef USE_OPENCV
    if (g_video) { (void)nt; det_forward((Detector *)det, f->blob, f->out); return; }
#endif
    (void)det;
    stage_inference(f, work, nt);
}

static void do_postprocess(Frame *f, int nt) {
    if (g_video) real_postprocess(f, nt);          /* synthetic: nothing to do */
}

/* ---- sink: ordered consumer (draw, checksum, latency, write) ---- */
static uint64_t g_hash = 1469598103934665603ULL;
static double   g_lat_sum = 0.0;
static long     g_done = 0, g_dets = 0;

static void sink_consume(Frame *f) {
    uint64_t h;
#ifdef USE_OPENCV
    if (g_video) {
        draw_dets(f->pix, g_vw, g_vh, f->det, f->ndet);
        if (g_out) vout_write(g_out, f->pix, g_vw, g_vh);
        h = real_checksum(f);
        g_dets += f->ndet;
    } else
#endif
    {
        stage_draw(f);
        h = frame_checksum(f);
    }
    g_hash = (g_hash ^ h) * 1099511628211ULL;      /* order-sensitive */
    g_lat_sum += now_sec() - f->t_start;
    g_done++;
    frame_free(f);
}

/* ---- V0: serial baseline, and V2 when omp_threads > 1 ---- */
static void run_serial(Stats *st, void *det) {
    for (long id = 0; id < frames; id++) {
        double t0 = now_sec();
        Frame *f = new_frame();
        f->t_start = t0;
        do_capture(f, id, omp_threads);             double t1 = now_sec();
        do_preprocess(f, omp_threads);              double t2 = now_sec();
        do_inference(f, det, omp_threads);          double t3 = now_sec();
        do_postprocess(f, omp_threads);             double t4 = now_sec();
        sink_consume(f);                            double t5 = now_sec();
        st->busy[ST_CAP]  += t1 - t0;
        st->busy[ST_PRE]  += t2 - t1;
        st->busy[ST_INF]  += t3 - t2;
        st->busy[ST_POST] += t4 - t3;
        st->busy[ST_SINK] += t5 - t4;
    }
}

/* ---- V1: Pthreads pipeline ---- */
typedef struct { Queue *in, *out; Stats st; void *det; } Worker;

static void *capture_thread(void *arg) {
    Worker *w = arg;
    for (long id = 0; id < frames; id++) {
        double t0 = now_sec();
        Frame *f = new_frame();
        f->t_start = t0;
        do_capture(f, id, 1);           /* cheap stage: keep it single-threaded */
        w->st.busy[ST_CAP] += now_sec() - t0;
        queue_push(w->out, f);
    }
    queue_close(w->out);
    return NULL;
}

static void *preprocess_thread(void *arg) {
    Worker *w = arg;
    Frame *f;
    while ((f = queue_pop(w->in)) != NULL) {
        double t0 = now_sec();
        do_preprocess(f, 1);
        w->st.busy[ST_PRE] += now_sec() - t0;
        queue_push(w->out, f);
    }
    queue_close(w->out);
    return NULL;
}

/* N copies of this run in parallel; each owns its own detector (a cv::dnn::Net
 * must not be shared between threads). Postprocess (decode + NMS) also runs here,
 * because it is independent per frame.
 * With --omp T each worker opens its own OpenMP team of T threads (hybrid). The
 * thread count is passed explicitly with the num_threads clause, because
 * omp_set_num_threads() in main() would only affect the main thread. */
static void *inference_thread(void *arg) {
    Worker *w = arg;
    Frame *f;
    while ((f = queue_pop(w->in)) != NULL) {
        double t0 = now_sec();
        do_inference(f, w->det, omp_threads);
        double t1 = now_sec();
        do_postprocess(f, omp_threads);
        w->st.busy[ST_INF]  += t1 - t0;
        w->st.busy[ST_POST] += now_sec() - t1;
        queue_push(w->out, f);
    }
    return NULL;
}

#define REORDER 1024   /* must exceed the max number of frames in flight */

static void *sink_thread(void *arg) {
    Worker *w = arg;
    Frame **slot = calloc(REORDER, sizeof(Frame *));
    long next = 0;
    Frame *f;
    while ((f = queue_pop(w->in)) != NULL) {
        int s = (int)(f->id % REORDER);
        if (slot[s]) { fprintf(stderr, "reorder window overflow\n"); exit(1); }
        slot[s] = f;                                    /* park out-of-order frames */
        while (slot[next % REORDER] && slot[next % REORDER]->id == next) {
            Frame *g = slot[next % REORDER];
            slot[next % REORDER] = NULL;
            double t0 = now_sec();
            sink_consume(g);                            /* strictly in frame order */
            w->st.busy[ST_SINK] += now_sec() - t0;
            next++;
        }
    }
    free(slot);
    return NULL;
}

static void run_pthreads(Stats *total, int workers, int qcap, void **dets) {
    Queue q1, q2, q3;
    queue_init(&q1, qcap); queue_init(&q2, qcap); queue_init(&q3, qcap);

    Worker cap = { .out = &q1 }, pre = { .in = &q1, .out = &q2 }, sink = { .in = &q3 };
    Worker *inf = calloc((size_t)workers, sizeof(Worker));
    pthread_t t_cap, t_pre, t_sink, *t_inf = malloc(sizeof(pthread_t) * (size_t)workers);

    pthread_create(&t_sink, NULL, sink_thread, &sink);
    for (int i = 0; i < workers; i++) {
        inf[i].in = &q2; inf[i].out = &q3; inf[i].det = dets ? dets[i] : NULL;
        pthread_create(&t_inf[i], NULL, inference_thread, &inf[i]);
    }
    pthread_create(&t_pre, NULL, preprocess_thread, &pre);
    pthread_create(&t_cap, NULL, capture_thread, &cap);

    pthread_join(t_cap, NULL);
    pthread_join(t_pre, NULL);                       /* closes q2 */
    for (int i = 0; i < workers; i++) pthread_join(t_inf[i], NULL);
    queue_close(&q3);                                /* all producers of q3 are done */
    pthread_join(t_sink, NULL);

    total->busy[ST_CAP]  = cap.st.busy[ST_CAP];
    total->busy[ST_PRE]  = pre.st.busy[ST_PRE];
    total->busy[ST_SINK] = sink.st.busy[ST_SINK];
    for (int i = 0; i < workers; i++) {
        total->busy[ST_INF]  += inf[i].st.busy[ST_INF];
        total->busy[ST_POST] += inf[i].st.busy[ST_POST];
    }

    queue_destroy(&q1); queue_destroy(&q2); queue_destroy(&q3);
    free(inf); free(t_inf);
}

static const char *base_name(const char *p) {
    const char *b = p;
    for (const char *c = p; *c; c++) if (*c == '/' || *c == '\\') b = c + 1;
    return b;
}

int main(int argc, char **argv) {
    const char *mode = "serial", *model = "yolov8n.onnx", *outpath = NULL;
    int workers = 2, qcap = 8, insize = 320;
    float conf = 0.25f, iou = 0.45f;
    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--mode")    && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--frames")  && i + 1 < argc) frames = atol(argv[++i]);
        else if (!strcmp(argv[i], "--work")    && i + 1 < argc) work = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--workers") && i + 1 < argc) workers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--qcap")    && i + 1 < argc) qcap = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--omp")     && i + 1 < argc) omp_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--input")   && i + 1 < argc) g_input = argv[++i];
        else if (!strcmp(argv[i], "--model")   && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--size")    && i + 1 < argc) insize = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--conf")    && i + 1 < argc) conf = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--iou")     && i + 1 < argc) iou = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--out")     && i + 1 < argc) outpath = argv[++i];
        else {
            fprintf(stderr,
                "usage: %s --mode serial|openmp|pthreads [--frames N] [--workers N] [--qcap N] [--omp T]\n"
                "          synthetic input: [--work K]\n"
                "          video input    : --input FILE [--model yolov8n.onnx] [--size 320]\n"
                "                           [--conf 0.25] [--iou 0.45] [--out annotated.avi]\n", argv[0]);
            return 1;
        }
    }
    int is_serial = !strcmp(mode, "serial"), is_omp = !strcmp(mode, "openmp");
    if (!is_serial && !is_omp && strcmp(mode, "pthreads")) {
        fprintf(stderr, "unknown --mode %s\n", mode); return 1;
    }
    if (workers < 1 || qcap < 1 || frames < 1 || omp_threads < 1) {
        fprintf(stderr, "bad arguments\n"); return 1;
    }
#ifndef _OPENMP
    if (omp_threads > 1)
        fprintf(stderr, "warning: built without -fopenmp, --omp %d runs serially\n", omp_threads);
#endif
    if (is_serial) omp_threads = 1;                 /* V0 is always one thread */
    if (is_serial || is_omp) { workers = 1; qcap = 0; }

    /* ---- setup (not timed): open video, load one detector per inference thread ---- */
    void **dets = NULL;
    g_video = strcmp(g_input, "synthetic") != 0;
    if (g_video) {
#ifdef USE_OPENCV
        double vfps;
        g_src = video_open(g_input, &g_vw, &g_vh, &vfps);
        if (!g_src) { fprintf(stderr, "cannot open video %s\n", g_input); return 1; }
        cv_set_threads(omp_threads);  /* threads OpenCV may use inside one forward pass */
        dets = calloc((size_t)workers, sizeof(void *));
        int rows = 0, cols = 0;
        for (int i = 0; i < workers; i++) {
            dets[i] = det_load(model, insize);
            if (!dets[i]) return 1;
            det_shape((Detector *)dets[i], &rows, &cols);
        }
        real_config(g_vw, g_vh, insize, rows, cols, conf, iou);
        if (outpath && !(g_out = vout_open(outpath, g_vw, g_vh, vfps))) {
            fprintf(stderr, "cannot write %s\n", outpath); return 1;
        }
        printf("video %s %dx%d @ %.1f fps | model %s %dx%d -> %dx%d | OpenCV %s\n",
               g_input, g_vw, g_vh, vfps, model, insize, insize, rows, cols, cv_version());
        work = 0;
#else
        (void)model; (void)insize; (void)conf; (void)iou; (void)outpath;
        fprintf(stderr, "video input needs an OpenCV build: make USE_OPENCV=1\n");
        return 1;
#endif
    }

    Stats st = {{0}};
    double t0 = now_sec();
    if (is_serial || is_omp) run_serial(&st, dets ? dets[0] : NULL);
    else                     run_pthreads(&st, workers, qcap, dets);
    double total = now_sec() - t0;

#ifdef USE_OPENCV
    if (g_out) vout_close(g_out);
    if (g_src) video_close(g_src);
    for (int i = 0; dets && i < workers; i++) det_free((Detector *)dets[i]);
#endif
    free(dets);

    double fps = (double)frames / total;
    double lat_ms = g_lat_sum / (double)g_done * 1e3;
    printf("mode=%s frames=%ld workers=%d qcap=%d omp=%d work=%d input=%s\n",
           mode, frames, workers, qcap, omp_threads, work, base_name(g_input));
    printf("total %.3f s | %.1f FPS | avg latency %.2f ms", total, fps, lat_ms);
    if (g_video) printf(" | %.2f detections/frame", (double)g_dets / (double)frames);
    printf("\navg compute ms/frame:");
    for (int s = 0; s < ST_N; s++) printf(" %s %.3f |", ST_NAME[s], st.busy[s] / (double)frames * 1e3);
    printf("\nchecksum %016llx\n", (unsigned long long)g_hash);
    printf("RESULT,%s,%d,%d,%d,%ld,%d,%.4f,%.2f,%.2f,%.3f,%.3f,%.3f,%.3f,%.3f,%016llx,%s\n",
           mode, workers, qcap, omp_threads, frames, work, total, fps, lat_ms,
           st.busy[ST_CAP] / frames * 1e3, st.busy[ST_PRE] / frames * 1e3,
           st.busy[ST_INF] / frames * 1e3, st.busy[ST_POST] / frames * 1e3,
           st.busy[ST_SINK] / frames * 1e3, (unsigned long long)g_hash, base_name(g_input));
    return 0;
}
