/* V4: MPI distribution of the detection pipeline (synthetic frames, same work as V0-V2).
 *
 *   mpicc -O2 -std=gnu11 -fopenmp -o pdc_mpi src/mpi_main.c src/stages.c -lm
 *   mpirun -np 4 ./pdc_mpi --frames 1000 --work 20 --chunk 4 [--omp T] [--weights-mb 13]
 *
 * Rank 0 = master: parses the arguments, generates ("captures") frames and does the ordered
 * sink (checksum, latency). Every rank, rank 0 included, processes frames.
 *   MPI_Bcast    : configuration, then a "weights" buffer (default 13 MB = YOLOv8n's size),
 *                  as a real detector would ship its model to every node once.
 *   MPI_Scatterv : each round, rank 0 sends `chunk` consecutive frames to every rank.
 *   MPI_Gatherv  : annotated frames come back to rank 0 in frame order.
 *   MPI_Reduce   : per-rank compute and communication times -> sum and max at rank 0,
 *                  and a count of ranks whose weights checksum is wrong.
 * The output checksum must equal the serial version's for the same --frames/--work.
 * Collectives are blocking: while rank 0 captures and checksums, the other ranks wait
 * inside Scatterv/Gatherv (that waiting is reported as communication/wait time).
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "stages.h"

typedef struct { long frames; int work, chunk, omp, weights_mb; } Config;

static uint64_t fnv(const unsigned char *p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

int main(int argc, char **argv) {
    int provided, rank, P;
    /* FUNNELED: OpenMP threads exist, but only the main thread calls MPI */
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    Config cfg = { 200, 20, 4, 1, 13 };
    int bad_args = 0;
    if (rank == 0) {                                 /* only the master reads the arguments */
        for (int i = 1; i < argc; i++) {
            if      (!strcmp(argv[i], "--frames")     && i + 1 < argc) cfg.frames = atol(argv[++i]);
            else if (!strcmp(argv[i], "--work")       && i + 1 < argc) cfg.work = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--chunk")      && i + 1 < argc) cfg.chunk = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--omp")        && i + 1 < argc) cfg.omp = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--weights-mb") && i + 1 < argc) cfg.weights_mb = atoi(argv[++i]);
            else bad_args = 1;
        }
        if (cfg.frames < 1 || cfg.chunk < 1 || cfg.omp < 1 || cfg.weights_mb < 0) bad_args = 1;
        if (bad_args)
            fprintf(stderr, "usage: mpirun -np P %s [--frames N] [--work K] [--chunk C] [--omp T] "
                            "[--weights-mb M]\n", argv[0]);
    }
    MPI_Bcast(&bad_args, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (bad_args) { MPI_Finalize(); return 1; }
    MPI_Bcast(&cfg, (int)sizeof cfg, MPI_BYTE, 0, MPI_COMM_WORLD);      /* Bcast #1: config */

    /* ---- Bcast #2: model weights (timed, verified on every rank) ---- */
    size_t wbytes = (size_t)cfg.weights_mb * 1000000;
    unsigned char *weights = malloc(wbytes ? wbytes : 1);
    uint64_t wsum = 0;
    if (rank == 0) {
        for (size_t i = 0; i < wbytes; i++) weights[i] = (unsigned char)(i * 2654435761u >> 24);
        wsum = fnv(weights, wbytes);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double tb0 = MPI_Wtime();
    MPI_Bcast(weights, (int)wbytes, MPI_BYTE, 0, MPI_COMM_WORLD);
    double bcast_s = MPI_Wtime() - tb0, bcast_max;
    MPI_Bcast(&wsum, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    int wrong = fnv(weights, wbytes) != wsum, wrong_total;
    MPI_Reduce(&wrong, &wrong_total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&bcast_s, &bcast_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    free(weights);

    /* ---- buffers ---- */
    const int FB = FRAME_W * FRAME_H * 3;            /* bytes per RGB frame */
    const int C = cfg.chunk, ROUND = P * C;
    unsigned char *local = malloc((size_t)C * FB);
    unsigned char *sendbuf = NULL, *recvbuf = NULL;
    double *t_start = NULL;
    if (rank == 0) {
        sendbuf = malloc((size_t)ROUND * FB);
        recvbuf = malloc((size_t)ROUND * FB);
        t_start = malloc(sizeof(double) * ROUND);
    }
    int *counts = malloc(sizeof(int) * P), *displs = malloc(sizeof(int) * P);
    Frame *f = frame_alloc();                        /* scratch for preprocess/inference */
    unsigned char *own_pix = f->pix;

    uint64_t hash = 1469598103934665603ULL;
    double lat_sum = 0, cap_s = 0, sink_s = 0, comp_s = 0, comm_s = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (long base = 0; base < cfg.frames; base += ROUND) {
        int n = (int)(cfg.frames - base < ROUND ? cfg.frames - base : ROUND);
        for (int r = 0; r < P; r++) {                /* rank r gets frames [r*C, r*C+C) of the round */
            int k = n - r * C;
            k = k < 0 ? 0 : (k > C ? C : k);
            counts[r] = k * FB; displs[r] = r * C * FB;
        }
        if (rank == 0) {                             /* capture (serial part, on the master) */
            double tc = MPI_Wtime();
            for (int i = 0; i < n; i++) {
                t_start[i] = MPI_Wtime();
                f->pix = sendbuf + (size_t)i * FB;
                stage_capture(f, base + i, cfg.omp);
            }
            cap_s += MPI_Wtime() - tc;
        }
        double tm = MPI_Wtime();
        MPI_Scatterv(sendbuf, counts, displs, MPI_BYTE, local, counts[rank], MPI_BYTE, 0, MPI_COMM_WORLD);
        comm_s += MPI_Wtime() - tm;

        double tp = MPI_Wtime();
        for (int k = 0; k < counts[rank] / FB; k++) { /* compute on my frames */
            f->pix = local + (size_t)k * FB;
            f->id = base + rank * C + k;
            stage_preprocess(f, cfg.omp);
            stage_inference(f, cfg.work, cfg.omp);
            stage_draw(f);                           /* annotates the frame in place */
        }
        comp_s += MPI_Wtime() - tp;

        tm = MPI_Wtime();
        MPI_Gatherv(local, counts[rank], MPI_BYTE, recvbuf, counts, displs, MPI_BYTE, 0, MPI_COMM_WORLD);
        comm_s += MPI_Wtime() - tm;

        if (rank == 0) {                             /* ordered sink */
            double ts = MPI_Wtime();
            for (int i = 0; i < n; i++) {
                f->pix = recvbuf + (size_t)i * FB;
                hash = (hash ^ frame_checksum(f)) * 1099511628211ULL;
                lat_sum += MPI_Wtime() - t_start[i];
            }
            sink_s += MPI_Wtime() - ts;
        }
    }
    double total = MPI_Wtime() - t0;
    f->pix = own_pix;
    frame_free(f);

    double comp_sum, comp_max, comm_sum, comm_max;   /* MPI_Reduce: where did the time go? */
    MPI_Reduce(&comp_s, &comp_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comp_s, &comp_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_s, &comm_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_s, &comm_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        double fps = cfg.frames / total;
        printf("mpi procs=%d omp=%d chunk=%d frames=%ld work=%d | %ld CPUs on this machine\n",
               P, cfg.omp, C, cfg.frames, cfg.work, cpus);
        printf("total %.3f s | %.1f FPS | avg latency %.2f ms\n", total, fps, lat_sum / cfg.frames * 1e3);
        printf("per rank: compute avg %.3f s (max %.3f) | communication+wait avg %.3f s (max %.3f)\n",
               comp_sum / P, comp_max, comm_sum / P, comm_max);
        printf("master: capture %.3f s, sink %.3f s | Bcast %d MB: %.2f ms, weights %s on all ranks\n",
               cap_s, sink_s, cfg.weights_mb, bcast_max * 1e3, wrong_total ? "WRONG" : "OK");
        printf("checksum %016llx\n", (unsigned long long)hash);
        printf("RESULT_MPI,%d,%d,%d,%ld,%d,%.4f,%.2f,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%d,%016llx,%s,%ld\n",
               P, cfg.omp, C, cfg.frames, cfg.work, total, fps, lat_sum / cfg.frames * 1e3,
               cap_s, sink_s, comp_sum / P, comp_max, comm_sum / P, comm_max, bcast_max * 1e3,
               cfg.weights_mb, (unsigned long long)hash, wrong_total ? "WRONG" : "OK", cpus);
        free(sendbuf); free(recvbuf); free(t_start);
    }
    free(local); free(counts); free(displs);
    MPI_Finalize();
    return 0;
}
