#include <stdlib.h>
#include "queue.h"

int queue_init(Queue *q, int cap) {
    q->items = malloc(sizeof(void *) * (size_t)cap);
    if (!q->items) return -1;
    q->cap = cap; q->head = q->tail = q->count = q->closed = 0;
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->not_full, NULL);
    pthread_cond_init(&q->not_empty, NULL);
    return 0;
}

void queue_destroy(Queue *q) {
    pthread_mutex_destroy(&q->mu);
    pthread_cond_destroy(&q->not_full);
    pthread_cond_destroy(&q->not_empty);
    free(q->items);
}

void queue_push(Queue *q, void *item) {
    pthread_mutex_lock(&q->mu);
    while (q->count == q->cap)                  /* wait while full */
        pthread_cond_wait(&q->not_full, &q->mu);
    q->items[q->tail] = item;
    q->tail = (q->tail + 1) % q->cap;
    q->count++;
    pthread_cond_signal(&q->not_empty);
    pthread_mutex_unlock(&q->mu);
}

void *queue_pop(Queue *q) {
    pthread_mutex_lock(&q->mu);
    while (q->count == 0 && !q->closed)         /* wait while empty */
        pthread_cond_wait(&q->not_empty, &q->mu);
    if (q->count == 0) {                        /* closed and drained */
        pthread_mutex_unlock(&q->mu);
        return NULL;
    }
    void *item = q->items[q->head];
    q->head = (q->head + 1) % q->cap;
    q->count--;
    pthread_cond_signal(&q->not_full);
    pthread_mutex_unlock(&q->mu);
    return item;
}

void queue_close(Queue *q) {
    pthread_mutex_lock(&q->mu);
    q->closed = 1;
    pthread_cond_broadcast(&q->not_empty);      /* wake all waiting consumers */
    pthread_mutex_unlock(&q->mu);
}
