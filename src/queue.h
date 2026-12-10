#ifndef QUEUE_H
#define QUEUE_H
#include <pthread.h>

/* Bounded blocking queue: mutex + two condition variables.
 * push() blocks when full, pop() blocks when empty.
 * After queue_close(), pop() drains remaining items then returns NULL. */
typedef struct {
    void **items;
    int cap, head, tail, count, closed;
    pthread_mutex_t mu;
    pthread_cond_t not_full, not_empty;
} Queue;

int   queue_init(Queue *q, int cap);
void  queue_destroy(Queue *q);
void  queue_push(Queue *q, void *item);
void *queue_pop(Queue *q);
void  queue_close(Queue *q);
#endif
