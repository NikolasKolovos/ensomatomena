/*
 * Producer/consumer work queue using pthreads.
 *
 * The FIFO stores struct workFunction elements, as requested by the
 * assignment.  Each item contains a function pointer and an argument pointer.
 * Producers prepare the argument, enqueue the work item, and consumers dequeue
 * the item, measure its waiting time, then execute the function.
 */

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#define QUEUESIZE 10
#define DEFAULT_PRODUCERS 2
#define DEFAULT_CONSUMERS 2
#define DEFAULT_ITERATIONS 100000
#define ANGLES_PER_JOB 10
#define PI 3.14159265358979323846

struct workFunction {
  void *(*work)(void *);
  void *arg;
};

typedef struct workFunction workFunction;

typedef struct {
  int producer_id;
  long long sequence;
  double angles[ANGLES_PER_JOB];
  double results[ANGLES_PER_JOB];
  struct timeval queued_at;
} sineTask;

typedef struct {
  workFunction buf[QUEUESIZE];
  long head;
  long tail;
  long count;
  pthread_mutex_t mut;
  pthread_cond_t notFull;
  pthread_cond_t notEmpty;
} queue;

typedef struct {
  long long completed;
  long long min_wait_us;
  long long max_wait_us;
  long double total_wait_us;
  long double checksum;
  pthread_mutex_t mut;
} statistics;

typedef struct {
  queue *fifo;
  int producer_id;
  long long iterations;
} producerArgs;

typedef struct {
  queue *fifo;
  statistics *stats;
  int consumer_id;
} consumerArgs;

static queue *queueInit(void);
static void queueDelete(queue *q);
static void queuePush(queue *q, workFunction in, int stamp_time);
static workFunction queuePop(queue *q, struct timeval *received_at);

static void *producer(void *args);
static void *consumer(void *args);
static void *calculateSines(void *arg);

static void die(const char *message);
static void checkPthread(int error, const char *message);
static long long parsePositiveLongLong(const char *text, const char *name);
static long long timevalDiffUs(const struct timeval *end,
                               const struct timeval *start);
static void statsInit(statistics *stats);
static void statsDestroy(statistics *stats);
static void statsRecord(statistics *stats, long long wait_us,
                        const sineTask *task);
static void usage(const char *program);

int main(int argc, char **argv)
{
  int producers = DEFAULT_PRODUCERS;
  int consumers = DEFAULT_CONSUMERS;
  long long iterations = DEFAULT_ITERATIONS;
  long long requested;
  long long expected_jobs;
  queue *fifo;
  statistics stats;
  pthread_t *producer_threads;
  pthread_t *consumer_threads;
  producerArgs *producer_args;
  consumerArgs *consumer_args;
  int i;

  if (argc > 4) {
    usage(argv[0]);
    return EXIT_FAILURE;
  }

  if (argc >= 2) {
    requested = parsePositiveLongLong(argv[1], "producers");
    if (requested > INT_MAX) {
      fprintf(stderr, "producers is too large\n");
      return EXIT_FAILURE;
    }
    producers = (int)requested;
  }

  if (argc >= 3) {
    requested = parsePositiveLongLong(argv[2], "consumers");
    if (requested > INT_MAX) {
      fprintf(stderr, "consumers is too large\n");
      return EXIT_FAILURE;
    }
    consumers = (int)requested;
  }

  if (argc >= 4) {
    iterations = parsePositiveLongLong(argv[3], "iterations");
  }

  if (iterations > LLONG_MAX / producers) {
    fprintf(stderr, "total number of jobs is too large\n");
    return EXIT_FAILURE;
  }
  expected_jobs = iterations * producers;

  fifo = queueInit();
  if (fifo == NULL) {
    die("queueInit");
  }

  statsInit(&stats);

  producer_threads = calloc((size_t)producers, sizeof(*producer_threads));
  consumer_threads = calloc((size_t)consumers, sizeof(*consumer_threads));
  producer_args = calloc((size_t)producers, sizeof(*producer_args));
  consumer_args = calloc((size_t)consumers, sizeof(*consumer_args));
  if (producer_threads == NULL || consumer_threads == NULL ||
      producer_args == NULL || consumer_args == NULL) {
    die("calloc");
  }

  for (i = 0; i < consumers; i++) {
    consumer_args[i].fifo = fifo;
    consumer_args[i].stats = &stats;
    consumer_args[i].consumer_id = i;
    checkPthread(pthread_create(&consumer_threads[i], NULL, consumer,
                                &consumer_args[i]),
                 "pthread_create consumer");
  }

  for (i = 0; i < producers; i++) {
    producer_args[i].fifo = fifo;
    producer_args[i].producer_id = i;
    producer_args[i].iterations = iterations;
    checkPthread(pthread_create(&producer_threads[i], NULL, producer,
                                &producer_args[i]),
                 "pthread_create producer");
  }

  for (i = 0; i < producers; i++) {
    checkPthread(pthread_join(producer_threads[i], NULL),
                 "pthread_join producer");
  }

  for (i = 0; i < consumers; i++) {
    workFunction stop;

    stop.work = NULL;
    stop.arg = NULL;
    queuePush(fifo, stop, 0);
  }

  for (i = 0; i < consumers; i++) {
    checkPthread(pthread_join(consumer_threads[i], NULL),
                 "pthread_join consumer");
  }

  printf("producers=%d\n", producers);
  printf("consumers=%d\n", consumers);
  printf("items_per_producer=%lld\n", iterations);
  printf("queue_size=%d\n", QUEUESIZE);
  printf("expected_jobs=%lld\n", expected_jobs);
  printf("completed_jobs=%lld\n", stats.completed);
  printf("wait_us_avg=%.3Lf\n", stats.total_wait_us / stats.completed);
  printf("wait_us_min=%lld\n", stats.min_wait_us);
  printf("wait_us_max=%lld\n", stats.max_wait_us);
  printf("checksum=%.6Lf\n", stats.checksum);

  free(producer_threads);
  free(consumer_threads);
  free(producer_args);
  free(consumer_args);
  statsDestroy(&stats);
  queueDelete(fifo);

  return stats.completed == expected_jobs ? EXIT_SUCCESS : EXIT_FAILURE;
}

static void *producer(void *args)
{
  producerArgs *producer_args = (producerArgs *)args;
  queue *fifo = producer_args->fifo;
  int producer_id = producer_args->producer_id;
  long long iterations = producer_args->iterations;
  long long i;

  for (i = 0; i < iterations; i++) {
    sineTask *task = malloc(sizeof(*task));
    workFunction item;
    double base;
    int j;

    if (task == NULL) {
      die("malloc sineTask");
    }

    task->producer_id = producer_id;
    task->sequence = i;
    base = ((double)producer_id * 1000000.0 + (double)i) * PI / 180.0;

    for (j = 0; j < ANGLES_PER_JOB; j++) {
      task->angles[j] = base + (double)j * PI / 18.0;
      task->results[j] = 0.0;
    }

    item.work = calculateSines;
    item.arg = task;
    queuePush(fifo, item, 1);
  }

  return NULL;
}

static void *consumer(void *args)
{
  consumerArgs *consumer_args = (consumerArgs *)args;
  queue *fifo = consumer_args->fifo;
  statistics *stats = consumer_args->stats;

  (void)consumer_args->consumer_id;

  while (1) {
    struct timeval received_at;
    workFunction item = queuePop(fifo, &received_at);
    sineTask *task;
    long long wait_us;

    if (item.work == NULL) {
      break;
    }

    task = (sineTask *)item.arg;
    wait_us = timevalDiffUs(&received_at, &task->queued_at);
    if (wait_us < 0) {
      wait_us = 0;
    }

    item.work(item.arg);
    statsRecord(stats, wait_us, task);
    free(task);
  }

  return NULL;
}

static void *calculateSines(void *arg)
{
  sineTask *task = (sineTask *)arg;
  int i;

  for (i = 0; i < ANGLES_PER_JOB; i++) {
    task->results[i] = sin(task->angles[i]);
  }

  return NULL;
}

static queue *queueInit(void)
{
  queue *q = malloc(sizeof(*q));

  if (q == NULL) {
    return NULL;
  }

  q->head = 0;
  q->tail = 0;
  q->count = 0;
  checkPthread(pthread_mutex_init(&q->mut, NULL), "pthread_mutex_init");
  checkPthread(pthread_cond_init(&q->notFull, NULL), "pthread_cond_init");
  checkPthread(pthread_cond_init(&q->notEmpty, NULL), "pthread_cond_init");

  return q;
}

static void queueDelete(queue *q)
{
  checkPthread(pthread_mutex_destroy(&q->mut), "pthread_mutex_destroy");
  checkPthread(pthread_cond_destroy(&q->notFull), "pthread_cond_destroy");
  checkPthread(pthread_cond_destroy(&q->notEmpty), "pthread_cond_destroy");
  free(q);
}

static void queuePush(queue *q, workFunction in, int stamp_time)
{
  checkPthread(pthread_mutex_lock(&q->mut), "pthread_mutex_lock");

  while (q->count == QUEUESIZE) {
    checkPthread(pthread_cond_wait(&q->notFull, &q->mut),
                 "pthread_cond_wait notFull");
  }

  if (stamp_time && in.arg != NULL) {
    sineTask *task = (sineTask *)in.arg;
    if (gettimeofday(&task->queued_at, NULL) != 0) {
      die("gettimeofday queued_at");
    }
  }

  q->buf[q->tail] = in;
  q->tail = (q->tail + 1) % QUEUESIZE;
  q->count++;

  checkPthread(pthread_cond_signal(&q->notEmpty), "pthread_cond_signal");
  checkPthread(pthread_mutex_unlock(&q->mut), "pthread_mutex_unlock");
}

static workFunction queuePop(queue *q, struct timeval *received_at)
{
  workFunction out;

  checkPthread(pthread_mutex_lock(&q->mut), "pthread_mutex_lock");

  while (q->count == 0) {
    checkPthread(pthread_cond_wait(&q->notEmpty, &q->mut),
                 "pthread_cond_wait notEmpty");
  }

  out = q->buf[q->head];
  q->head = (q->head + 1) % QUEUESIZE;
  q->count--;

  if (received_at != NULL && gettimeofday(received_at, NULL) != 0) {
    die("gettimeofday received_at");
  }

  checkPthread(pthread_cond_signal(&q->notFull), "pthread_cond_signal");
  checkPthread(pthread_mutex_unlock(&q->mut), "pthread_mutex_unlock");

  return out;
}

static void statsInit(statistics *stats)
{
  stats->completed = 0;
  stats->min_wait_us = LLONG_MAX;
  stats->max_wait_us = 0;
  stats->total_wait_us = 0.0L;
  stats->checksum = 0.0L;
  checkPthread(pthread_mutex_init(&stats->mut, NULL), "pthread_mutex_init");
}

static void statsDestroy(statistics *stats)
{
  checkPthread(pthread_mutex_destroy(&stats->mut), "pthread_mutex_destroy");
}

static void statsRecord(statistics *stats, long long wait_us,
                        const sineTask *task)
{
  checkPthread(pthread_mutex_lock(&stats->mut), "pthread_mutex_lock");

  stats->completed++;
  stats->total_wait_us += (long double)wait_us;
  if (wait_us < stats->min_wait_us) {
    stats->min_wait_us = wait_us;
  }
  if (wait_us > stats->max_wait_us) {
    stats->max_wait_us = wait_us;
  }
  stats->checksum += (long double)task->results[0];

  checkPthread(pthread_mutex_unlock(&stats->mut), "pthread_mutex_unlock");
}

static long long timevalDiffUs(const struct timeval *end,
                               const struct timeval *start)
{
  long long seconds = (long long)end->tv_sec - (long long)start->tv_sec;
  long long useconds = (long long)end->tv_usec - (long long)start->tv_usec;

  return seconds * 1000000LL + useconds;
}

static long long parsePositiveLongLong(const char *text, const char *name)
{
  char *end = NULL;
  long long value;

  errno = 0;
  value = strtoll(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || value <= 0) {
    fprintf(stderr, "%s must be a positive integer: %s\n", name, text);
    exit(EXIT_FAILURE);
  }

  return value;
}

static void usage(const char *program)
{
  fprintf(stderr, "usage: %s [producers] [consumers] [iterations]\n", program);
}

static void checkPthread(int error, const char *message)
{
  if (error != 0) {
    errno = error;
    die(message);
  }
}

static void die(const char *message)
{
  perror(message);
  exit(EXIT_FAILURE);
}
