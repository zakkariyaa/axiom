/*
 * ax07_pool.h -- Low-latency persistent pthread worker pool for AX07.
 *
 * Eliminates OS pthread_create/pthread_join overhead (~100-300 us per call)
 * on small/medium (0.5-4 MB) arrays while keeping 100% deterministic task
 * partitioning and thread-safety across concurrent callers.
 */
#ifndef AX07_POOL_H
#define AX07_POOL_H

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

#define AX07_POOL_MAX_WORKERS 16

typedef void (*Ax07PoolFn)(void *ctx, uint32_t task_idx);

typedef struct {
    pthread_mutex_t call_mu;   /* serializes top-level parallel calls */
    pthread_mutex_t mu;
    pthread_cond_t  work_cv;
    pthread_cond_t  done_cv;
    pthread_t       tids[AX07_POOL_MAX_WORKERS];
    int             n_workers; /* number of background threads alive */
    int             shutdown;

    /* Active job state */
    uint64_t        job_gen;
    Ax07PoolFn      fn;
    void           *ctx;
    uint32_t        n_tasks;
    uint32_t        next_idx;
    uint32_t        active_limit;
    uint32_t        in_flight;
} Ax07Pool;

static Ax07Pool g_ax07_pool = {
    .call_mu = PTHREAD_MUTEX_INITIALIZER,
    .mu      = PTHREAD_MUTEX_INITIALIZER,
    .work_cv = PTHREAD_COND_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
    .n_workers = 0,
    .shutdown = 0,
    .job_gen = 0,
};

/* Defined in ax07_core.c to clean up thread-local Zstd contexts on shutdown */
static void thread_cleanup_zstd(void);

static void *ax07_pool_worker_main(void *arg) {
    uint32_t wid = (uint32_t)(uintptr_t)arg;
    uint64_t seen_gen = 0;

    for (;;) {
        pthread_mutex_lock(&g_ax07_pool.mu);
        while (!g_ax07_pool.shutdown &&
               (g_ax07_pool.job_gen == seen_gen || wid >= g_ax07_pool.active_limit)) {
            pthread_cond_wait(&g_ax07_pool.work_cv, &g_ax07_pool.mu);
        }
        if (g_ax07_pool.shutdown) {
            pthread_mutex_unlock(&g_ax07_pool.mu);
            break;
        }
        seen_gen = g_ax07_pool.job_gen;
        Ax07PoolFn fn = g_ax07_pool.fn;
        void *ctx = g_ax07_pool.ctx;
        uint32_t n_tasks = g_ax07_pool.n_tasks;
        pthread_mutex_unlock(&g_ax07_pool.mu);

        /* Lock-free atomic work stealing across tasks */
        for (;;) {
            uint32_t idx = __atomic_fetch_add(&g_ax07_pool.next_idx, 1U, __ATOMIC_RELAXED);
            if (idx >= n_tasks) break;
            fn(ctx, idx);
        }

        pthread_mutex_lock(&g_ax07_pool.mu);
        if (--g_ax07_pool.in_flight == 0) {
            pthread_cond_signal(&g_ax07_pool.done_cv);
        }
        pthread_mutex_unlock(&g_ax07_pool.mu);
    }
    thread_cleanup_zstd();
    return NULL;
}

static void ax07_pool_atexit(void) {
    pthread_mutex_lock(&g_ax07_pool.mu);
    g_ax07_pool.shutdown = 1;
    pthread_cond_broadcast(&g_ax07_pool.work_cv);
    int nw = g_ax07_pool.n_workers;
    g_ax07_pool.n_workers = 0;
    pthread_mutex_unlock(&g_ax07_pool.mu);
    for (int i = 0; i < nw; i++) {
        pthread_join(g_ax07_pool.tids[i], NULL);
    }
}

/* Execute n_tasks calling fn(ctx, 0..n_tasks-1) across up to nthreads (including caller). */
static void ax07_pool_run(uint32_t n_tasks, int nthreads, Ax07PoolFn fn, void *ctx) {
    if (n_tasks == 0) return;
    if (nthreads <= 1 || n_tasks <= 1) {
        for (uint32_t i = 0; i < n_tasks; i++) fn(ctx, i);
        return;
    }
    uint32_t want_bg = (uint32_t)(nthreads - 1);
    if (want_bg > n_tasks - 1) want_bg = n_tasks - 1;
    if (want_bg > AX07_POOL_MAX_WORKERS) want_bg = AX07_POOL_MAX_WORKERS;

    pthread_mutex_lock(&g_ax07_pool.call_mu);

    /* Lazily grow background worker pool up to want_bg */
    pthread_mutex_lock(&g_ax07_pool.mu);
    if (g_ax07_pool.n_workers == 0 && !g_ax07_pool.shutdown) {
        atexit(ax07_pool_atexit);
    }
    while ((uint32_t)g_ax07_pool.n_workers < want_bg && !g_ax07_pool.shutdown) {
        int wid = g_ax07_pool.n_workers;
        if (pthread_create(&g_ax07_pool.tids[wid], NULL, ax07_pool_worker_main,
                           (void *)(uintptr_t)(uint32_t)wid) != 0) {
            break;
        }
        g_ax07_pool.n_workers++;
    }
    uint32_t use_bg = ((uint32_t)g_ax07_pool.n_workers < want_bg)
                    ? (uint32_t)g_ax07_pool.n_workers : want_bg;

    g_ax07_pool.fn = fn;
    g_ax07_pool.ctx = ctx;
    g_ax07_pool.n_tasks = n_tasks;
    __atomic_store_n(&g_ax07_pool.next_idx, 0U, __ATOMIC_RELAXED);
    g_ax07_pool.active_limit = use_bg;
    g_ax07_pool.in_flight = use_bg;
    g_ax07_pool.job_gen++;
    if (use_bg > 0) {
        pthread_cond_broadcast(&g_ax07_pool.work_cv);
    }
    pthread_mutex_unlock(&g_ax07_pool.mu);

    /* Caller thread participates in lock-free work queue */
    for (;;) {
        uint32_t idx = __atomic_fetch_add(&g_ax07_pool.next_idx, 1U, __ATOMIC_RELAXED);
        if (idx >= n_tasks) break;
        fn(ctx, idx);
    }

    if (use_bg > 0) {
        pthread_mutex_lock(&g_ax07_pool.mu);
        while (g_ax07_pool.in_flight > 0) {
            pthread_cond_wait(&g_ax07_pool.done_cv, &g_ax07_pool.mu);
        }
        pthread_mutex_unlock(&g_ax07_pool.mu);
    }

    pthread_mutex_unlock(&g_ax07_pool.call_mu);
}

#endif /* AX07_POOL_H */
