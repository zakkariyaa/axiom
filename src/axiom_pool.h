/*
 * axiom_pool.h -- Low-latency persistent pthread worker pool for Axiom.
 *
 * Eliminates OS pthread_create/pthread_join overhead (~100-300 us per call)
 * on small/medium (0.5-4 MB) arrays while keeping 100% deterministic task
 * partitioning and thread-safety across concurrent callers.
 */
#ifndef AXIOM_POOL_H
#define AXIOM_POOL_H

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

#define AXIOM_POOL_MAX_WORKERS 16

typedef void (*AxiomPoolFn)(void *ctx, uint32_t task_idx);

typedef struct {
    pthread_mutex_t call_mu;   /* serializes top-level parallel calls */
    pthread_mutex_t mu;
    pthread_cond_t  work_cv;
    pthread_cond_t  done_cv;
    pthread_t       tids[AXIOM_POOL_MAX_WORKERS];
    int             n_workers; /* number of background threads alive */
    int             shutdown;

    /* Active job state */
    uint64_t        job_gen;
    AxiomPoolFn     fn;
    void           *ctx;
    uint32_t        n_tasks;
    uint32_t        next_idx;
    uint32_t        active_limit;
    uint32_t        in_flight;
} AxiomPool;

static AxiomPool g_axiom_pool = {
    .call_mu = PTHREAD_MUTEX_INITIALIZER,
    .mu      = PTHREAD_MUTEX_INITIALIZER,
    .work_cv = PTHREAD_COND_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
    .n_workers = 0,
    .shutdown = 0,
    .job_gen = 0,
};

/* Defined in axiom_core.c to clean up thread-local Zstd contexts on shutdown */
static void thread_cleanup_zstd(void);

static void *axiom_pool_worker_main(void *arg) {
    uint32_t wid = (uint32_t)(uintptr_t)arg;
    uint64_t seen_gen = 0;

    for (;;) {
        pthread_mutex_lock(&g_axiom_pool.mu);
        while (!g_axiom_pool.shutdown &&
               (g_axiom_pool.job_gen == seen_gen || wid >= g_axiom_pool.active_limit)) {
            pthread_cond_wait(&g_axiom_pool.work_cv, &g_axiom_pool.mu);
        }
        if (g_axiom_pool.shutdown) {
            pthread_mutex_unlock(&g_axiom_pool.mu);
            break;
        }
        seen_gen = g_axiom_pool.job_gen;
        AxiomPoolFn fn = g_axiom_pool.fn;
        void *ctx = g_axiom_pool.ctx;
        uint32_t n_tasks = g_axiom_pool.n_tasks;
        pthread_mutex_unlock(&g_axiom_pool.mu);

        /* Lock-free atomic work stealing across tasks */
        for (;;) {
            uint32_t idx = __atomic_fetch_add(&g_axiom_pool.next_idx, 1U, __ATOMIC_RELAXED);
            if (idx >= n_tasks) break;
            fn(ctx, idx);
        }

        pthread_mutex_lock(&g_axiom_pool.mu);
        if (--g_axiom_pool.in_flight == 0) {
            pthread_cond_signal(&g_axiom_pool.done_cv);
        }
        pthread_mutex_unlock(&g_axiom_pool.mu);
    }
    thread_cleanup_zstd();
    return NULL;
}

static void axiom_pool_atexit(void) {
    pthread_mutex_lock(&g_axiom_pool.mu);
    g_axiom_pool.shutdown = 1;
    pthread_cond_broadcast(&g_axiom_pool.work_cv);
    int nw = g_axiom_pool.n_workers;
    g_axiom_pool.n_workers = 0;
    pthread_mutex_unlock(&g_axiom_pool.mu);
    for (int i = 0; i < nw; i++) {
        pthread_join(g_axiom_pool.tids[i], NULL);
    }
}

/* Execute n_tasks calling fn(ctx, 0..n_tasks-1) across up to nthreads (including caller). */
static void axiom_pool_run(uint32_t n_tasks, int nthreads, AxiomPoolFn fn, void *ctx) {
    if (n_tasks == 0) return;
    if (nthreads <= 1 || n_tasks <= 1) {
        for (uint32_t i = 0; i < n_tasks; i++) fn(ctx, i);
        return;
    }
    uint32_t want_bg = (uint32_t)(nthreads - 1);
    if (want_bg > n_tasks - 1) want_bg = n_tasks - 1;
    if (want_bg > AXIOM_POOL_MAX_WORKERS) want_bg = AXIOM_POOL_MAX_WORKERS;

    pthread_mutex_lock(&g_axiom_pool.call_mu);

    /* Lazily grow background worker pool up to want_bg */
    pthread_mutex_lock(&g_axiom_pool.mu);
    if (g_axiom_pool.n_workers == 0 && !g_axiom_pool.shutdown) {
        atexit(axiom_pool_atexit);
    }
    while ((uint32_t)g_axiom_pool.n_workers < want_bg && !g_axiom_pool.shutdown) {
        int wid = g_axiom_pool.n_workers;
        if (pthread_create(&g_axiom_pool.tids[wid], NULL, axiom_pool_worker_main,
                           (void *)(uintptr_t)(uint32_t)wid) != 0) {
            break;
        }
        g_axiom_pool.n_workers++;
    }
    uint32_t use_bg = ((uint32_t)g_axiom_pool.n_workers < want_bg)
                    ? (uint32_t)g_axiom_pool.n_workers : want_bg;

    g_axiom_pool.fn = fn;
    g_axiom_pool.ctx = ctx;
    g_axiom_pool.n_tasks = n_tasks;
    __atomic_store_n(&g_axiom_pool.next_idx, 0U, __ATOMIC_RELAXED);
    g_axiom_pool.active_limit = use_bg;
    g_axiom_pool.in_flight = use_bg;
    g_axiom_pool.job_gen++;
    if (use_bg > 0) {
        pthread_cond_broadcast(&g_axiom_pool.work_cv);
    }
    pthread_mutex_unlock(&g_axiom_pool.mu);

    /* Caller thread participates in lock-free work queue */
    for (;;) {
        uint32_t idx = __atomic_fetch_add(&g_axiom_pool.next_idx, 1U, __ATOMIC_RELAXED);
        if (idx >= n_tasks) break;
        fn(ctx, idx);
    }

    if (use_bg > 0) {
        pthread_mutex_lock(&g_axiom_pool.mu);
        while (g_axiom_pool.in_flight > 0) {
            pthread_cond_wait(&g_axiom_pool.done_cv, &g_axiom_pool.mu);
        }
        pthread_mutex_unlock(&g_axiom_pool.mu);
    }

    pthread_mutex_unlock(&g_axiom_pool.call_mu);
}

#endif /* AXIOM_POOL_H */
