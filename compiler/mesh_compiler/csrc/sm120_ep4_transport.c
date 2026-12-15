// SPDX-License-Identifier: Apache-2.0
// Pure C pthread busy-poll socket transport for 2-node 4x RTX 5090 (SM 120) EP=4.
// Operates directly on page-locked pinned host pointers (cudaHostAlloc) with ZERO Python GIL
// acquisition during CUDA event polling, TCP dispatch/combine I/O, and adaptive busy-spin waiting.

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <linux/futex.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#ifndef TCP_QUICKACK
#define TCP_QUICKACK 12
#endif
#ifndef SO_BUSY_POLL
#define SO_BUSY_POLL 46
#endif

#define EP4_MAGIC_0 'E'
#define EP4_MAGIC_1 'P'
#define EP4_MAGIC_2 '4'
#define EP4_MAGIC_3 'I'
#define EP4_VERSION 1

#define EP4_MSG_HELLO       1
#define EP4_MSG_DISPATCH    2
#define EP4_MSG_COMBINE     3
#define EP4_MSG_PING        4
#define EP4_MSG_PONG        5
#define EP4_MSG_GET_STATS   6
#define EP4_MSG_STATS_RESP  7
#define EP4_MSG_RESET_STATS 8
#define EP4_MSG_ACK         9
#define EP4_MSG_SHUTDOWN    10
#define EP4_MSG_RAIL2_CHUNK 11

#define EP4_FLAG_HAS_PAYLOAD (1u << 0)
#define EP4_FLAG_DUAL_RAIL   (1u << 1)

#define EP4_ROLE_COORDINATOR 0
#define EP4_ROLE_WORKER      1

#define EP4_OK               0
#define EP4_ERR_EOF          1
#define EP4_ERR_SYS          2
#define EP4_ERR_PROTO        3
#define EP4_ERR_NEED_GROW    4
#define EP4_ERR_CUDA         5
#define EP4_ERR_CLOSED       6
#define EP4_ERR_MISMATCH     7

#define CUDA_SUCCESS_VAL         0
#define CUDA_ERR_NOT_READY_VAL   600
#define CUDA_MEMCPY_H2D_VAL      1

typedef int (*fn_cuda_set_device_t)(int device);
typedef int (*fn_cuda_event_query_t)(void *event);
typedef int (*fn_cuda_event_sync_t)(void *event);
typedef int (*fn_cuda_event_record_t)(void *event, void *stream);
typedef int (*fn_cuda_memcpy_async_t)(void *dst, const void *src, size_t count, int kind, void *stream);

typedef struct __attribute__((packed)) Ep4Hdr {
    char     magic[4];
    uint8_t  version;
    uint8_t  msg_type;
    uint16_t flags;
    uint32_t seq_id;
    int32_t  layer;
    uint32_t m_tokens;
    uint32_t dim;
    uint16_t topk;
    uint16_t aux_u16;
    float    aux_f32;
} Ep4Hdr;

_Static_assert(sizeof(Ep4Hdr) == 32, "Ep4Hdr must be 32 bytes");

typedef struct __attribute__((packed)) Ep4Rail2Hdr {
    char     magic[4];
    uint32_t seq_id;
    uint32_t offset;
    uint32_t nbytes;
    uint32_t flags;
} Ep4Rail2Hdr;

_Static_assert(sizeof(Ep4Rail2Hdr) == 20, "Ep4Rail2Hdr must be 20 bytes");

typedef struct Ep4CudaApi {
    fn_cuda_set_device_t   cudaSetDevice;
    fn_cuda_event_query_t  cudaEventQuery;
    fn_cuda_event_sync_t   cudaEventSynchronize;
    fn_cuda_event_record_t cudaEventRecord;
    fn_cuda_memcpy_async_t cudaMemcpyAsync;
} Ep4CudaApi;

typedef struct Ep4DispatchAsyncReq {
    uint32_t seq_id;
    int32_t  layer;
    uint32_t m_tokens;
    uint32_t dim;
    uint16_t topk;
    uint16_t force_roundtrip;
    int32_t  rem_lo;
    int32_t  rem_hi;
    int32_t  target_dev_idx;
    int32_t  _pad0;
    uint64_t d2h_done_ev;
    uint64_t x_i8_ptr;
    uint64_t x_sc_ptr;
    uint64_t idx_ptr;
    uint64_t w_ptr;
    uint64_t y_i8_ptr;
    uint64_t y_sc_ptr;
    uint64_t dst_gpu_y_i8_ptr;
    uint64_t dst_gpu_y_sc_ptr;
    uint64_t h2d_stream;
    uint64_t h2d_done_ev;
} Ep4DispatchAsyncReq;

typedef struct Ep4CombineResult {
    int32_t  status;
    int32_t  err_code;
    uint32_t seq_id;
    int32_t  layer;
    uint32_t m_tokens;
    uint32_t has_output;
    uint32_t skipped_empty;
    uint32_t _pad0;
    float    worker_compute_ms;
    float    _pad1;
    uint64_t tx_bytes;
    uint64_t rx_bytes;
    uint64_t rail0_bytes;
    uint64_t rail1_bytes;
    uint64_t io_done_ns;
} Ep4CombineResult;

typedef struct Ep4WorkerRecvResult {
    int32_t  status;
    int32_t  err_code;
    uint8_t  msg_type;
    uint8_t  _pad0;
    uint16_t flags;
    uint32_t seq_id;
    int32_t  layer;
    uint32_t m_tokens;
    uint32_t dim;
    uint16_t topk;
    uint16_t _pad1;
    uint32_t rank2_count;
    uint32_t rank3_count;
    uint64_t rx_bytes;
    uint64_t rail0_bytes;
    uint64_t rail1_bytes;
} Ep4WorkerRecvResult;

typedef struct Ep4SendStats {
    int32_t  status;
    int32_t  err_code;
    uint64_t tx_bytes;
    uint64_t rail0_bytes;
    uint64_t rail1_bytes;
} Ep4SendStats;

typedef struct Ep4Rail1Task {
    int      op;        // 0=send, 1=recv
    uint32_t seq_id;
    uint32_t offset;
    uint32_t nbytes;
    void    *buf;
    int      status;
    int      err_code;
} Ep4Rail1Task;

enum {
    SLOT_IDLE    = 0,
    SLOT_PENDING = 1,
    SLOT_DONE    = 2,
    SLOT_STOP    = 3
};

typedef struct Ep4CContext {
    int      role;
    int      fd0;
    int      fd1;
    uint32_t dual_rail_threshold;
    uint32_t busy_spin_us;
    uint32_t closing;
    uint32_t tx_free;

    Ep4CudaApi cuda;

    // Persistent secondary-rail pthread (used only when fd1 >= 0)
    int          has_rail1_thread;
    pthread_t    rail1_thread;
    uint32_t     rail1_state;
    Ep4Rail1Task rail1_task;

    // Persistent coordinator async I/O pthread (used only when role == EP4_ROLE_COORDINATOR)
    int                 has_coord_thread;
    pthread_t           coord_thread;
    uint32_t            coord_state;
    Ep4DispatchAsyncReq coord_req;
    Ep4CombineResult    coord_res;
} Ep4CContext;

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

static inline uint64_t now_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline void futex_wait_u32(uint32_t *addr, uint32_t expected) {
    syscall(SYS_futex, addr, FUTEX_WAIT | FUTEX_PRIVATE_FLAG, expected, NULL, NULL, 0);
}

static inline void futex_wake_one(uint32_t *addr) {
    syscall(SYS_futex, addr, FUTEX_WAKE | FUTEX_PRIVATE_FLAG, 1, NULL, NULL, 0);
}

static inline void futex_wake_all(uint32_t *addr) {
    syscall(SYS_futex, addr, FUTEX_WAKE | FUTEX_PRIVATE_FLAG, INT32_MAX, NULL, NULL, 0);
}

static inline void set_tcp_quickack(int fd) {
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
}

int ep4_c_configure_socket(int fd, int sndbuf_bytes, int rcvbuf_bytes, int busy_poll_us) {
    if (fd < 0) return -EINVAL;
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    set_tcp_quickack(fd);
    if (busy_poll_us > 0) {
        (void)setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &busy_poll_us, sizeof(busy_poll_us));
    }
    if (sndbuf_bytes > 0) {
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf_bytes, sizeof(sndbuf_bytes));
    }
    if (rcvbuf_bytes > 0) {
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf_bytes, sizeof(rcvbuf_bytes));
    }
    return 0;
}

uint64_t ep4_c_now_ns(void) {
    return now_monotonic_ns();
}

static inline uint32_t align_up_u32(uint32_t val, uint32_t align) {
    uint32_t rem = val % align;
    return rem == 0 ? val : (val + (align - rem));
}

static int sendv_all(int fd, struct iovec *iov, int iovcnt, int *out_errno) {
    int idx = 0;
    while (idx < iovcnt) {
        if (iov[idx].iov_len == 0) {
            idx++;
            continue;
        }
        struct msghdr msg;
        memset(&msg, 0, sizeof(msg));
        msg.msg_iov = &iov[idx];
        msg.msg_iovlen = (size_t)(iovcnt - idx);
        ssize_t n = sendmsg(fd, &msg, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (out_errno) *out_errno = errno;
            return EP4_ERR_SYS;
        }
        if (n == 0) {
            if (out_errno) *out_errno = EPIPE;
            return EP4_ERR_EOF;
        }
        size_t rem = (size_t)n;
        while (idx < iovcnt && rem > 0) {
            if (rem >= iov[idx].iov_len) {
                rem -= iov[idx].iov_len;
                iov[idx].iov_len = 0;
                idx++;
            } else {
                iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
                iov[idx].iov_len -= rem;
                rem = 0;
            }
        }
    }
    return EP4_OK;
}

static int recvv_exact_adaptive(
    Ep4CContext *ctx,
    int fd,
    struct iovec *iov,
    int iovcnt,
    int arm_quickack,
    int *out_errno
) {
    int idx = 0;
    uint64_t spin_budget_ns = (uint64_t)ctx->busy_spin_us * 1000ull;
    uint64_t spin_start_ns = 0;
    uint32_t spin_iters = 0;
    int spinning = (spin_budget_ns > 0);

    while (idx < iovcnt) {
        if (iov[idx].iov_len == 0) {
            idx++;
            continue;
        }
        if (__atomic_load_n(&ctx->closing, __ATOMIC_ACQUIRE)) {
            if (out_errno) *out_errno = ECANCELED;
            return EP4_ERR_CLOSED;
        }

        struct msghdr msg;
        memset(&msg, 0, sizeof(msg));
        msg.msg_iov = &iov[idx];
        msg.msg_iovlen = (size_t)(iovcnt - idx);

        ssize_t n = recvmsg(fd, &msg, MSG_DONTWAIT);
        if (n > 0) {
            size_t rem = (size_t)n;
            while (idx < iovcnt && rem > 0) {
                if (rem >= iov[idx].iov_len) {
                    rem -= iov[idx].iov_len;
                    iov[idx].iov_len = 0;
                    idx++;
                } else {
                    iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
                    iov[idx].iov_len -= rem;
                    rem = 0;
                }
            }
            // Data arrived: stay hot in spin mode for the remainder of this frame.
            spinning = (spin_budget_ns > 0);
            spin_start_ns = 0;
            spin_iters = 0;
            continue;
        }
        if (n == 0) {
            if (out_errno) *out_errno = 0;
            return EP4_ERR_EOF;
        }
        int err = errno;
        if (err == EINTR) continue;
        if (err != EAGAIN && err != EWOULDBLOCK) {
            if (out_errno) *out_errno = err;
            return EP4_ERR_SYS;
        }

        if (spinning) {
            cpu_relax();
            spin_iters++;
            if ((spin_iters & 63u) == 0u) {
                uint64_t now = now_monotonic_ns();
                if (spin_start_ns == 0) {
                    spin_start_ns = now;
                } else if (now - spin_start_ns >= spin_budget_ns) {
                    spinning = 0;
                }
            }
            continue;
        }

        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int prc = poll(&pfd, 1, 100);
        if (prc < 0) {
            if (errno == EINTR) continue;
            if (out_errno) *out_errno = errno;
            return EP4_ERR_SYS;
        }
        if (prc > 0) {
            if (pfd.revents & (POLLERR | POLLNVAL)) {
                if (out_errno) *out_errno = EIO;
                return EP4_ERR_SYS;
            }
            // Socket woke up: re-enable spin for the remaining bytes of this packet.
            spinning = (spin_budget_ns > 0);
            spin_start_ns = 0;
            spin_iters = 0;
        }
    }

    if (arm_quickack) {
        set_tcp_quickack(fd);
    }
    return EP4_OK;
}

static int recv_exact_buf(Ep4CContext *ctx, int fd, void *buf, size_t len, int arm_quickack, int *out_errno) {
    if (len == 0) return EP4_OK;
    struct iovec iov;
    iov.iov_base = buf;
    iov.iov_len = len;
    return recvv_exact_adaptive(ctx, fd, &iov, 1, arm_quickack, out_errno);
}

static int send_exact_buf(int fd, const void *buf, size_t len, int *out_errno) {
    if (len == 0) return EP4_OK;
    struct iovec iov;
    iov.iov_base = (void *)buf;
    iov.iov_len = len;
    return sendv_all(fd, &iov, 1, out_errno);
}

// ---------------------------------------------------------------------------
// Persistent Rail-1 Worker Thread (Dual-Rail Large Payload Striping)
// ---------------------------------------------------------------------------

static void *rail1_thread_main(void *arg) {
    Ep4CContext *ctx = (Ep4CContext *)arg;
    uint64_t spin_budget_ns = (uint64_t)ctx->busy_spin_us * 1000ull;

    for (;;) {
        uint32_t st = __atomic_load_n(&ctx->rail1_state, __ATOMIC_ACQUIRE);
        if (st != SLOT_PENDING && st != SLOT_STOP) {
            uint64_t t0 = 0;
            uint32_t iters = 0;
            while ((st = __atomic_load_n(&ctx->rail1_state, __ATOMIC_ACQUIRE)) != SLOT_PENDING && st != SLOT_STOP) {
                if (spin_budget_ns > 0) {
                    cpu_relax();
                    iters++;
                    if ((iters & 63u) == 0u) {
                        uint64_t now = now_monotonic_ns();
                        if (t0 == 0) t0 = now;
                        else if (now - t0 >= spin_budget_ns) {
                            futex_wait_u32(&ctx->rail1_state, st);
                            t0 = 0;
                            iters = 0;
                        }
                    }
                } else {
                    futex_wait_u32(&ctx->rail1_state, st);
                }
            }
        }
        if (st == SLOT_STOP) {
            return NULL;
        }
        Ep4Rail1Task *t = &ctx->rail1_task;
        int err = 0;
        int rc = EP4_OK;
        if (t->op == 0) {
            Ep4Rail2Hdr r2;
            r2.magic[0] = EP4_MAGIC_0;
            r2.magic[1] = EP4_MAGIC_1;
            r2.magic[2] = EP4_MAGIC_2;
            r2.magic[3] = EP4_MAGIC_3;
            r2.seq_id = t->seq_id;
            r2.offset = t->offset;
            r2.nbytes = t->nbytes;
            r2.flags = 0;
            struct iovec iov[2];
            iov[0].iov_base = &r2;
            iov[0].iov_len = sizeof(r2);
            iov[1].iov_base = t->buf;
            iov[1].iov_len = t->nbytes;
            rc = sendv_all(ctx->fd1, iov, 2, &err);
        } else {
            Ep4Rail2Hdr r2;
            rc = recv_exact_buf(ctx, ctx->fd1, &r2, sizeof(r2), 0, &err);
            if (rc == EP4_OK) {
                if (r2.magic[0] != EP4_MAGIC_0 || r2.magic[1] != EP4_MAGIC_1 ||
                    r2.magic[2] != EP4_MAGIC_2 || r2.magic[3] != EP4_MAGIC_3 ||
                    r2.seq_id != t->seq_id || r2.offset != t->offset || r2.nbytes != t->nbytes) {
                    rc = EP4_ERR_PROTO;
                    err = EPROTO;
                } else {
                    rc = recv_exact_buf(ctx, ctx->fd1, t->buf, t->nbytes, 1, &err);
                }
            }
        }
        t->status = rc;
        t->err_code = err;
        __atomic_store_n(&ctx->rail1_state, SLOT_DONE, __ATOMIC_RELEASE);
        futex_wake_one(&ctx->rail1_state);
    }
}

static int run_dual_rail_send(
    Ep4CContext *ctx,
    uint32_t seq_id,
    const uint8_t *buf,
    uint32_t nbytes,
    uint64_t *out_r0,
    uint64_t *out_r1,
    int *out_errno
) {
    uint32_t split = align_up_u32((uint32_t)(((uint64_t)nbytes * 64ull) / 100ull), 256u);
    if (ctx->fd1 < 0 || !ctx->has_rail1_thread || split == 0 || split >= nbytes) {
        int rc = send_exact_buf(ctx->fd0, buf, nbytes, out_errno);
        *out_r0 = nbytes;
        *out_r1 = 0;
        return rc;
    }

    uint32_t part1_len = nbytes - split;
    ctx->rail1_task.op = 0;
    ctx->rail1_task.seq_id = seq_id;
    ctx->rail1_task.offset = split;
    ctx->rail1_task.nbytes = part1_len;
    ctx->rail1_task.buf = (void *)(buf + split);
    ctx->rail1_task.status = EP4_OK;
    ctx->rail1_task.err_code = 0;
    __atomic_store_n(&ctx->rail1_state, SLOT_PENDING, __ATOMIC_RELEASE);
    futex_wake_one(&ctx->rail1_state);

    int err0 = 0;
    int rc0 = send_exact_buf(ctx->fd0, buf, split, &err0);

    while (__atomic_load_n(&ctx->rail1_state, __ATOMIC_ACQUIRE) != SLOT_DONE) {
        cpu_relax();
    }
    int rc1 = ctx->rail1_task.status;
    int err1 = ctx->rail1_task.err_code;
    __atomic_store_n(&ctx->rail1_state, SLOT_IDLE, __ATOMIC_RELEASE);
    futex_wake_one(&ctx->rail1_state);

    *out_r0 = split;
    *out_r1 = (uint64_t)part1_len + sizeof(Ep4Rail2Hdr);
    if (rc0 != EP4_OK) {
        if (out_errno) *out_errno = err0;
        return rc0;
    }
    if (rc1 != EP4_OK) {
        if (out_errno) *out_errno = err1;
        return rc1;
    }
    return EP4_OK;
}

static int run_dual_rail_recv(
    Ep4CContext *ctx,
    uint32_t seq_id,
    uint8_t *buf,
    uint32_t nbytes,
    uint64_t *out_r0,
    uint64_t *out_r1,
    int *out_errno
) {
    uint32_t split = align_up_u32((uint32_t)(((uint64_t)nbytes * 64ull) / 100ull), 256u);
    if (ctx->fd1 < 0 || !ctx->has_rail1_thread || split == 0 || split >= nbytes) {
        int rc = recv_exact_buf(ctx, ctx->fd0, buf, nbytes, 1, out_errno);
        *out_r0 = nbytes;
        *out_r1 = 0;
        return rc;
    }

    uint32_t part1_len = nbytes - split;
    ctx->rail1_task.op = 1;
    ctx->rail1_task.seq_id = seq_id;
    ctx->rail1_task.offset = split;
    ctx->rail1_task.nbytes = part1_len;
    ctx->rail1_task.buf = (void *)(buf + split);
    ctx->rail1_task.status = EP4_OK;
    ctx->rail1_task.err_code = 0;
    __atomic_store_n(&ctx->rail1_state, SLOT_PENDING, __ATOMIC_RELEASE);
    futex_wake_one(&ctx->rail1_state);

    int err0 = 0;
    int rc0 = recv_exact_buf(ctx, ctx->fd0, buf, split, 1, &err0);

    while (__atomic_load_n(&ctx->rail1_state, __ATOMIC_ACQUIRE) != SLOT_DONE) {
        cpu_relax();
    }
    int rc1 = ctx->rail1_task.status;
    int err1 = ctx->rail1_task.err_code;
    __atomic_store_n(&ctx->rail1_state, SLOT_IDLE, __ATOMIC_RELEASE);
    futex_wake_one(&ctx->rail1_state);

    *out_r0 = split;
    *out_r1 = (uint64_t)part1_len + sizeof(Ep4Rail2Hdr);
    if (rc0 != EP4_OK) {
        if (out_errno) *out_errno = err0;
        return rc0;
    }
    if (rc1 != EP4_OK) {
        if (out_errno) *out_errno = err1;
        return rc1;
    }
    return EP4_OK;
}

static int wait_cuda_event_adaptive(Ep4CContext *ctx, void *ev, int *out_cuda_rc) {
    if (ev == NULL) return EP4_OK;
    if (ctx->cuda.cudaEventQuery == NULL || ctx->cuda.cudaEventSynchronize == NULL) {
        if (out_cuda_rc) *out_cuda_rc = -1;
        return EP4_ERR_CUDA;
    }
    uint64_t spin_budget_ns = (uint64_t)ctx->busy_spin_us * 1000ull;
    if (spin_budget_ns > 0) {
        uint64_t t0 = 0;
        uint32_t iters = 0;
        for (;;) {
            int crc = ctx->cuda.cudaEventQuery(ev);
            if (crc == CUDA_SUCCESS_VAL) {
                return EP4_OK;
            }
            if (crc != CUDA_ERR_NOT_READY_VAL) {
                if (out_cuda_rc) *out_cuda_rc = crc;
                return EP4_ERR_CUDA;
            }
            cpu_relax();
            iters++;
            if ((iters & 63u) == 0u) {
                uint64_t now = now_monotonic_ns();
                if (t0 == 0) t0 = now;
                else if (now - t0 >= spin_budget_ns) break;
            }
        }
    }
    int crc = ctx->cuda.cudaEventSynchronize(ev);
    if (crc != CUDA_SUCCESS_VAL) {
        if (out_cuda_rc) *out_cuda_rc = crc;
        return EP4_ERR_CUDA;
    }
    return EP4_OK;
}

static inline void fill_ep4_hdr(
    Ep4Hdr *h,
    uint8_t msg_type,
    uint16_t flags,
    uint32_t seq_id,
    int32_t layer,
    uint32_t m_tokens,
    uint32_t dim,
    uint16_t topk,
    float aux_f32
) {
    h->magic[0] = EP4_MAGIC_0;
    h->magic[1] = EP4_MAGIC_1;
    h->magic[2] = EP4_MAGIC_2;
    h->magic[3] = EP4_MAGIC_3;
    h->version = EP4_VERSION;
    h->msg_type = msg_type;
    h->flags = flags;
    h->seq_id = seq_id;
    h->layer = layer;
    h->m_tokens = m_tokens;
    h->dim = dim;
    h->topk = topk;
    h->aux_u16 = 0;
    h->aux_f32 = aux_f32;
}

// ---------------------------------------------------------------------------
// Direct Synchronous Coordinator C Calls: ep4_c_send_dispatch / ep4_c_wait_combine
// ---------------------------------------------------------------------------

int ep4_c_send_dispatch(
    Ep4CContext *ctx,
    uint32_t seq_id,
    int32_t layer,
    uint32_t m_tokens,
    uint32_t dim,
    uint16_t topk,
    uint64_t x_i8_ptr,
    uint64_t x_sc_ptr,
    uint64_t idx_ptr,
    uint64_t w_ptr,
    Ep4SendStats *out_stats
) {
    uint32_t n_x = m_tokens * dim;
    uint32_t n_sc = m_tokens * 4u;
    uint32_t n_i = m_tokens * (uint32_t)topk * 4u;
    uint32_t n_w = m_tokens * (uint32_t)topk * 4u;
    int use_dual = (ctx->fd1 >= 0 && ctx->has_rail1_thread && n_x >= ctx->dual_rail_threshold);
    uint16_t flags = (uint16_t)(EP4_FLAG_HAS_PAYLOAD | (use_dual ? EP4_FLAG_DUAL_RAIL : 0u));

    Ep4Hdr hdr;
    fill_ep4_hdr(&hdr, EP4_MSG_DISPATCH, flags, seq_id, layer, m_tokens, dim, topk, 0.0f);

    int err = 0;
    int rc = EP4_OK;
    uint64_t r0 = 0, r1 = 0;
    uint64_t meta = sizeof(hdr) + n_sc + n_i + n_w;

    if (!use_dual) {
        struct iovec iov[5];
        iov[0].iov_base = &hdr;
        iov[0].iov_len = sizeof(hdr);
        iov[1].iov_base = (void *)(uintptr_t)x_i8_ptr;
        iov[1].iov_len = n_x;
        iov[2].iov_base = (void *)(uintptr_t)x_sc_ptr;
        iov[2].iov_len = n_sc;
        iov[3].iov_base = (void *)(uintptr_t)idx_ptr;
        iov[3].iov_len = n_i;
        iov[4].iov_base = (void *)(uintptr_t)w_ptr;
        iov[4].iov_len = n_w;
        rc = sendv_all(ctx->fd0, iov, 5, &err);
        r0 = n_x;
        r1 = 0;
    } else {
        rc = send_exact_buf(ctx->fd0, &hdr, sizeof(hdr), &err);
        if (rc == EP4_OK) {
            rc = run_dual_rail_send(ctx, seq_id, (const uint8_t *)(uintptr_t)x_i8_ptr, n_x, &r0, &r1, &err);
        }
        if (rc == EP4_OK) {
            struct iovec iov[3];
            iov[0].iov_base = (void *)(uintptr_t)x_sc_ptr;
            iov[0].iov_len = n_sc;
            iov[1].iov_base = (void *)(uintptr_t)idx_ptr;
            iov[1].iov_len = n_i;
            iov[2].iov_base = (void *)(uintptr_t)w_ptr;
            iov[2].iov_len = n_w;
            rc = sendv_all(ctx->fd0, iov, 3, &err);
        }
    }

    if (out_stats) {
        out_stats->status = rc;
        out_stats->err_code = err;
        out_stats->tx_bytes = meta + r0 + r1;
        out_stats->rail0_bytes = meta + r0;
        out_stats->rail1_bytes = r1;
    }
    return rc;
}

int ep4_c_wait_combine(
    Ep4CContext *ctx,
    uint32_t expected_seq_id,
    int32_t expected_layer,
    uint32_t expected_m_tokens,
    uint32_t expected_dim,
    uint64_t y_i8_ptr,
    uint64_t y_sc_ptr,
    Ep4CombineResult *out_res
) {
    Ep4CombineResult res;
    memset(&res, 0, sizeof(res));

    Ep4Hdr hdr;
    int err = 0;
    int rc = recv_exact_buf(ctx, ctx->fd0, &hdr, sizeof(hdr), 0, &err);
    if (rc != EP4_OK) {
        res.status = rc;
        res.err_code = err;
        if (out_res) *out_res = res;
        return rc;
    }

    if (hdr.magic[0] != EP4_MAGIC_0 || hdr.magic[1] != EP4_MAGIC_1 ||
        hdr.magic[2] != EP4_MAGIC_2 || hdr.magic[3] != EP4_MAGIC_3 ||
        hdr.version != EP4_VERSION || hdr.msg_type != EP4_MSG_COMBINE) {
        res.status = EP4_ERR_PROTO;
        res.err_code = (int32_t)hdr.msg_type;
        if (out_res) *out_res = res;
        return EP4_ERR_PROTO;
    }
    if (hdr.seq_id != expected_seq_id || hdr.layer != expected_layer ||
        hdr.m_tokens != expected_m_tokens || hdr.dim != expected_dim) {
        res.status = EP4_ERR_MISMATCH;
        res.seq_id = hdr.seq_id;
        res.layer = hdr.layer;
        res.m_tokens = hdr.m_tokens;
        if (out_res) *out_res = res;
        return EP4_ERR_MISMATCH;
    }

    uint32_t has_out = (hdr.flags & EP4_FLAG_HAS_PAYLOAD) ? 1u : 0u;
    int rx_dual = (hdr.flags & EP4_FLAG_DUAL_RAIL) ? 1 : 0;
    uint64_t r0_rx = sizeof(hdr);
    uint64_t r1_rx = 0;

    if (has_out) {
        uint32_t n_yi8 = expected_m_tokens * expected_dim;
        uint32_t n_ysc = expected_m_tokens * 4u;
        if (!rx_dual) {
            struct iovec iov[2];
            iov[0].iov_base = (void *)(uintptr_t)y_i8_ptr;
            iov[0].iov_len = n_yi8;
            iov[1].iov_base = (void *)(uintptr_t)y_sc_ptr;
            iov[1].iov_len = n_ysc;
            rc = recvv_exact_adaptive(ctx, ctx->fd0, iov, 2, 1, &err);
            r0_rx += (uint64_t)n_yi8 + (uint64_t)n_ysc;
        } else {
            uint64_t dr0 = 0, dr1 = 0;
            rc = run_dual_rail_recv(ctx, expected_seq_id, (uint8_t *)(uintptr_t)y_i8_ptr, n_yi8, &dr0, &dr1, &err);
            if (rc == EP4_OK) {
                rc = recv_exact_buf(ctx, ctx->fd0, (void *)(uintptr_t)y_sc_ptr, n_ysc, 1, &err);
            }
            r0_rx += dr0 + (uint64_t)n_ysc;
            r1_rx += dr1;
        }
        if (rc != EP4_OK) {
            res.status = rc;
            res.err_code = err;
            if (out_res) *out_res = res;
            return rc;
        }
    } else {
        set_tcp_quickack(ctx->fd0);
    }

    res.status = EP4_OK;
    res.err_code = 0;
    res.seq_id = hdr.seq_id;
    res.layer = hdr.layer;
    res.m_tokens = hdr.m_tokens;
    res.has_output = has_out;
    res.skipped_empty = 0;
    res.worker_compute_ms = hdr.aux_f32;
    res.rx_bytes = r0_rx + r1_rx;
    res.rail0_bytes = r0_rx;
    res.rail1_bytes = r1_rx;
    res.io_done_ns = now_monotonic_ns();
    if (out_res) *out_res = res;
    return EP4_OK;
}

// ---------------------------------------------------------------------------
// Persistent Coordinator Async I/O Pthread (Zero GIL Overlap Behind Local MoE)
// ---------------------------------------------------------------------------

static void *coord_thread_main(void *arg) {
    Ep4CContext *ctx = (Ep4CContext *)arg;
    uint64_t spin_budget_ns = (uint64_t)ctx->busy_spin_us * 1000ull;

    for (;;) {
        uint32_t st = __atomic_load_n(&ctx->coord_state, __ATOMIC_ACQUIRE);
        if (st != SLOT_PENDING && st != SLOT_STOP) {
            uint64_t t0 = 0;
            uint32_t iters = 0;
            while ((st = __atomic_load_n(&ctx->coord_state, __ATOMIC_ACQUIRE)) != SLOT_PENDING && st != SLOT_STOP) {
                if (spin_budget_ns > 0) {
                    cpu_relax();
                    iters++;
                    if ((iters & 63u) == 0u) {
                        uint64_t now = now_monotonic_ns();
                        if (t0 == 0) t0 = now;
                        else if (now - t0 >= spin_budget_ns) {
                            futex_wait_u32(&ctx->coord_state, st);
                            t0 = 0;
                            iters = 0;
                        }
                    }
                } else {
                    futex_wait_u32(&ctx->coord_state, st);
                }
            }
        }
        if (st == SLOT_STOP) {
            return NULL;
        }

        Ep4DispatchAsyncReq req = ctx->coord_req;
        Ep4CombineResult res;
        memset(&res, 0, sizeof(res));
        res.seq_id = req.seq_id;
        res.layer = req.layer;
        res.m_tokens = req.m_tokens;

        int cuda_rc = 0;
        int rc = wait_cuda_event_adaptive(ctx, (void *)(uintptr_t)req.d2h_done_ev, &cuda_rc);
        if (rc != EP4_OK) {
            __atomic_store_n(&ctx->tx_free, 1u, __ATOMIC_RELEASE);
            futex_wake_one(&ctx->tx_free);
            res.status = rc;
            res.err_code = cuda_rc;
            ctx->coord_res = res;
            __atomic_store_n(&ctx->coord_state, SLOT_DONE, __ATOMIC_RELEASE);
            futex_wake_one(&ctx->coord_state);
            continue;
        }

        if (!req.force_roundtrip) {
            const int32_t *idx = (const int32_t *)(uintptr_t)req.idx_ptr;
            uint32_t n_idx = req.m_tokens * (uint32_t)req.topk;
            int has_remote = 0;
            for (uint32_t i = 0; i < n_idx; i++) {
                int32_t e = idx[i];
                if (e >= req.rem_lo && e < req.rem_hi) {
                    has_remote = 1;
                    break;
                }
            }
            if (!has_remote) {
                __atomic_store_n(&ctx->tx_free, 1u, __ATOMIC_RELEASE);
                futex_wake_one(&ctx->tx_free);
                res.status = EP4_OK;
                res.has_output = 0;
                res.skipped_empty = 1;
                res.io_done_ns = now_monotonic_ns();
                ctx->coord_res = res;
                __atomic_store_n(&ctx->coord_state, SLOT_DONE, __ATOMIC_RELEASE);
                futex_wake_one(&ctx->coord_state);
                continue;
            }
        }

        Ep4SendStats sstats;
        memset(&sstats, 0, sizeof(sstats));
        rc = ep4_c_send_dispatch(
            ctx,
            req.seq_id,
            req.layer,
            req.m_tokens,
            req.dim,
            req.topk,
            req.x_i8_ptr,
            req.x_sc_ptr,
            req.idx_ptr,
            req.w_ptr,
            &sstats
        );
        __atomic_store_n(&ctx->tx_free, 1u, __ATOMIC_RELEASE);
        futex_wake_one(&ctx->tx_free);

        if (rc != EP4_OK) {
            res.status = rc;
            res.err_code = sstats.err_code;
            ctx->coord_res = res;
            __atomic_store_n(&ctx->coord_state, SLOT_DONE, __ATOMIC_RELEASE);
            futex_wake_one(&ctx->coord_state);
            continue;
        }

        rc = ep4_c_wait_combine(
            ctx,
            req.seq_id,
            req.layer,
            req.m_tokens,
            req.dim,
            req.y_i8_ptr,
            req.y_sc_ptr,
            &res
        );
        res.tx_bytes = sstats.tx_bytes;
        res.rail0_bytes += sstats.rail0_bytes;
        res.rail1_bytes += sstats.rail1_bytes;

        if (rc == EP4_OK && res.has_output && req.dst_gpu_y_i8_ptr != 0 && req.dst_gpu_y_sc_ptr != 0) {
            if (ctx->cuda.cudaSetDevice == NULL || ctx->cuda.cudaMemcpyAsync == NULL || ctx->cuda.cudaEventRecord == NULL) {
                res.status = EP4_ERR_CUDA;
                res.err_code = -1;
            } else {
                int crc = ctx->cuda.cudaSetDevice(req.target_dev_idx);
                if (crc == CUDA_SUCCESS_VAL) {
                    crc = ctx->cuda.cudaMemcpyAsync(
                        (void *)(uintptr_t)req.dst_gpu_y_i8_ptr,
                        (const void *)(uintptr_t)req.y_i8_ptr,
                        (size_t)req.m_tokens * (size_t)req.dim,
                        CUDA_MEMCPY_H2D_VAL,
                        (void *)(uintptr_t)req.h2d_stream
                    );
                }
                if (crc == CUDA_SUCCESS_VAL) {
                    crc = ctx->cuda.cudaMemcpyAsync(
                        (void *)(uintptr_t)req.dst_gpu_y_sc_ptr,
                        (const void *)(uintptr_t)req.y_sc_ptr,
                        (size_t)req.m_tokens * sizeof(float),
                        CUDA_MEMCPY_H2D_VAL,
                        (void *)(uintptr_t)req.h2d_stream
                    );
                }
                if (crc == CUDA_SUCCESS_VAL && req.h2d_done_ev != 0) {
                    crc = ctx->cuda.cudaEventRecord(
                        (void *)(uintptr_t)req.h2d_done_ev,
                        (void *)(uintptr_t)req.h2d_stream
                    );
                }
                if (crc != CUDA_SUCCESS_VAL) {
                    res.status = EP4_ERR_CUDA;
                    res.err_code = crc;
                }
            }
            res.io_done_ns = now_monotonic_ns();
        }

        ctx->coord_res = res;
        __atomic_store_n(&ctx->coord_state, SLOT_DONE, __ATOMIC_RELEASE);
        futex_wake_one(&ctx->coord_state);
    }
}

void ep4_c_wait_tx_free(Ep4CContext *ctx) {
    uint64_t spin_budget_ns = (uint64_t)ctx->busy_spin_us * 1000ull;
    uint64_t t0 = 0;
    uint32_t iters = 0;
    while (__atomic_load_n(&ctx->tx_free, __ATOMIC_ACQUIRE) == 0u) {
        if (__atomic_load_n(&ctx->closing, __ATOMIC_ACQUIRE)) return;
        if (spin_budget_ns > 0) {
            cpu_relax();
            iters++;
            if ((iters & 63u) == 0u) {
                uint64_t now = now_monotonic_ns();
                if (t0 == 0) t0 = now;
                else if (now - t0 >= spin_budget_ns) {
                    futex_wait_u32(&ctx->tx_free, 0u);
                    t0 = 0;
                    iters = 0;
                }
            }
        } else {
            futex_wait_u32(&ctx->tx_free, 0u);
        }
    }
}

int ep4_c_submit_dispatch_async(Ep4CContext *ctx, const Ep4DispatchAsyncReq *req) {
    if (!ctx || !ctx->has_coord_thread || !req) return EP4_ERR_CLOSED;
    // Ensure prior combine result was consumed and TX pinned buffers are free.
    while (__atomic_load_n(&ctx->coord_state, __ATOMIC_ACQUIRE) != SLOT_IDLE) {
        if (__atomic_load_n(&ctx->closing, __ATOMIC_ACQUIRE)) return EP4_ERR_CLOSED;
        cpu_relax();
    }
    ep4_c_wait_tx_free(ctx);
    __atomic_store_n(&ctx->tx_free, 0u, __ATOMIC_RELEASE);
    ctx->coord_req = *req;
    __atomic_store_n(&ctx->coord_state, SLOT_PENDING, __ATOMIC_RELEASE);
    futex_wake_one(&ctx->coord_state);
    return EP4_OK;
}

int ep4_c_wait_combine_async(Ep4CContext *ctx, Ep4CombineResult *out_res) {
    if (!ctx || !ctx->has_coord_thread) return EP4_ERR_CLOSED;
    uint64_t spin_budget_ns = (uint64_t)ctx->busy_spin_us * 1000ull;
    uint64_t t0 = 0;
    uint32_t iters = 0;
    uint32_t st;
    while ((st = __atomic_load_n(&ctx->coord_state, __ATOMIC_ACQUIRE)) != SLOT_DONE) {
        if (st == SLOT_STOP || __atomic_load_n(&ctx->closing, __ATOMIC_ACQUIRE)) {
            return EP4_ERR_CLOSED;
        }
        if (spin_budget_ns > 0) {
            cpu_relax();
            iters++;
            if ((iters & 63u) == 0u) {
                uint64_t now = now_monotonic_ns();
                if (t0 == 0) t0 = now;
                else if (now - t0 >= spin_budget_ns) {
                    futex_wait_u32(&ctx->coord_state, st);
                    t0 = 0;
                    iters = 0;
                }
            }
        } else {
            futex_wait_u32(&ctx->coord_state, st);
        }
    }
    if (out_res) {
        *out_res = ctx->coord_res;
    }
    int rc = ctx->coord_res.status;
    __atomic_store_n(&ctx->coord_state, SLOT_IDLE, __ATOMIC_RELEASE);
    futex_wake_one(&ctx->coord_state);
    return rc;
}

// ---------------------------------------------------------------------------
// Worker C Calls: ep4_c_recv_dispatch / ep4_c_recv_dispatch_body / ep4_c_send_combine
// ---------------------------------------------------------------------------

static void scan_worker_ranks(
    const int32_t *idx,
    uint32_t n_idx,
    int32_t r2_lo,
    int32_t r2_hi,
    int32_t r3_lo,
    int32_t r3_hi,
    int32_t *out_r2,
    int32_t *out_r3,
    uint32_t max_out,
    uint32_t *out_c2,
    uint32_t *out_c3
) {
    uint32_t c2 = 0, c3 = 0;
    for (uint32_t i = 0; i < n_idx; i++) {
        int32_t e = idx[i];
        if (e >= r2_lo && e < r2_hi) {
            if (out_r2 && c2 < max_out) out_r2[c2] = e;
            c2++;
        } else if (e >= r3_lo && e < r3_hi) {
            if (out_r3 && c3 < max_out) out_r3[c3] = e;
            c3++;
        }
    }
    *out_c2 = c2;
    *out_c3 = c3;
}

int ep4_c_recv_dispatch_body(
    Ep4CContext *ctx,
    uint8_t msg_type,
    uint16_t flags,
    uint32_t seq_id,
    uint32_t m_tokens,
    uint32_t dim,
    uint16_t topk,
    uint64_t x_i8_ptr,
    uint64_t x_sc_ptr,
    uint64_t idx_ptr,
    uint64_t w_ptr,
    int32_t r2_lo,
    int32_t r2_hi,
    int32_t r3_lo,
    int32_t r3_hi,
    int32_t *out_r2_ids,
    int32_t *out_r3_ids,
    uint32_t max_ids_out,
    Ep4WorkerRecvResult *out_res
) {
    int err = 0;
    int rc = EP4_OK;
    int rx_dual = (flags & EP4_FLAG_DUAL_RAIL) ? 1 : 0;
    uint32_t n_x = m_tokens * dim;
    uint32_t n_sc = m_tokens * 4u;
    uint64_t r0 = sizeof(Ep4Hdr);
    uint64_t r1 = 0;

    if (msg_type == EP4_MSG_PING) {
        if (!rx_dual) {
            struct iovec iov[2];
            iov[0].iov_base = (void *)(uintptr_t)x_i8_ptr;
            iov[0].iov_len = n_x;
            iov[1].iov_base = (void *)(uintptr_t)x_sc_ptr;
            iov[1].iov_len = n_sc;
            rc = recvv_exact_adaptive(ctx, ctx->fd0, iov, 2, 1, &err);
            r0 += (uint64_t)n_x + (uint64_t)n_sc;
        } else {
            uint64_t dr0 = 0, dr1 = 0;
            rc = run_dual_rail_recv(ctx, seq_id, (uint8_t *)(uintptr_t)x_i8_ptr, n_x, &dr0, &dr1, &err);
            if (rc == EP4_OK) {
                rc = recv_exact_buf(ctx, ctx->fd0, (void *)(uintptr_t)x_sc_ptr, n_sc, 1, &err);
            }
            r0 += dr0 + (uint64_t)n_sc;
            r1 += dr1;
        }
        if (out_res) {
            out_res->status = rc;
            out_res->err_code = err;
            out_res->rx_bytes = r0 + r1;
            out_res->rail0_bytes = r0;
            out_res->rail1_bytes = r1;
        }
        return rc;
    }

    uint32_t n_i = m_tokens * (uint32_t)topk * 4u;
    uint32_t n_w = m_tokens * (uint32_t)topk * 4u;
    if (!rx_dual) {
        struct iovec iov[4];
        iov[0].iov_base = (void *)(uintptr_t)x_i8_ptr;
        iov[0].iov_len = n_x;
        iov[1].iov_base = (void *)(uintptr_t)x_sc_ptr;
        iov[1].iov_len = n_sc;
        iov[2].iov_base = (void *)(uintptr_t)idx_ptr;
        iov[2].iov_len = n_i;
        iov[3].iov_base = (void *)(uintptr_t)w_ptr;
        iov[3].iov_len = n_w;
        rc = recvv_exact_adaptive(ctx, ctx->fd0, iov, 4, 1, &err);
        r0 += (uint64_t)n_x + (uint64_t)n_sc + (uint64_t)n_i + (uint64_t)n_w;
    } else {
        uint64_t dr0 = 0, dr1 = 0;
        rc = run_dual_rail_recv(ctx, seq_id, (uint8_t *)(uintptr_t)x_i8_ptr, n_x, &dr0, &dr1, &err);
        if (rc == EP4_OK) {
            struct iovec iov[3];
            iov[0].iov_base = (void *)(uintptr_t)x_sc_ptr;
            iov[0].iov_len = n_sc;
            iov[1].iov_base = (void *)(uintptr_t)idx_ptr;
            iov[1].iov_len = n_i;
            iov[2].iov_base = (void *)(uintptr_t)w_ptr;
            iov[2].iov_len = n_w;
            rc = recvv_exact_adaptive(ctx, ctx->fd0, iov, 3, 1, &err);
        }
        r0 += dr0 + (uint64_t)n_sc + (uint64_t)n_i + (uint64_t)n_w;
        r1 += dr1;
    }

    uint32_t c2 = 0, c3 = 0;
    if (rc == EP4_OK) {
        scan_worker_ranks(
            (const int32_t *)(uintptr_t)idx_ptr,
            m_tokens * (uint32_t)topk,
            r2_lo, r2_hi, r3_lo, r3_hi,
            out_r2_ids, out_r3_ids, max_ids_out,
            &c2, &c3
        );
    }
    if (out_res) {
        out_res->status = rc;
        out_res->err_code = err;
        out_res->rank2_count = c2;
        out_res->rank3_count = c3;
        out_res->rx_bytes = r0 + r1;
        out_res->rail0_bytes = r0;
        out_res->rail1_bytes = r1;
    }
    return rc;
}

int ep4_c_recv_dispatch(
    Ep4CContext *ctx,
    uint32_t max_tokens,
    uint32_t expected_dim,
    uint16_t expected_topk,
    uint64_t x_i8_ptr,
    uint64_t x_sc_ptr,
    uint64_t idx_ptr,
    uint64_t w_ptr,
    int32_t r2_lo,
    int32_t r2_hi,
    int32_t r3_lo,
    int32_t r3_hi,
    int32_t *out_r2_ids,
    int32_t *out_r3_ids,
    uint32_t max_ids_out,
    Ep4WorkerRecvResult *out_res
) {
    Ep4WorkerRecvResult res;
    memset(&res, 0, sizeof(res));

    Ep4Hdr hdr;
    int err = 0;
    int rc = recv_exact_buf(ctx, ctx->fd0, &hdr, sizeof(hdr), 0, &err);
    if (rc != EP4_OK) {
        res.status = rc;
        res.err_code = err;
        if (out_res) *out_res = res;
        return rc;
    }
    if (hdr.magic[0] != EP4_MAGIC_0 || hdr.magic[1] != EP4_MAGIC_1 ||
        hdr.magic[2] != EP4_MAGIC_2 || hdr.magic[3] != EP4_MAGIC_3 ||
        hdr.version != EP4_VERSION) {
        res.status = EP4_ERR_PROTO;
        if (out_res) *out_res = res;
        return EP4_ERR_PROTO;
    }

    res.msg_type = hdr.msg_type;
    res.flags = hdr.flags;
    res.seq_id = hdr.seq_id;
    res.layer = hdr.layer;
    res.m_tokens = hdr.m_tokens;
    res.dim = hdr.dim;
    res.topk = hdr.topk;

    if (hdr.msg_type != EP4_MSG_DISPATCH && hdr.msg_type != EP4_MSG_PING) {
        set_tcp_quickack(ctx->fd0);
        res.status = EP4_OK;
        res.rx_bytes = sizeof(hdr);
        res.rail0_bytes = sizeof(hdr);
        if (out_res) *out_res = res;
        return EP4_OK;
    }

    if (hdr.msg_type == EP4_MSG_DISPATCH && (hdr.dim != expected_dim || hdr.topk != expected_topk)) {
        res.status = EP4_ERR_MISMATCH;
        if (out_res) *out_res = res;
        return EP4_ERR_MISMATCH;
    }
    if (hdr.m_tokens > max_tokens) {
        res.status = EP4_ERR_NEED_GROW;
        if (out_res) *out_res = res;
        return EP4_ERR_NEED_GROW;
    }

    rc = ep4_c_recv_dispatch_body(
        ctx,
        hdr.msg_type,
        hdr.flags,
        hdr.seq_id,
        hdr.m_tokens,
        hdr.dim,
        hdr.topk,
        x_i8_ptr,
        x_sc_ptr,
        idx_ptr,
        w_ptr,
        r2_lo,
        r2_hi,
        r3_lo,
        r3_hi,
        out_r2_ids,
        out_r3_ids,
        max_ids_out,
        &res
    );
    if (out_res) *out_res = res;
    return rc;
}

int ep4_c_send_combine(
    Ep4CContext *ctx,
    uint32_t seq_id,
    int32_t layer,
    uint32_t m_tokens,
    uint32_t dim,
    uint16_t topk,
    uint32_t has_output,
    float worker_compute_ms,
    uint64_t d2h_done_ev,
    uint64_t y_i8_ptr,
    uint64_t y_sc_ptr,
    Ep4SendStats *out_stats
) {
    Ep4SendStats st;
    memset(&st, 0, sizeof(st));

    if (has_output && d2h_done_ev != 0) {
        int crc = 0;
        int rc = wait_cuda_event_adaptive(ctx, (void *)(uintptr_t)d2h_done_ev, &crc);
        if (rc != EP4_OK) {
            st.status = rc;
            st.err_code = crc;
            if (out_stats) *out_stats = st;
            return rc;
        }
    }

    int err = 0;
    int rc = EP4_OK;
    if (!has_output) {
        Ep4Hdr hdr;
        fill_ep4_hdr(&hdr, EP4_MSG_COMBINE, 0, seq_id, layer, m_tokens, dim, topk, worker_compute_ms);
        rc = send_exact_buf(ctx->fd0, &hdr, sizeof(hdr), &err);
        st.status = rc;
        st.err_code = err;
        st.tx_bytes = sizeof(hdr);
        st.rail0_bytes = sizeof(hdr);
        st.rail1_bytes = 0;
        if (out_stats) *out_stats = st;
        return rc;
    }

    uint32_t n_yi8 = m_tokens * dim;
    uint32_t n_ysc = m_tokens * 4u;
    int use_dual = (ctx->fd1 >= 0 && ctx->has_rail1_thread && n_yi8 >= ctx->dual_rail_threshold);
    uint16_t flags = (uint16_t)(EP4_FLAG_HAS_PAYLOAD | (use_dual ? EP4_FLAG_DUAL_RAIL : 0u));

    Ep4Hdr hdr;
    fill_ep4_hdr(&hdr, EP4_MSG_COMBINE, flags, seq_id, layer, m_tokens, dim, topk, worker_compute_ms);

    uint64_t r0 = 0, r1 = 0;
    uint64_t meta = sizeof(hdr) + n_ysc;
    if (!use_dual) {
        struct iovec iov[3];
        iov[0].iov_base = &hdr;
        iov[0].iov_len = sizeof(hdr);
        iov[1].iov_base = (void *)(uintptr_t)y_i8_ptr;
        iov[1].iov_len = n_yi8;
        iov[2].iov_base = (void *)(uintptr_t)y_sc_ptr;
        iov[2].iov_len = n_ysc;
        rc = sendv_all(ctx->fd0, iov, 3, &err);
        r0 = n_yi8;
    } else {
        rc = send_exact_buf(ctx->fd0, &hdr, sizeof(hdr), &err);
        if (rc == EP4_OK) {
            rc = run_dual_rail_send(ctx, seq_id, (const uint8_t *)(uintptr_t)y_i8_ptr, n_yi8, &r0, &r1, &err);
        }
        if (rc == EP4_OK) {
            rc = send_exact_buf(ctx->fd0, (const void *)(uintptr_t)y_sc_ptr, n_ysc, &err);
        }
    }

    st.status = rc;
    st.err_code = err;
    st.tx_bytes = meta + r0 + r1;
    st.rail0_bytes = meta + r0;
    st.rail1_bytes = r1;
    if (out_stats) *out_stats = st;
    return rc;
}

// ---------------------------------------------------------------------------
// Ping/Pong Fast C Path (Directly Benchmarks C Busy-Poll Wire in --test-transport)
// ---------------------------------------------------------------------------

int ep4_c_ping_roundtrip(
    Ep4CContext *ctx,
    uint32_t seq_id,
    uint32_t m_tokens,
    uint32_t dim,
    uint16_t topk,
    uint64_t tx_i8_ptr,
    uint64_t tx_sc_ptr,
    uint64_t rx_i8_ptr,
    uint64_t rx_sc_ptr,
    int *out_errno
) {
    uint32_t n_x = m_tokens * dim;
    uint32_t n_sc = m_tokens * 4u;
    int tx_dual = (ctx->fd1 >= 0 && ctx->has_rail1_thread && n_x >= ctx->dual_rail_threshold);
    uint16_t flags = (uint16_t)(EP4_FLAG_HAS_PAYLOAD | (tx_dual ? EP4_FLAG_DUAL_RAIL : 0u));

    Ep4Hdr hdr;
    fill_ep4_hdr(&hdr, EP4_MSG_PING, flags, seq_id, 0, m_tokens, dim, topk, 0.0f);

    int err = 0;
    int rc = EP4_OK;
    if (!tx_dual) {
        struct iovec iov[3];
        iov[0].iov_base = &hdr;
        iov[0].iov_len = sizeof(hdr);
        iov[1].iov_base = (void *)(uintptr_t)tx_i8_ptr;
        iov[1].iov_len = n_x;
        iov[2].iov_base = (void *)(uintptr_t)tx_sc_ptr;
        iov[2].iov_len = n_sc;
        rc = sendv_all(ctx->fd0, iov, 3, &err);
    } else {
        uint64_t r0 = 0, r1 = 0;
        rc = send_exact_buf(ctx->fd0, &hdr, sizeof(hdr), &err);
        if (rc == EP4_OK) rc = run_dual_rail_send(ctx, seq_id, (const uint8_t *)(uintptr_t)tx_i8_ptr, n_x, &r0, &r1, &err);
        if (rc == EP4_OK) rc = send_exact_buf(ctx->fd0, (const void *)(uintptr_t)tx_sc_ptr, n_sc, &err);
    }
    if (rc != EP4_OK) {
        if (out_errno) *out_errno = err;
        return rc;
    }

    Ep4Hdr rhdr;
    rc = recv_exact_buf(ctx, ctx->fd0, &rhdr, sizeof(rhdr), 0, &err);
    if (rc != EP4_OK) {
        if (out_errno) *out_errno = err;
        return rc;
    }
    if (rhdr.magic[0] != EP4_MAGIC_0 || rhdr.magic[1] != EP4_MAGIC_1 ||
        rhdr.magic[2] != EP4_MAGIC_2 || rhdr.magic[3] != EP4_MAGIC_3 ||
        rhdr.version != EP4_VERSION || rhdr.msg_type != EP4_MSG_PONG ||
        rhdr.seq_id != seq_id || rhdr.m_tokens != m_tokens || rhdr.dim != dim) {
        if (out_errno) *out_errno = EPROTO;
        return EP4_ERR_PROTO;
    }

    int rx_dual = (rhdr.flags & EP4_FLAG_DUAL_RAIL) ? 1 : 0;
    if (!rx_dual) {
        struct iovec iov[2];
        iov[0].iov_base = (void *)(uintptr_t)rx_i8_ptr;
        iov[0].iov_len = n_x;
        iov[1].iov_base = (void *)(uintptr_t)rx_sc_ptr;
        iov[1].iov_len = n_sc;
        rc = recvv_exact_adaptive(ctx, ctx->fd0, iov, 2, 1, &err);
    } else {
        uint64_t dr0 = 0, dr1 = 0;
        rc = run_dual_rail_recv(ctx, seq_id, (uint8_t *)(uintptr_t)rx_i8_ptr, n_x, &dr0, &dr1, &err);
        if (rc == EP4_OK) rc = recv_exact_buf(ctx, ctx->fd0, (void *)(uintptr_t)rx_sc_ptr, n_sc, 1, &err);
    }
    if (out_errno) *out_errno = err;
    return rc;
}

int ep4_c_send_pong(
    Ep4CContext *ctx,
    uint32_t seq_id,
    uint32_t m_tokens,
    uint32_t dim,
    uint16_t topk,
    uint64_t y_i8_ptr,
    uint64_t y_sc_ptr,
    int *out_errno
) {
    uint32_t n_x = m_tokens * dim;
    uint32_t n_sc = m_tokens * 4u;
    int tx_dual = (ctx->fd1 >= 0 && ctx->has_rail1_thread && n_x >= ctx->dual_rail_threshold);
    uint16_t flags = (uint16_t)(EP4_FLAG_HAS_PAYLOAD | (tx_dual ? EP4_FLAG_DUAL_RAIL : 0u));

    Ep4Hdr hdr;
    fill_ep4_hdr(&hdr, EP4_MSG_PONG, flags, seq_id, 0, m_tokens, dim, topk, 0.0f);

    int err = 0;
    int rc = EP4_OK;
    if (!tx_dual) {
        struct iovec iov[3];
        iov[0].iov_base = &hdr;
        iov[0].iov_len = sizeof(hdr);
        iov[1].iov_base = (void *)(uintptr_t)y_i8_ptr;
        iov[1].iov_len = n_x;
        iov[2].iov_base = (void *)(uintptr_t)y_sc_ptr;
        iov[2].iov_len = n_sc;
        rc = sendv_all(ctx->fd0, iov, 3, &err);
    } else {
        uint64_t r0 = 0, r1 = 0;
        rc = send_exact_buf(ctx->fd0, &hdr, sizeof(hdr), &err);
        if (rc == EP4_OK) rc = run_dual_rail_send(ctx, seq_id, (const uint8_t *)(uintptr_t)y_i8_ptr, n_x, &r0, &r1, &err);
        if (rc == EP4_OK) rc = send_exact_buf(ctx->fd0, (const void *)(uintptr_t)y_sc_ptr, n_sc, &err);
    }
    if (out_errno) *out_errno = err;
    return rc;
}

// ---------------------------------------------------------------------------
// Lifecycle: ep4_c_create / ep4_c_destroy
// ---------------------------------------------------------------------------

Ep4CContext *ep4_c_create(
    int role,
    int fd0,
    int fd1,
    uint32_t dual_rail_threshold,
    uint32_t busy_spin_us,
    uint64_t fn_cuda_set_device,
    uint64_t fn_cuda_event_query,
    uint64_t fn_cuda_event_sync,
    uint64_t fn_cuda_event_record,
    uint64_t fn_cuda_memcpy_async
) {
    if (fd0 < 0) return NULL;
    Ep4CContext *ctx = (Ep4CContext *)calloc(1, sizeof(Ep4CContext));
    if (!ctx) return NULL;

    ctx->role = role;
    ctx->fd0 = fd0;
    ctx->fd1 = fd1;
    ctx->dual_rail_threshold = dual_rail_threshold;
    ctx->busy_spin_us = busy_spin_us;
    ctx->closing = 0;
    ctx->tx_free = 1;
    ctx->rail1_state = SLOT_IDLE;
    ctx->coord_state = SLOT_IDLE;

    ctx->cuda.cudaSetDevice = (fn_cuda_set_device_t)(uintptr_t)fn_cuda_set_device;
    ctx->cuda.cudaEventQuery = (fn_cuda_event_query_t)(uintptr_t)fn_cuda_event_query;
    ctx->cuda.cudaEventSynchronize = (fn_cuda_event_sync_t)(uintptr_t)fn_cuda_event_sync;
    ctx->cuda.cudaEventRecord = (fn_cuda_event_record_t)(uintptr_t)fn_cuda_event_record;
    ctx->cuda.cudaMemcpyAsync = (fn_cuda_memcpy_async_t)(uintptr_t)fn_cuda_memcpy_async;

    ep4_c_configure_socket(fd0, 4 * 1024 * 1024, 4 * 1024 * 1024, 50);
    if (fd1 >= 0) {
        ep4_c_configure_socket(fd1, 4 * 1024 * 1024, 4 * 1024 * 1024, 50);
        if (pthread_create(&ctx->rail1_thread, NULL, rail1_thread_main, ctx) == 0) {
            ctx->has_rail1_thread = 1;
        } else {
            free(ctx);
            return NULL;
        }
    }

    if (role == EP4_ROLE_COORDINATOR) {
        if (pthread_create(&ctx->coord_thread, NULL, coord_thread_main, ctx) == 0) {
            ctx->has_coord_thread = 1;
        } else {
            if (ctx->has_rail1_thread) {
                __atomic_store_n(&ctx->rail1_state, SLOT_STOP, __ATOMIC_RELEASE);
                futex_wake_all(&ctx->rail1_state);
                pthread_join(ctx->rail1_thread, NULL);
            }
            free(ctx);
            return NULL;
        }
    }

    return ctx;
}

void ep4_c_destroy(Ep4CContext *ctx) {
    if (!ctx) return;
    __atomic_store_n(&ctx->closing, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&ctx->tx_free, 1u, __ATOMIC_RELEASE);
    futex_wake_all(&ctx->tx_free);

    if (ctx->has_coord_thread) {
        __atomic_store_n(&ctx->coord_state, SLOT_STOP, __ATOMIC_RELEASE);
        futex_wake_all(&ctx->coord_state);
        pthread_join(ctx->coord_thread, NULL);
        ctx->has_coord_thread = 0;
    }
    if (ctx->has_rail1_thread) {
        __atomic_store_n(&ctx->rail1_state, SLOT_STOP, __ATOMIC_RELEASE);
        futex_wake_all(&ctx->rail1_state);
        pthread_join(ctx->rail1_thread, NULL);
        ctx->has_rail1_thread = 0;
    }
    free(ctx);
}
