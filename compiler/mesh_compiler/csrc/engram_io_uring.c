// SPDX-License-Identifier: Apache-2.0
// Raw Linux io_uring batch reader for DeepSeek-V4.1-Flash NVMe Engram offload.
// Zero external liburing dependency; uses io_uring_setup / io_uring_enter syscalls directly.

#define _GNU_SOURCE
#include <errno.h>
#include <linux/io_uring.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif

typedef struct EngramIoReadReq {
    int32_t fd;
    uint32_t nbytes;
    uint64_t offset;
    uint64_t dst_ptr;
} EngramIoReadReq;

typedef struct EngramIoUring {
    int ring_fd;
    uint32_t sq_entries;
    uint32_t cq_entries;
    int single_mmap;

    void *sq_ring_ptr;
    size_t sq_ring_sz;
    void *cq_ring_ptr;
    size_t cq_ring_sz;
    struct io_uring_sqe *sqes;
    size_t sqes_sz;

    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_ring_mask;
    uint32_t *sq_ring_entries;
    uint32_t *sq_flags;
    uint32_t *sq_array;

    uint32_t *cq_head;
    uint32_t *cq_tail;
    uint32_t *cq_ring_mask;
    uint32_t *cq_ring_entries;
    struct io_uring_cqe *cqes;
} EngramIoUring;

static long sys_io_uring_setup(uint32_t entries, struct io_uring_params *p) {
    return syscall(__NR_io_uring_setup, entries, p);
}

static long sys_io_uring_enter(
    int fd,
    uint32_t to_submit,
    uint32_t min_complete,
    uint32_t flags
) {
    return syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

int engram_io_uring_create(uint32_t queue_depth, void **out_handle, int *out_errno) {
    if (out_handle == NULL) {
        if (out_errno != NULL) *out_errno = EINVAL;
        return -EINVAL;
    }
    *out_handle = NULL;
    if (out_errno != NULL) *out_errno = 0;

    if (queue_depth == 0 || queue_depth > 32768u) {
        if (out_errno != NULL) *out_errno = EINVAL;
        return -EINVAL;
    }

    struct io_uring_params params;
    memset(&params, 0, sizeof(params));

    long fd = sys_io_uring_setup(queue_depth, &params);
    if (fd < 0) {
        int err = errno;
        if (out_errno != NULL) *out_errno = err;
        return -err;
    }

    EngramIoUring *h = (EngramIoUring *)calloc(1, sizeof(EngramIoUring));
    if (h == NULL) {
        close((int)fd);
        if (out_errno != NULL) *out_errno = ENOMEM;
        return -ENOMEM;
    }

    h->ring_fd = (int)fd;
    h->sq_entries = params.sq_entries;
    h->cq_entries = params.cq_entries;
    h->single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) ? 1 : 0;

    size_t sq_sz = (size_t)params.sq_off.array + (size_t)params.sq_entries * sizeof(uint32_t);
    size_t cq_sz = (size_t)params.cq_off.cqes + (size_t)params.cq_entries * sizeof(struct io_uring_cqe);
    if (h->single_mmap && cq_sz > sq_sz) {
        sq_sz = cq_sz;
    }

    void *sq_ptr = mmap(
        NULL,
        sq_sz,
        PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_POPULATE,
        h->ring_fd,
        IORING_OFF_SQ_RING
    );
    if (sq_ptr == MAP_FAILED) {
        int err = errno;
        close(h->ring_fd);
        free(h);
        if (out_errno != NULL) *out_errno = err;
        return -err;
    }
    h->sq_ring_ptr = sq_ptr;
    h->sq_ring_sz = sq_sz;

    if (h->single_mmap) {
        h->cq_ring_ptr = sq_ptr;
        h->cq_ring_sz = sq_sz;
    } else {
        void *cq_ptr = mmap(
            NULL,
            cq_sz,
            PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE,
            h->ring_fd,
            IORING_OFF_CQ_RING
        );
        if (cq_ptr == MAP_FAILED) {
            int err = errno;
            munmap(h->sq_ring_ptr, h->sq_ring_sz);
            close(h->ring_fd);
            free(h);
            if (out_errno != NULL) *out_errno = err;
            return -err;
        }
        h->cq_ring_ptr = cq_ptr;
        h->cq_ring_sz = cq_sz;
    }

    size_t sqes_sz = (size_t)params.sq_entries * sizeof(struct io_uring_sqe);
    void *sqes_ptr = mmap(
        NULL,
        sqes_sz,
        PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_POPULATE,
        h->ring_fd,
        IORING_OFF_SQES
    );
    if (sqes_ptr == MAP_FAILED) {
        int err = errno;
        if (!h->single_mmap) {
            munmap(h->cq_ring_ptr, h->cq_ring_sz);
        }
        munmap(h->sq_ring_ptr, h->sq_ring_sz);
        close(h->ring_fd);
        free(h);
        if (out_errno != NULL) *out_errno = err;
        return -err;
    }
    h->sqes = (struct io_uring_sqe *)sqes_ptr;
    h->sqes_sz = sqes_sz;

    uint8_t *sq_base = (uint8_t *)h->sq_ring_ptr;
    uint8_t *cq_base = (uint8_t *)h->cq_ring_ptr;

    h->sq_head = (uint32_t *)(sq_base + params.sq_off.head);
    h->sq_tail = (uint32_t *)(sq_base + params.sq_off.tail);
    h->sq_ring_mask = (uint32_t *)(sq_base + params.sq_off.ring_mask);
    h->sq_ring_entries = (uint32_t *)(sq_base + params.sq_off.ring_entries);
    h->sq_flags = (uint32_t *)(sq_base + params.sq_off.flags);
    h->sq_array = (uint32_t *)(sq_base + params.sq_off.array);

    h->cq_head = (uint32_t *)(cq_base + params.cq_off.head);
    h->cq_tail = (uint32_t *)(cq_base + params.cq_off.tail);
    h->cq_ring_mask = (uint32_t *)(cq_base + params.cq_off.ring_mask);
    h->cq_ring_entries = (uint32_t *)(cq_base + params.cq_off.ring_entries);
    h->cqes = (struct io_uring_cqe *)(cq_base + params.cq_off.cqes);

    *out_handle = (void *)h;
    return 0;
}

void engram_io_uring_destroy(void *handle) {
    if (handle == NULL) {
        return;
    }
    EngramIoUring *h = (EngramIoUring *)handle;
    if (h->sqes != NULL) {
        munmap(h->sqes, h->sqes_sz);
    }
    if (!h->single_mmap && h->cq_ring_ptr != NULL) {
        munmap(h->cq_ring_ptr, h->cq_ring_sz);
    }
    if (h->sq_ring_ptr != NULL) {
        munmap(h->sq_ring_ptr, h->sq_ring_sz);
    }
    if (h->ring_fd >= 0) {
        close(h->ring_fd);
    }
    free(h);
}

int engram_io_uring_probe_info(
    void *handle,
    uint32_t *out_sq_entries,
    uint32_t *out_cq_entries
) {
    if (handle == NULL) {
        return -EINVAL;
    }
    EngramIoUring *h = (EngramIoUring *)handle;
    if (out_sq_entries != NULL) *out_sq_entries = h->sq_entries;
    if (out_cq_entries != NULL) *out_cq_entries = h->cq_entries;
    return 0;
}

static int submit_and_reap_single_read(
    EngramIoUring *h,
    int32_t fd,
    uint64_t offset,
    uint32_t nbytes,
    uint64_t dst_ptr,
    int *out_errno,
    int32_t *out_cqe_res
) {
    uint64_t done = 0;
    const uint32_t sq_mask = *h->sq_ring_mask;
    const uint32_t cq_mask = *h->cq_ring_mask;

    while (done < (uint64_t)nbytes) {
        uint32_t tail = *h->sq_tail;
        uint32_t idx = tail & sq_mask;
        struct io_uring_sqe *sqe = &h->sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ;
        sqe->fd = fd;
        sqe->off = offset + done;
        sqe->addr = dst_ptr + done;
        sqe->len = (uint32_t)((uint64_t)nbytes - done);
        sqe->user_data = 0;
        h->sq_array[idx] = idx;
        __atomic_store_n(h->sq_tail, tail + 1u, __ATOMIC_RELEASE);

        uint32_t submitted = 0;
        uint32_t completed = 0;
        int32_t res = 0;
        while (completed < 1u) {
            uint32_t to_submit = 1u - submitted;
            long rc = sys_io_uring_enter(h->ring_fd, to_submit, 1u, IORING_ENTER_GETEVENTS);
            if (rc < 0) {
                if (errno == EINTR) {
                    continue;
                }
                int err = errno;
                if (out_errno != NULL) *out_errno = err;
                if (out_cqe_res != NULL) *out_cqe_res = -err;
                return -err;
            }
            submitted += (uint32_t)rc;

            uint32_t cq_head = *h->cq_head;
            uint32_t cq_tail = __atomic_load_n(h->cq_tail, __ATOMIC_ACQUIRE);
            while (cq_head != cq_tail) {
                struct io_uring_cqe *cqe = &h->cqes[cq_head & cq_mask];
                res = cqe->res;
                cq_head++;
                completed++;
            }
            __atomic_store_n(h->cq_head, cq_head, __ATOMIC_RELEASE);
        }

        if (res < 0) {
            if (out_errno != NULL) *out_errno = -res;
            if (out_cqe_res != NULL) *out_cqe_res = res;
            return res;
        }
        if (res == 0) {
            if (out_errno != NULL) *out_errno = EIO;
            if (out_cqe_res != NULL) *out_cqe_res = (int32_t)done;
            return -EIO;
        }
        done += (uint64_t)res;
    }
    return 0;
}

int engram_io_uring_read_batch(
    void *handle,
    const EngramIoReadReq *reqs,
    uint32_t count,
    int *out_errno,
    uint32_t *out_failed_idx,
    int32_t *out_cqe_res
) {
    if (out_errno != NULL) *out_errno = 0;
    if (out_failed_idx != NULL) *out_failed_idx = 0;
    if (out_cqe_res != NULL) *out_cqe_res = 0;

    if (handle == NULL) {
        if (out_errno != NULL) *out_errno = EINVAL;
        return -EINVAL;
    }
    if (count == 0) {
        return 0;
    }
    if (reqs == NULL) {
        if (out_errno != NULL) *out_errno = EINVAL;
        return -EINVAL;
    }

    EngramIoUring *h = (EngramIoUring *)handle;
    const uint32_t sq_mask = *h->sq_ring_mask;
    const uint32_t cq_mask = *h->cq_ring_mask;
    const uint32_t max_chunk = h->sq_entries;

    uint32_t base = 0;
    while (base < count) {
        uint32_t chunk_n = count - base;
        if (chunk_n > max_chunk) {
            chunk_n = max_chunk;
        }

        uint32_t tail = *h->sq_tail;
        for (uint32_t i = 0; i < chunk_n; ++i) {
            const EngramIoReadReq *r = &reqs[base + i];
            uint32_t idx = tail & sq_mask;
            struct io_uring_sqe *sqe = &h->sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_READ;
            sqe->fd = r->fd;
            sqe->off = r->offset;
            sqe->addr = r->dst_ptr;
            sqe->len = r->nbytes;
            sqe->user_data = (uint64_t)(base + i);
            h->sq_array[idx] = idx;
            tail++;
        }
        __atomic_store_n(h->sq_tail, tail, __ATOMIC_RELEASE);

        uint32_t submitted = 0;
        uint32_t completed = 0;
        int first_err = 0;
        uint32_t first_err_idx = 0;
        int32_t first_err_res = 0;

        /* Track short reads within this chunk for exact completion after reaping. */
        uint32_t short_count = 0;
        uint32_t short_indices_stack[64];
        uint32_t short_done_stack[64];
        uint32_t *short_indices = short_indices_stack;
        uint32_t *short_done = short_done_stack;
        uint32_t short_cap = 64;

        while (completed < chunk_n) {
            uint32_t to_submit = chunk_n - submitted;
            uint32_t min_complete = chunk_n - completed;
            long rc = sys_io_uring_enter(
                h->ring_fd,
                to_submit,
                min_complete,
                IORING_ENTER_GETEVENTS
            );
            if (rc < 0) {
                if (errno == EINTR) {
                    continue;
                }
                int err = errno;
                if (err == EBUSY) {
                    /* Drain any ready completions before retrying submission. */
                    uint32_t cq_head = *h->cq_head;
                    uint32_t cq_tail = __atomic_load_n(h->cq_tail, __ATOMIC_ACQUIRE);
                    if (cq_head != cq_tail) {
                        while (cq_head != cq_tail) {
                            struct io_uring_cqe *cqe = &h->cqes[cq_head & cq_mask];
                            uint32_t ridx = (uint32_t)cqe->user_data;
                            int32_t cres = cqe->res;
                            cq_head++;
                            completed++;
                            if (cres < 0 && first_err == 0) {
                                first_err = -cres;
                                first_err_idx = ridx;
                                first_err_res = cres;
                            } else if (cres >= 0 && (uint32_t)cres < reqs[ridx].nbytes) {
                                if (cres == 0) {
                                    if (first_err == 0) {
                                        first_err = EIO;
                                        first_err_idx = ridx;
                                        first_err_res = 0;
                                    }
                                } else {
                                    if (short_count == short_cap) {
                                        uint32_t new_cap = short_cap * 2u;
                                        uint32_t *ni = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
                                        uint32_t *nd = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
                                        if (ni == NULL || nd == NULL) {
                                            free(ni);
                                            free(nd);
                                            if (first_err == 0) {
                                                first_err = ENOMEM;
                                                first_err_idx = ridx;
                                                first_err_res = -ENOMEM;
                                            }
                                        } else {
                                            memcpy(ni, short_indices, short_count * sizeof(uint32_t));
                                            memcpy(nd, short_done, short_count * sizeof(uint32_t));
                                            if (short_indices != short_indices_stack) {
                                                free(short_indices);
                                                free(short_done);
                                            }
                                            short_indices = ni;
                                            short_done = nd;
                                            short_cap = new_cap;
                                        }
                                    }
                                    if (short_count < short_cap) {
                                        short_indices[short_count] = ridx;
                                        short_done[short_count] = (uint32_t)cres;
                                        short_count++;
                                    }
                                }
                            }
                        }
                        __atomic_store_n(h->cq_head, cq_head, __ATOMIC_RELEASE);
                        continue;
                    }
                }
                if (short_indices != short_indices_stack) {
                    free(short_indices);
                    free(short_done);
                }
                if (out_errno != NULL) *out_errno = err;
                if (out_failed_idx != NULL) *out_failed_idx = base;
                if (out_cqe_res != NULL) *out_cqe_res = -err;
                return -err;
            }
            submitted += (uint32_t)rc;

            uint32_t cq_head = *h->cq_head;
            uint32_t cq_tail = __atomic_load_n(h->cq_tail, __ATOMIC_ACQUIRE);
            while (cq_head != cq_tail) {
                struct io_uring_cqe *cqe = &h->cqes[cq_head & cq_mask];
                uint32_t ridx = (uint32_t)cqe->user_data;
                int32_t cres = cqe->res;
                cq_head++;
                completed++;
                if (cres < 0) {
                    if (first_err == 0) {
                        first_err = -cres;
                        first_err_idx = ridx;
                        first_err_res = cres;
                    }
                } else if ((uint32_t)cres < reqs[ridx].nbytes) {
                    if (cres == 0) {
                        if (first_err == 0) {
                            first_err = EIO;
                            first_err_idx = ridx;
                            first_err_res = 0;
                        }
                    } else {
                        if (short_count == short_cap) {
                            uint32_t new_cap = short_cap * 2u;
                            uint32_t *ni = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
                            uint32_t *nd = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
                            if (ni == NULL || nd == NULL) {
                                free(ni);
                                free(nd);
                                if (first_err == 0) {
                                    first_err = ENOMEM;
                                    first_err_idx = ridx;
                                    first_err_res = -ENOMEM;
                                }
                            } else {
                                memcpy(ni, short_indices, short_count * sizeof(uint32_t));
                                memcpy(nd, short_done, short_count * sizeof(uint32_t));
                                if (short_indices != short_indices_stack) {
                                    free(short_indices);
                                    free(short_done);
                                }
                                short_indices = ni;
                                short_done = nd;
                                short_cap = new_cap;
                            }
                        }
                        if (short_count < short_cap) {
                            short_indices[short_count] = ridx;
                            short_done[short_count] = (uint32_t)cres;
                            short_count++;
                        }
                    }
                }
            }
            __atomic_store_n(h->cq_head, cq_head, __ATOMIC_RELEASE);
        }

        if (first_err == 0 && short_count > 0) {
            for (uint32_t s = 0; s < short_count; ++s) {
                uint32_t ridx = short_indices[s];
                uint32_t got = short_done[s];
                const EngramIoReadReq *r = &reqs[ridx];
                int rerr = 0;
                int32_t rres = 0;
                int sret = submit_and_reap_single_read(
                    h,
                    r->fd,
                    r->offset + (uint64_t)got,
                    r->nbytes - got,
                    r->dst_ptr + (uint64_t)got,
                    &rerr,
                    &rres
                );
                if (sret != 0) {
                    first_err = rerr ? rerr : EIO;
                    first_err_idx = ridx;
                    first_err_res = rres;
                    break;
                }
            }
        }

        if (short_indices != short_indices_stack) {
            free(short_indices);
            free(short_done);
        }

        if (first_err != 0) {
            if (out_errno != NULL) *out_errno = first_err;
            if (out_failed_idx != NULL) *out_failed_idx = first_err_idx;
            if (out_cqe_res != NULL) *out_cqe_res = first_err_res;
            return -first_err;
        }

        base += chunk_n;
    }

    return 0;
}
