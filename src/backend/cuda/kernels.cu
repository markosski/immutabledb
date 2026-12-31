typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

// CompareOp discriminants matching Rust `CompareOp`:
// 0=Eq, 1=Ne, 2=Lt, 3=LtEq, 4=Gt, 5=GtEq, 6=Between
__device__ __forceinline__ bool eval_int_op(uint64_t v, int op, uint64_t target, uint64_t high) {
    switch (op) {
        case 0: return v == target;
        case 1: return v != target;
        case 2: return v < target;
        case 3: return v <= target;
        case 4: return v > target;
        case 5: return v >= target;
        case 6: return (v >= target) && (v <= high);
        default: return false;
    }
}

__device__ __forceinline__ unsigned long long warp_reduce_sum(unsigned long long val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void block_reduce_atomic_add(unsigned long long val, unsigned long long* out_sum) {
    __shared__ unsigned long long shared[32];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        shared[warp_id] = val;
    }
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    if (warp_id == 0) {
        unsigned long long block_sum = (lane < num_warps) ? shared[lane] : 0ULL;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0 && block_sum != 0ULL) {
            atomicAdd(out_sum, block_sum);
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Bitmap bitwise operations (1 thread per 64-bit word)
// ---------------------------------------------------------------------------

extern "C" __global__ void bitmap_and(
    const uint64_t* __restrict__ a,
    const uint64_t* __restrict__ b,
    uint64_t* __restrict__ out,
    size_t n_words
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t w = idx; w < n_words; w += stride) {
        out[w] = a[w] & b[w];
    }
}

extern "C" __global__ void bitmap_or(
    const uint64_t* __restrict__ a,
    const uint64_t* __restrict__ b,
    uint64_t* __restrict__ out,
    size_t n_words
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t w = idx; w < n_words; w += stride) {
        out[w] = a[w] | b[w];
    }
}

extern "C" __global__ void bitmap_and_not(
    const uint64_t* __restrict__ a,
    const uint64_t* __restrict__ b,
    uint64_t* __restrict__ out,
    size_t n_words
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t w = idx; w < n_words; w += stride) {
        out[w] = a[w] & ~b[w];
    }
}

extern "C" __global__ void bitmap_not(
    const uint64_t* __restrict__ a,
    uint64_t* __restrict__ out,
    size_t n_words,
    uint64_t tail_mask
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t w = idx; w < n_words; w += stride) {
        uint64_t v = ~a[w];
        if (w + 1 == n_words) {
            v &= tail_mask;
        }
        out[w] = v;
    }
}

extern "C" __global__ void bitmap_popcount(
    const uint64_t* __restrict__ a,
    unsigned long long* __restrict__ out_sum,
    size_t n_words
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long local = 0ULL;
    for (size_t w = idx; w < n_words; w += stride) {
        local += (unsigned long long)__popcll(a[w]);
    }
    block_reduce_atomic_add(local, out_sum);
}

extern "C" __global__ void bitmap_and2_popcount(
    const uint64_t* __restrict__ a,
    const uint64_t* __restrict__ b,
    unsigned long long* __restrict__ out_sum,
    size_t n_words
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long local = 0ULL;
    for (size_t w = idx; w < n_words; w += stride) {
        local += (unsigned long long)__popcll(a[w] & b[w]);
    }
    block_reduce_atomic_add(local, out_sum);
}

extern "C" __global__ void bitmap_and3_popcount(
    const uint64_t* __restrict__ a,
    const uint64_t* __restrict__ b,
    const uint64_t* __restrict__ c,
    unsigned long long* __restrict__ out_sum,
    size_t n_words
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long local = 0ULL;
    for (size_t w = idx; w < n_words; w += stride) {
        local += (unsigned long long)__popcll(a[w] & b[w] & c[w]);
    }
    block_reduce_atomic_add(local, out_sum);
}

// ---------------------------------------------------------------------------
// 2. Coalesced raw predicate -> packed bitmap using __ballot_sync
//    1 thread per row; each warp emits one uint32_t (half of a u64 word).
// ---------------------------------------------------------------------------

extern "C" __global__ void eval_u8_to_bitmap(
    const uint8_t* __restrict__ col,
    int op,
    uint64_t target,
    uint64_t high,
    uint32_t* __restrict__ out_u32,
    size_t num_rows
) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t warp_id = row >> 5;
    size_t num_warps = (num_rows + 31) >> 5;
    if (warp_id >= num_warps) return;

    bool match = (row < num_rows) && eval_int_op((uint64_t)col[row], op, target, high);
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, match);
    if ((threadIdx.x & 31) == 0) {
        out_u32[warp_id] = mask;
    }
}

extern "C" __global__ void eval_u32_to_bitmap(
    const uint32_t* __restrict__ col,
    int op,
    uint64_t target,
    uint64_t high,
    uint32_t* __restrict__ out_u32,
    size_t num_rows
) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t warp_id = row >> 5;
    size_t num_warps = (num_rows + 31) >> 5;
    if (warp_id >= num_warps) return;

    bool match = (row < num_rows) && eval_int_op((uint64_t)col[row], op, target, high);
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, match);
    if ((threadIdx.x & 31) == 0) {
        out_u32[warp_id] = mask;
    }
}

// ---------------------------------------------------------------------------
// 3. Fused raw column scans (1 thread per row, warp-coalesced)
//    Optionally persist evaluated predicate bitmaps in the same pass!
// ---------------------------------------------------------------------------

extern "C" __global__ void fused_scan_u8_bool2_count(
    const uint8_t* __restrict__ u8_col,
    int u8_op,
    uint64_t u8_target,
    uint64_t u8_high,
    const uint64_t* __restrict__ bool1_bm,
    int bool1_want,
    const uint64_t* __restrict__ bool2_bm,
    int bool2_want,
    uint32_t* __restrict__ persist_u8_u32, // nullable
    unsigned long long* __restrict__ out_count,
    size_t num_rows
) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t warp_id = row >> 5;
    size_t num_warps = (num_rows + 31) >> 5;

    bool u8_match = false;
    bool all_match = false;
    if (row < num_rows) {
        u8_match = eval_int_op((uint64_t)u8_col[row], u8_op, u8_target, u8_high);
        bool b1 = ((bool1_bm[row >> 6] >> (row & 63)) & 1ULL) == (uint64_t)bool1_want;
        bool b2 = ((bool2_bm[row >> 6] >> (row & 63)) & 1ULL) == (uint64_t)bool2_want;
        all_match = u8_match && b1 && b2;
    }

    if (persist_u8_u32 != nullptr && warp_id < num_warps) {
        uint32_t pmask = __ballot_sync(0xFFFFFFFFu, u8_match);
        if ((threadIdx.x & 31) == 0) {
            persist_u8_u32[warp_id] = pmask;
        }
    }

    unsigned long long local = all_match ? 1ULL : 0ULL;
    block_reduce_atomic_add(local, out_count);
}

extern "C" __global__ void fused_scan_u8_bool2_sum_u32(
    const uint8_t* __restrict__ u8_col,
    int u8_op,
    uint64_t u8_target,
    uint64_t u8_high,
    const uint64_t* __restrict__ bool1_bm,
    int bool1_want,
    const uint64_t* __restrict__ bool2_bm,
    int bool2_want,
    const uint32_t* __restrict__ sum_col,
    uint32_t* __restrict__ persist_u8_u32, // nullable
    unsigned long long* __restrict__ out_sum,
    size_t num_rows
) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t warp_id = row >> 5;
    size_t num_warps = (num_rows + 31) >> 5;

    bool u8_match = false;
    unsigned long long local = 0ULL;
    if (row < num_rows) {
        u8_match = eval_int_op((uint64_t)u8_col[row], u8_op, u8_target, u8_high);
        bool b1 = ((bool1_bm[row >> 6] >> (row & 63)) & 1ULL) == (uint64_t)bool1_want;
        bool b2 = ((bool2_bm[row >> 6] >> (row & 63)) & 1ULL) == (uint64_t)bool2_want;
        if (u8_match && b1 && b2) {
            local = (unsigned long long)sum_col[row];
        }
    }

    if (persist_u8_u32 != nullptr && warp_id < num_warps) {
        uint32_t pmask = __ballot_sync(0xFFFFFFFFu, u8_match);
        if ((threadIdx.x & 31) == 0) {
            persist_u8_u32[warp_id] = pmask;
        }
    }

    block_reduce_atomic_add(local, out_sum);
}

// ---------------------------------------------------------------------------
// 4. Masked raw SUM (1 thread per row, coalesced)
// ---------------------------------------------------------------------------

extern "C" __global__ void masked_sum_u32(
    const uint32_t* __restrict__ col,
    const uint64_t* __restrict__ mask,
    unsigned long long* __restrict__ out_sum,
    size_t num_rows
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long local = 0ULL;
    for (size_t r = idx; r < num_rows; r += stride) {
        if ((mask[r >> 6] >> (r & 63)) & 1ULL) {
            local += (unsigned long long)col[r];
        }
    }
    block_reduce_atomic_add(local, out_sum);
}

extern "C" __global__ void masked_sum_u8(
    const uint8_t* __restrict__ col,
    const uint64_t* __restrict__ mask,
    unsigned long long* __restrict__ out_sum,
    size_t num_rows
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long local = 0ULL;
    for (size_t r = idx; r < num_rows; r += stride) {
        if ((mask[r >> 6] >> (r & 63)) & 1ULL) {
            local += (unsigned long long)col[r];
        }
    }
    block_reduce_atomic_add(local, out_sum);
}

// ---------------------------------------------------------------------------
// 5. Bit-Sliced Index (BSI) kernels (flat [bit_width * n_words] layout)
// ---------------------------------------------------------------------------

extern "C" __global__ void bsi_gte(
    const uint64_t* __restrict__ slices_flat,
    int bit_width,
    int low_bit,
    uint64_t threshold,
    uint64_t* __restrict__ out,
    size_t n_words,
    uint64_t tail_mask
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t w = idx; w < n_words; w += stride) {
        uint64_t gt = 0ULL;
        uint64_t eq = ~0ULL;
        for (int k = bit_width - 1; k >= low_bit; --k) {
            uint64_t b = slices_flat[(size_t)k * n_words + w];
            if ((threshold >> k) & 1ULL) {
                eq &= b;
            } else {
                gt |= (eq & b);
                eq &= ~b;
            }
        }
        uint64_t res = gt | eq;
        if (w + 1 == n_words) {
            res &= tail_mask;
        }
        out[w] = res;
    }
}

extern "C" __global__ void bsi_eq(
    const uint64_t* __restrict__ slices_flat,
    int bit_width,
    uint64_t value,
    uint64_t* __restrict__ out,
    size_t n_words,
    uint64_t tail_mask
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t w = idx; w < n_words; w += stride) {
        uint64_t eq = ~0ULL;
        for (int k = bit_width - 1; k >= 0; --k) {
            uint64_t b = slices_flat[(size_t)k * n_words + w];
            if ((value >> k) & 1ULL) {
                eq &= b;
            } else {
                eq &= ~b;
            }
        }
        if (w + 1 == n_words) {
            eq &= tail_mask;
        }
        out[w] = eq;
    }
}

extern "C" __global__ void bsi_sum_masked(
    const uint64_t* __restrict__ slices_flat,
    int bit_width,
    const uint64_t* __restrict__ mask,
    unsigned long long* __restrict__ out_sum,
    size_t n_words
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long local = 0ULL;
    for (size_t w = idx; w < n_words; w += stride) {
        uint64_t m = mask[w];
        if (m == 0ULL) continue;
        for (int k = 0; k < bit_width; ++k) {
            uint64_t b = slices_flat[(size_t)k * n_words + w];
            local += ((unsigned long long)__popcll(m & b)) << k;
        }
    }
    block_reduce_atomic_add(local, out_sum);
}


// ---------------------------------------------------------------------------
// 6. TPC-H Q6 & Q1 kernels (cross-column arithmetic & low-cardinality GROUP BY)
// ---------------------------------------------------------------------------

extern "C" __global__ void fused_tpch_q6(
    const unsigned short* __restrict__ shipdate,
    const uint8_t* __restrict__ discount,
    const uint8_t* __restrict__ quantity,
    const uint32_t* __restrict__ extendedprice,
    unsigned short date_lo,
    unsigned short date_hi_excl,
    uint8_t disc_lo,
    uint8_t disc_hi,
    uint8_t qty_hi_excl,
    unsigned long long* __restrict__ out_revenue,
    size_t num_rows
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long local = 0ULL;
    for (size_t r = idx; r < num_rows; r += stride) {
        unsigned short d = shipdate[r];
        uint8_t disc = discount[r];
        uint8_t qty = quantity[r];
        if (d >= date_lo && d < date_hi_excl && disc >= disc_lo && disc <= disc_hi && qty < qty_hi_excl) {
            local += (unsigned long long)extendedprice[r] * (unsigned long long)disc;
        }
    }
    block_reduce_atomic_add(local, out_revenue);
}

extern "C" __global__ void masked_sum_mul_u32_u8(
    const uint32_t* __restrict__ a,
    const uint8_t* __restrict__ b,
    const uint64_t* __restrict__ mask,
    unsigned long long* __restrict__ out_sum,
    size_t num_rows
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long local = 0ULL;
    for (size_t r = idx; r < num_rows; r += stride) {
        if ((mask[r >> 6] >> (r & 63)) & 1ULL) {
            local += (unsigned long long)a[r] * (unsigned long long)b[r];
        }
    }
    block_reduce_atomic_add(local, out_sum);
}

// 6 groups (returnflag 0..2 * 2 + linestatus 0..1) x 6 u64 accumulators = 36 u64s
// Layout per group g: [count, sum_qty, sum_base, sum_disc_price, sum_charge, sum_disc_pct]
extern "C" __global__ void fused_tpch_q1(
    const unsigned short* __restrict__ shipdate,
    const uint8_t* __restrict__ quantity,
    const uint32_t* __restrict__ extendedprice,
    const uint8_t* __restrict__ discount,
    const uint8_t* __restrict__ tax,
    const uint8_t* __restrict__ returnflag,
    const uint8_t* __restrict__ linestatus,
    unsigned short max_shipdate,
    unsigned long long* __restrict__ out_groups,
    size_t num_rows
) {
    __shared__ unsigned long long s_acc[36];
    if (threadIdx.x < 36) {
        s_acc[threadIdx.x] = 0ULL;
    }
    __syncthreads();

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t r = idx; r < num_rows; r += stride) {
        if (shipdate[r] <= max_shipdate) {
            int g = (int)returnflag[r] * 2 + (int)linestatus[r];
            unsigned long long qty = (unsigned long long)quantity[r];
            unsigned long long price = (unsigned long long)extendedprice[r];
            unsigned long long disc = (unsigned long long)discount[r];
            unsigned long long tx = (unsigned long long)tax[r];
            unsigned long long disc_price = price * (100ULL - disc);
            unsigned long long charge = disc_price * (100ULL + tx);

            int base = g * 6;
            atomicAdd(&s_acc[base + 0], 1ULL);
            atomicAdd(&s_acc[base + 1], qty);
            atomicAdd(&s_acc[base + 2], price);
            atomicAdd(&s_acc[base + 3], disc_price);
            atomicAdd(&s_acc[base + 4], charge);
            atomicAdd(&s_acc[base + 5], disc);
        }
    }
    __syncthreads();

    if (threadIdx.x < 36 && s_acc[threadIdx.x] != 0ULL) {
        atomicAdd(&out_groups[threadIdx.x], s_acc[threadIdx.x]);
    }
}

extern "C" __global__ void masked_tpch_q1(
    const uint64_t* __restrict__ mask,
    const uint8_t* __restrict__ quantity,
    const uint32_t* __restrict__ extendedprice,
    const uint8_t* __restrict__ discount,
    const uint8_t* __restrict__ tax,
    const uint8_t* __restrict__ returnflag,
    const uint8_t* __restrict__ linestatus,
    unsigned long long* __restrict__ out_groups,
    size_t num_rows
) {
    __shared__ unsigned long long s_acc[36];
    if (threadIdx.x < 36) {
        s_acc[threadIdx.x] = 0ULL;
    }
    __syncthreads();

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t r = idx; r < num_rows; r += stride) {
        if ((mask[r >> 6] >> (r & 63)) & 1ULL) {
            int g = (int)returnflag[r] * 2 + (int)linestatus[r];
            unsigned long long qty = (unsigned long long)quantity[r];
            unsigned long long price = (unsigned long long)extendedprice[r];
            unsigned long long disc = (unsigned long long)discount[r];
            unsigned long long tx = (unsigned long long)tax[r];
            unsigned long long disc_price = price * (100ULL - disc);
            unsigned long long charge = disc_price * (100ULL + tx);

            int base = g * 6;
            atomicAdd(&s_acc[base + 0], 1ULL);
            atomicAdd(&s_acc[base + 1], qty);
            atomicAdd(&s_acc[base + 2], price);
            atomicAdd(&s_acc[base + 3], disc_price);
            atomicAdd(&s_acc[base + 4], charge);
            atomicAdd(&s_acc[base + 5], disc);
        }
    }
    __syncthreads();

    if (threadIdx.x < 36 && s_acc[threadIdx.x] != 0ULL) {
        atomicAdd(&out_groups[threadIdx.x], s_acc[threadIdx.x]);
    }
}
