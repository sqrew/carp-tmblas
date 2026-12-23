#ifndef CARP_TMBLAS_WGPU_H
#define CARP_TMBLAS_WGPU_H

/* ============================================================================
 * carp-tmblas / tmblas_wgpu.h
 * Reusable 7-Storage-Buffer Multiscale `TMBLAS` WebGPU Buffer Suite (`<= 8` universal WebGPU limit!):
 *   `@binding(0)` `uni_buf`       (Uniform)
 *   `@binding(1)` `tlas_buf`      (`TlasInstanceGPU`, `64 B / inst`)
 *   `@binding(2)` `mlas_buf`      (`MlasNodeGPU` `128 B / node` + `MlasLocalTaylorGPU` `128 B / cell`)
 *   `@binding(3)` `blas_topo_buf` (`BlasTopoGPU`: `s1_occ + dir`)
 *   `@binding(4)` `pool_hdr_buf`  (`BrickHeaderGPU`, `32 B / slot`)
 *   `@binding(5)` `pool_cell_buf` (`BlasVoxel u32[64]`, `256 B / slot`)
 *   `@binding(6)` `cwbvh_buf`     (`Cwbvh8NodeGPU` `80 B / node` + `prim u32`)
 *   `@binding(7)` `dag_buf`       (`HashDag64` `16 B / node` + `child u32`)
 * ============================================================================ */

#include "../carp-blas/blas_wgpu.h"
#include <stdlib.h>
#include <string.h>

typedef struct TmblasGpuConfig {
    uint32_t bdim;
    uint32_t max_blas;
    uint32_t pool_cap;
    uint32_t max_insts;
    uint32_t max_mlas_nodes;
    uint32_t taylor_cells;
    uint32_t max_cwbvh_nodes;
    uint32_t max_cwbvh_prims;
    uint32_t max_dag_nodes;
    uint32_t max_dag_childs;
    uint64_t uni_alloc_bytes;
    uint64_t uni_bind_bytes;
} TmblasGpuConfig;

typedef struct TmblasGpuScene {
    WGPUContext*    ctx;
    TmblasGpuConfig cfg;
    uint64_t        blas_topo_stride;
    uint64_t        mlas_nodes_bytes;
    uint64_t        taylor_bytes;
    uint64_t        cwbvh_nodes_bytes;
    uint64_t        dag_nodes_bytes;

    WGPUBuffer      uni_buf;
    WGPUBuffer      tlas_buf;
    WGPUBuffer      mlas_buf;
    WGPUBuffer      blas_topo_buf;
    WGPUBuffer      pool_hdr_buf;
    WGPUBuffer      pool_cell_buf;
    WGPUBuffer      cwbvh_buf;
    WGPUBuffer      dag_buf;
} TmblasGpuScene;

static inline WGPUBuffer ctmblas_make_buf(WGPUDevice dev, uint64_t size, WGPUBufferUsage flags) {
    WGPUBufferDescriptor bd = { .size = (size > 0ull) ? size : 16ull, .usage = flags, .mappedAtCreation = false };
    return wgpuDeviceCreateBuffer(dev, &bd);
}

static inline int tmblas_gpu_scene_init(TmblasGpuScene* s, WGPUContext* ctx, const TmblasGpuConfig* cfg) {
    if (!s || !ctx || !ctx->device || !cfg) return 0;
    memset(s, 0, sizeof(*s));
    s->ctx = ctx;
    s->cfg = *cfg;
    if (s->cfg.bdim < 4u) s->cfg.bdim = 16u;
    s->blas_topo_stride  = cblas_wgpu_topo_stride_bytes(s->cfg.bdim);
    s->mlas_nodes_bytes  = (uint64_t)s->cfg.max_mlas_nodes * 128ull;
    s->taylor_bytes      = (uint64_t)s->cfg.taylor_cells * 128ull;
    s->cwbvh_nodes_bytes = (uint64_t)s->cfg.max_cwbvh_nodes * 80ull;
    s->dag_nodes_bytes   = (uint64_t)s->cfg.max_dag_nodes * 16ull;

    WGPUDevice dev = ctx->device;
    s->uni_buf       = ctmblas_make_buf(dev, s->cfg.uni_alloc_bytes,
                                        WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    s->tlas_buf      = ctmblas_make_buf(dev, (uint64_t)s->cfg.max_insts * 64ull,
                                        WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    s->mlas_buf      = ctmblas_make_buf(dev, s->mlas_nodes_bytes + s->taylor_bytes,
                                        WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    s->blas_topo_buf = ctmblas_make_buf(dev, (uint64_t)s->cfg.max_blas * s->blas_topo_stride,
                                        WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    s->pool_hdr_buf  = ctmblas_make_buf(dev, (uint64_t)s->cfg.pool_cap * 32ull,
                                        WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
    s->pool_cell_buf = ctmblas_make_buf(dev, (uint64_t)s->cfg.pool_cap * 256ull,
                                        WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
    s->cwbvh_buf     = ctmblas_make_buf(dev, s->cwbvh_nodes_bytes + (uint64_t)s->cfg.max_cwbvh_prims * 4ull,
                                        WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    s->dag_buf       = ctmblas_make_buf(dev, s->dag_nodes_bytes + (uint64_t)s->cfg.max_dag_childs * 4ull,
                                        WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);

    if (!s->uni_buf || !s->tlas_buf || !s->mlas_buf || !s->blas_topo_buf ||
        !s->pool_hdr_buf || !s->pool_cell_buf || !s->cwbvh_buf || !s->dag_buf) {
        return 0;
    }
    return 1;
}

static inline void tmblas_gpu_scene_release(TmblasGpuScene* s) {
    if (!s) return;
    if (s->uni_buf)       wgpuBufferRelease(s->uni_buf);
    if (s->tlas_buf)      wgpuBufferRelease(s->tlas_buf);
    if (s->mlas_buf)      wgpuBufferRelease(s->mlas_buf);
    if (s->blas_topo_buf) wgpuBufferRelease(s->blas_topo_buf);
    if (s->pool_hdr_buf)  wgpuBufferRelease(s->pool_hdr_buf);
    if (s->pool_cell_buf) wgpuBufferRelease(s->pool_cell_buf);
    if (s->cwbvh_buf)     wgpuBufferRelease(s->cwbvh_buf);
    if (s->dag_buf)       wgpuBufferRelease(s->dag_buf);
    memset(s, 0, sizeof(*s));
}

static inline void tmblas_gpu_upload_cwbvh8(
    TmblasGpuScene* s,
    const uint32_t* bvh_words, int num_nodes,
    const uint32_t* prim_words, int num_prims
) {
    if (!s || !s->ctx) return;
    uint64_t nn = (num_nodes > 0) ? (uint64_t)num_nodes : 0ull;
    uint64_t np = (num_prims > 0) ? (uint64_t)num_prims : 0ull;
    if (nn > s->cfg.max_cwbvh_nodes) nn = s->cfg.max_cwbvh_nodes;
    if (np > s->cfg.max_cwbvh_prims) np = s->cfg.max_cwbvh_prims;
    if (nn > 0ull && bvh_words)  wgpuQueueWriteBuffer(s->ctx->queue, s->cwbvh_buf, 0ull,                 bvh_words,  nn * 80ull);
    if (np > 0ull && prim_words) wgpuQueueWriteBuffer(s->ctx->queue, s->cwbvh_buf, s->cwbvh_nodes_bytes, prim_words, np * 4ull);
}

static inline void tmblas_gpu_upload_frame_tables(
    TmblasGpuScene* s,
    const float* tlas_floats, int num_insts,
    const float* mlas_floats, int num_mlas,
    const float* taylor_floats, double tgrid_half_span,
    const uint32_t* bvh_words, int num_bvh_nodes,
    const uint32_t* bvh_prims, int num_bvh_prims
) {
    if (!s || !s->ctx) return;
    int ni = (num_insts     < 0) ? 0 : ((num_insts     > (int)s->cfg.max_insts)       ? (int)s->cfg.max_insts       : num_insts);
    int nm = (num_mlas      < 0) ? 0 : ((num_mlas      > (int)s->cfg.max_mlas_nodes)  ? (int)s->cfg.max_mlas_nodes  : num_mlas);
    int nb = (num_bvh_nodes < 0) ? 0 : ((num_bvh_nodes > (int)s->cfg.max_cwbvh_nodes) ? (int)s->cfg.max_cwbvh_nodes : num_bvh_nodes);
    if (ni > 0 && tlas_floats) {
        wgpuQueueWriteBuffer(s->ctx->queue, s->tlas_buf, 0ull, tlas_floats, (uint64_t)ni * 64ull);
    }
    if (nm > 0 && mlas_floats) {
        wgpuQueueWriteBuffer(s->ctx->queue, s->mlas_buf, 0ull, mlas_floats, (uint64_t)nm * 128ull);
    }
    if (taylor_floats && tgrid_half_span > 0.0 && s->taylor_bytes > 0ull) {
        wgpuQueueWriteBuffer(s->ctx->queue, s->mlas_buf, s->mlas_nodes_bytes, taylor_floats, s->taylor_bytes);
    }
    tmblas_gpu_upload_cwbvh8(s, bvh_words, nb, bvh_prims, num_bvh_prims);
}

static inline void tmblas_gpu_fill_render_bind_entries(const TmblasGpuScene* s, WGPUBindGroupEntry out_bge[8]) {
    memset(out_bge, 0, 8u * sizeof(WGPUBindGroupEntry));
    if (!s) return;
    uint64_t ubytes = (s->cfg.uni_bind_bytes > 0ull) ? s->cfg.uni_bind_bytes : s->cfg.uni_alloc_bytes;
    out_bge[0] = (WGPUBindGroupEntry){ .binding = 0u, .buffer = s->uni_buf,       .offset = 0ull, .size = ubytes };
    out_bge[1] = (WGPUBindGroupEntry){ .binding = 1u, .buffer = s->tlas_buf,      .offset = 0ull, .size = (uint64_t)s->cfg.max_insts * 64ull };
    out_bge[2] = (WGPUBindGroupEntry){ .binding = 2u, .buffer = s->mlas_buf,      .offset = 0ull, .size = s->mlas_nodes_bytes + s->taylor_bytes };
    out_bge[3] = (WGPUBindGroupEntry){ .binding = 3u, .buffer = s->blas_topo_buf, .offset = 0ull, .size = (uint64_t)s->cfg.max_blas * s->blas_topo_stride };
    out_bge[4] = (WGPUBindGroupEntry){ .binding = 4u, .buffer = s->pool_hdr_buf,  .offset = 0ull, .size = (uint64_t)s->cfg.pool_cap * 32ull };
    out_bge[5] = (WGPUBindGroupEntry){ .binding = 5u, .buffer = s->pool_cell_buf, .offset = 0ull, .size = (uint64_t)s->cfg.pool_cap * 256ull };
    out_bge[6] = (WGPUBindGroupEntry){ .binding = 6u, .buffer = s->cwbvh_buf,     .offset = 0ull, .size = s->cwbvh_nodes_bytes + (uint64_t)s->cfg.max_cwbvh_prims * 4ull };
    out_bge[7] = (WGPUBindGroupEntry){ .binding = 7u, .buffer = s->dag_buf,       .offset = 0ull, .size = s->dag_nodes_bytes + (uint64_t)s->cfg.max_dag_childs * 4ull };
}

/* Extracts up to `24` volumetric TLAS instance indices matching `primary_layer_mask` then `secondary_layer_mask`
 * into `u_tail[0..27]` (`vec4<u32> cnt` + `array<vec4<u32>, 6> ids`) so fragment shaders skip solid CWBVH8 walks! */
static inline void tmblas_pack_vol_layer_inst_ids(
    uint32_t* u_tail28,
    const float* tlas_floats,
    int num_insts,
    uint32_t primary_layer_mask,
    uint32_t secondary_layer_mask
) {
    memset(u_tail28, 0, 28u * sizeof(uint32_t));
    if (num_insts <= 0 || !tlas_floats) return;
    const uint32_t* tu = (const uint32_t*)tlas_floats;
    uint32_t n_vol = 0u, n_pri = 0u;
    for (int i = 0; i < num_insts && n_vol < 24u; i++) {
        uint32_t lmask = tu[i * 16 + 14];
        if ((lmask & primary_layer_mask) != 0u) {
            u_tail28[4u + n_vol] = (uint32_t)i;
            n_vol++;
            n_pri++;
        }
    }
    if (secondary_layer_mask != 0u) {
        for (int i = 0; i < num_insts && n_vol < 24u; i++) {
            uint32_t lmask = tu[i * 16 + 14];
            if ((lmask & primary_layer_mask) == 0u && (lmask & secondary_layer_mask) != 0u) {
                u_tail28[4u + n_vol] = (uint32_t)i;
                n_vol++;
            }
        }
    }
    u_tail28[0] = n_pri;
    u_tail28[1] = n_vol;
}

#endif /* CARP_TMBLAS_WGPU_H */
