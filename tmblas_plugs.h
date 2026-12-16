#ifndef CARP_TMBLAS_PLUGS_H
#define CARP_TMBLAS_PLUGS_H

#include "../carp-blas/blas_bits.h"

/* ============================================================================
 * Telescoping `64^3` (`16x` Finer per Hop) Pocket Plug Smooth `sdf_q8` Baker
 *   - Maps `[0..64]^3` child plug voxels onto `[px0 - 1 .. px0 + 3]^3` parent voxels
 *   - Preserves `C^0/C^1` dual-cell trilinear `sdf_q8`, `mat_id`, & `temp_k`
 *   - Smooth outer `0.35`-parent-voxel collar skirt tuck (`0` moat, `0` seam!)
 *   - Automatically folds deep interior solid bricks into `FOLD_BIT` (`0` RingPool slots!)
 * ============================================================================ */

static inline void ctmblas_plug_sample_parent_mat_temp(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* pool_cells,
    int dim, int bdim, float pvx, float pvy, float pvz,
    int* out_mat, float* out_tk
) {
    int ix = (int)floorf(pvx), iy = (int)floorf(pvy), iz = (int)floorf(pvz);
    if (ix < 0) ix = 0; else if (ix >= dim) ix = dim - 1;
    if (iy < 0) iy = 0; else if (iy >= dim) iy = dim - 1;
    if (iz < 0) iz = 0; else if (iz >= dim) iz = dim - 1;

    uint32_t w0 = cblas_pyramid_get_u32(dir, headers, pool_cells, dim, bdim, ix, iy, iz);
    if (w0 != 0u && cblas_voxel_inside_sdf(w0)) {
        int m = (int)(w0 & 255u);
        *out_mat = (m > 0) ? m : 1;
        *out_tk  = cblas_get_voxel_temp_k(w0);
        return;
    }
    uint32_t best_w = w0;
    for (int dz = -1; dz <= 1 && (best_w == 0u || !cblas_voxel_inside_sdf(best_w)); dz++) {
        int nz = iz + dz;
        if (nz < 0 || nz >= dim) continue;
        for (int dy = -1; dy <= 1 && (best_w == 0u || !cblas_voxel_inside_sdf(best_w)); dy++) {
            int ny = iy + dy;
            if (ny < 0 || ny >= dim) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = ix + dx;
                if (nx < 0 || nx >= dim) continue;
                uint32_t wn = cblas_pyramid_get_u32(dir, headers, pool_cells, dim, bdim, nx, ny, nz);
                if (wn != 0u) {
                    if (cblas_voxel_inside_sdf(wn)) { best_w = wn; break; }
                    if (best_w == 0u) best_w = wn;
                }
            }
        }
    }
    if (best_w != 0u) {
        int m = (int)(best_w & 255u);
        *out_mat = (m > 0) ? m : 1;
        *out_tk  = cblas_get_voxel_temp_k(best_w);
    } else {
        *out_mat = 1;
        *out_tk  = 295.0f;
    }
}

static inline float ctmblas_plug_sample_sdf_vox(
    const uint32_t* par_dir, const uint32_t* par_hdr, const uint32_t* pool_cells,
    int par_dim, int par_bdim, int px0, int py0, int pz0,
    float cx_f, float cy_f, float cz_f
) {
    float pvx = (float)(px0 - 1) + cx_f * 0.0625f;
    float pvy = (float)(py0 - 1) + cy_f * 0.0625f;
    float pvz = (float)(pz0 - 1) + cz_f * 0.0625f;

    float dp_par = cblas_pyramid_sample_sdf_trilinear(
        par_dir, par_hdr, pool_cells, par_dim, par_bdim, pvx, pvy, pvz);

    /* Smooth outer `0.35`-parent-voxel collar skirt tuck underneath intact parent skin (`0` moat + `0` step!) */
    float ux     = fminf(cx_f, 64.0f - cx_f) * 0.0625f;
    float uy     = fminf(cy_f, 64.0f - cy_f) * 0.0625f;
    float uz     = fminf(cz_f, 64.0f - cz_f) * 0.0625f;
    float u_edge = fminf(ux, fminf(uy, uz));
    float tuck_p = 0.0f;
    if (u_edge < 0.35f) {
        float st = (0.35f - u_edge) * (1.0f / 0.35f);
        tuck_p = 0.28f * st * st;
    }
    return (dp_par + tuck_p) * 16.0f;
}

static inline int ctmblas_bake_plug_brick(
    const uint32_t* par_dir, const uint32_t* par_hdr, const uint32_t* pool_cells,
    int par_dim, int par_bdim, int px0, int py0, int pz0,
    int dbx, int dby, int dbz,
    uint32_t* out_info5, uint32_t* out_words64
) {
    out_info5[0] = 0u; out_info5[1] = 0u;
    out_info5[2] = 0u; out_info5[3] = 0u; out_info5[4] = 0u;

    float bcx = (float)(dbx * 4) + 2.0f;
    float bcy = (float)(dby * 4) + 2.0f;
    float bcz = (float)(dbz * 4) + 2.0f;
    float d_ctr = ctmblas_plug_sample_sdf_vox(
        par_dir, par_hdr, pool_cells, par_dim, par_bdim, px0, py0, pz0, bcx, bcy, bcz);

    /* Fast empty-air rejection: brick half-diagonal = `3.464` plug voxels + `1.20` halo + margin */
    if (d_ctr > 7.2f) return 0;

    uint32_t olo = 0u, ohi = 0u, slo = 0u, shi = 0u;
    int      first_mat = -1;
    bool     can_fold  = true;

    for (int lz = 0; lz < 4; lz++) {
        float cz = (float)(dbz * 4 + lz) + 0.5f;
        for (int ly = 0; ly < 4; ly++) {
            float cy = (float)(dby * 4 + ly) + 0.5f;
            for (int lx = 0; lx < 4; lx++) {
                float cx = (float)(dbx * 4 + lx) + 0.5f;
                int bit = cblas_child_bit(lx, ly, lz);
                float dv = ctmblas_plug_sample_sdf_vox(
                    par_dir, par_hdr, pool_cells, par_dim, par_bdim, px0, py0, pz0, cx, cy, cz);
                if (dv <= 1.20f) {
                    int   mat = 1;
                    float tk  = 295.0f;
                    ctmblas_plug_sample_parent_mat_temp(
                        par_dir, par_hdr, pool_cells, par_dim, par_bdim,
                        (float)(px0 - 1) + cx * 0.0625f,
                        (float)(py0 - 1) + cy * 0.0625f,
                        (float)(pz0 - 1) + cz * 0.0625f,
                        &mat, &tk);
                    uint32_t w = cblas_pack_solid_sdf_voxel((uint32_t)(mat > 0 ? mat : 1), dv, tk);
                    out_words64[bit] = w;
                    uint32_t msk = 1u << (uint32_t)(bit & 31);
                    if (bit < 32) olo |= msk; else ohi |= msk;
                    if (dv <= 0.0f) {
                        if (bit < 32) slo |= msk; else shi |= msk;
                    } else {
                        can_fold = false;
                    }
                    if (dv > -1.20f || tk > 315.0f) can_fold = false;
                    if (first_mat < 0) first_mat = mat;
                    else if (mat != first_mat) can_fold = false;
                } else {
                    out_words64[bit] = 0u;
                    can_fold = false;
                }
            }
        }
    }

    if ((olo | ohi) == 0u) return 0;
    if (can_fold && slo == 0xFFFFFFFFu && shi == 0xFFFFFFFFu && first_mat > 0) {
        out_info5[4] = cblas_pack_solid_sdf_voxel((uint32_t)first_mat, -1.25f, 295.0f);
        return 2;
    }
    out_info5[0] = olo; out_info5[1] = ohi;
    out_info5[2] = slo; out_info5[3] = shi;
    return 1;
}

#endif /* CARP_TMBLAS_PLUGS_H */
