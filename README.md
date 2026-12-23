# carp-tmblas

Unified Infinite-Scale `TLAS + MLAS + BLAS + PDE` Multiscale Acceleration Hierarchy (`TMBLAS`) combining `carp-coords` (`InfinitePos`, `InfiniteScale`, `ScaleWindow`), `carp-tlas` (`TlasIndex`, `Cwbvh8`), `carp-mlas` (`MlasTree`, Dehnen Dual-Tree `MlasFmm`, `MlasVortexCloud`), `carp-blas` (`PyramidBlas64`, `TreeBlas64`, `HashDag64`), `carp-sdf-blas` (`SdfDeltaBlas`, `SdfWos`), and `carp-pde` (`PdeGrid`, `defpde`, `PdeCoupling`, `PdeMultiscale`, `PdeParcelGrid`):

- **`tmblas_pocket.carp` & `tmblas_hierarchy.carp` (`TmblasPocket`, `TmblasWorld`, `TmblasMultiscaleHit`)**:
  - **Bidirectional Cross-Octave Renormalization (`propagate-fields!`)** & **Dehnen Dual-Tree $O(N)$ Pocket Solver (`solve-pocket-fmm`)**:
    1. *Bottom-Up `M2M`*: Homogenizes `PyramidBlas64` bricks, memoized cyclic/CoW `HashDag64` fractals (`add-hashdag-instance-with-moments!`, `refresh-hashdag-moments!`), live 3D `MlasVortexCloud` Kelvin vortex rings (`spawn-pocket-vortex-ring!`, `step-vortex-clouds!`), and nested child-pocket roots.
    2. *Top-Down `M2L`*: Pushes macro potentials, gravity, electric/magnetic fields, Biot–Savart velocity, irradiance, and `3×3` tidal Hessians downward into child pockets as gauge-invariant `(s, s^2, s^3)` rotated ambient fields with exact self-owner exclusion.
  - **Co-Moving Nested Dungeons (`move-host-instance!`) & Equivalence-Principle Free-Fall (`eval-freefall-grav`)**.
  - **Infinite-Zoom `CWBVH8` GPU Culling & Multiscale Raycasting (`pack-camera-cwbvh8-gpu!`, `raycast-pyramids`)**.
- **`tmblas_pde.carp` (`TmblasPde`)**:
  - Cross-scale `InfinitePos` gridless Walk-on-Spheres PDE queries (`solve-world-wos`, `solve-world-hybrid-wos`) and zero-overshoot `BaseSDF ⊕ SparseDeltaBlas` sphere-tracing (`raycast-pocket-hybrid-sdf`).
  - Cross-pocket & `16x` `TelescopingPlug` 2-way Berger–Colella `PdeNestedSeam` coupling (`bind-cross-pocket-nested-frame!`, `sync-cross-pocket-nested-geometry!`, `seed-cross-pocket-from-coarse!`, `begin/refresh/end-cross-pocket-nested-step!`, `composite-cross-pocket-mass`, `prolongate-rotated-pocket-halo!`, `plug-pde-center-in-pocket`).
  - 6-DOF moving `TlasEntry` cut-cell wall kinematics (`set-pocket-inst-wall-motion!`, `rupture-pocket-pde-thin-walls!`) and bidirectional `TmblasWorld` (`M2M` / `M2L` FMM) ↔ `PdeGrid` (`PdeMultiscale`) coupling (`sync-pde-charge/mass/current-sources-to-pocket!`, `eval-pocket-electrostatics/gravity/biot-savart-on-pde!`).
- **`tmblas_wgsl.carp` (`TmblasWGSL`)**:
  Unified Dawn/Tint/Naga-strict WGSL composers for Shepard morphing scale bands, `CWBVH8` + `HashDag64` cone-LOD, stackless Barnes–Hut + `O(1)` 3D Taylor grids, GPU Walk-on-Spheres, and the canonical 8-binding multiscale GPU scene struct & SDF evaluator header (`standard-scene-structs-and-sdf-wgsl`).
- **`tmblas_wgpu.carp` + `tmblas_wgpu.h` (`TmblasWGPU`, opt-in WebGPU module)**:
  Reusable 8-binding `TmblasGpuScene` VRAM buffer suite, per-frame `CWBVH8` / `TlasGpuInstance` / `MLAS` table uploader (`tmblas_gpu_upload_frame_tables`), and layer-filtered volume instance packer (`tmblas_pack_vol_layer_inst_ids`).

## Verification

```bash
CARP_DIR=/home/sqrew/Desktop/Carp-fork carp -x --log-memory test/tmblas_test.carp
```
