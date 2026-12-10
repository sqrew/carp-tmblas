# carp-tmblas

Unified Infinite-Scale `TLAS + MLAS + BLAS` Multiscale Acceleration Hierarchy (`TMBLAS`) combining `carp-coords` (`InfinitePos`, `InfiniteScale`, `ScaleWindow`), `carp-tlas` (`TlasIndex`), `carp-mlas` (`MlasTree`, `MlasMoment`, `MlasLocalTaylor`), and `carp-blas` (`PyramidBlas64`, `TreeBlas64`):

- **`tmblas_pocket.carp` & `tmblas_hierarchy.carp` (`TmblasPocket`, `TmblasWorld`, `TmblasMultiscaleHit`)**:
  - **Bidirectional Cross-Octave Renormalization (`propagate-fields!`)**:
    1. *Bottom-Up `M2M`*: Homogenizes `BLAS` bricks and nested child-pocket root multipoles from finest micro-octaves up to macro pockets.
    2. *Top-Down `M2L`*: Pushes macro Barnes–Hut potentials, gravity, electric/magnetic fields, Biot–Savart swirl, irradiance, and `3×3` tidal Hessians downward into child pockets as gauge-invariant `(s, s^2, s^3)` rotated ambient fields with exact self-owner exclusion.
  - **Co-Moving Nested Dungeons (`move-host-instance!`)**: Translating or tumbling a host `TLAS` rigidbody automatically transports and rotates all micro-pockets riding inside it via exact `InfinitePos` arithmetic.
  - **Infinite-Zoom GPU Culling & Multiscale Raycasting (`pack-camera-tlas-gpu!`, `raycast-pyramids`)**: Culls pockets outside `[min_oct .. max_oct]` of `cam_scale`, packs crisp camera-rebased `f32` `TlasInstanceGPU` buffers even at $10^{-200}\text{ m}$, and raycasts seamlessly across nested octaves.
- **`tmblas_wgsl.carp` (`TmblasWGSL`)**:
  Unified Dawn/Tint-strict WGSL generator composing Shepard morphing scale bands, `TLAS` transforms, stackless Barnes–Hut `MLAS` + tidal `M2L`, and `64-tree` `BLAS` codecs.

## Verification

```bash
CARP_DIR=/home/sqrew/Desktop/Carp-fork carp -x --log-memory test/tmblas_test.carp
```
