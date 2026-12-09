# cow-cfd-3d

Real-time 3D Lattice Boltzmann (D3Q19 TRT) aerodynamics wind tunnel written in Rust + `wgpu` (Vulkan), with a volumetric GPU raymarcher.

## Features
- **Solver:** GPU-accelerated 3D D3Q19 Two-Relaxation-Time (TRT) LBM
- **Visualisation:** volumetric raymarcher with Smoke + Q-Criterion, Q-Criterion, Vorticity, Speed, $C_p$, and slice planes
- **Presets:** Cow, Sphere, and Wing
- **Headless capture:** supports `--screenshot` for reproducible renders

## Run
Build artifacts live in `/mnt/sandbox/cow-cfd-3d/target` (see `.cargo/config.toml`).

```bash
./run.sh
```
