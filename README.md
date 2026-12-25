# cow-cfd-3d

Real-time 3D Lattice Boltzmann (D3Q19 TRT) aerodynamics wind tunnel written in Rust + `wgpu` (Vulkan), with a volumetric GPU raymarcher.

![Real-time 3D D3Q19 Lattice Boltzmann wind tunnel volumetric render](docs/preview.png)

## Highlights
- **Solver:** GPU-accelerated 3D D3Q19 Two-Relaxation-Time (TRT) Lattice Boltzmann compute shaders in WGSL.
- **Volumetric visualisation:** real-time raymarcher supporting Smoke + Q-Criterion, Q-Criterion isosurfaces, Vorticity, Velocity magnitude, $C_p$, and interactive slice planes.
- **Presets:** Cow, Sphere, and Wing signed-distance-field (SDF) obstacles.
- **Headless capture:** `--screenshot <path.png>` for reproducible renders.

## Build & Run
Requires a Rust toolchain and a Vulkan-capable GPU (uses `wgpu`).

```bash
cargo run --release
```

To capture a screenshot headlessly:

```bash
cargo run --release -- --screenshot render.png
```

## License
MIT
