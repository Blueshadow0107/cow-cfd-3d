// 3D D3Q19 TRT (Lambda = 1/4) + Smagorinsky LES Lattice-Boltzmann Compute Shader.
// Pull-streaming, half-way bounce-back on obstacle, free-slip tunnel walls,
// regularized velocity inlet + acoustic sponge, convective outlet, GPU momentum-exchange forces.

const NX: u32 = 160u;
const NY: u32 = 80u;
const NZ: u32 = 80u;
const NCELLS: u32 = 1024000u;

struct SimParams {
    u0: f32,
    nu: f32,
    yaw: f32,
    pitch: f32,
    preset: u32,
    step: u32,
    write_fields: u32,
    measure_forces: u32,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> f_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_dst: array<f32>;
@group(0) @binding(3) var<storage, read> solid: array<u32>;
@group(0) @binding(4) var<storage, read_write> forces: array<atomic<i32>>;
@group(0) @binding(5) var vel_rho_tex: texture_storage_3d<rgba16float, write>;

const CXI: array<i32, 19> = array<i32, 19>(
    0,  1, -1,  0,  0,  0,  0,
    1, -1,  1, -1,  1, -1,  1, -1,  0,  0,  0,  0
);
const CYI: array<i32, 19> = array<i32, 19>(
    0,  0,  0,  1, -1,  0,  0,
    1, -1, -1,  1,  0,  0,  0,  0,  1, -1,  1, -1
);
const CZI: array<i32, 19> = array<i32, 19>(
    0,  0,  0,  0,  0,  1, -1,
    0,  0,  0,  0,  1, -1, -1,  1,  1, -1, -1,  1
);

const CX: array<f32, 19> = array<f32, 19>(
    0.0,  1.0, -1.0,  0.0,  0.0,  0.0,  0.0,
    1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  0.0,  0.0,  0.0,  0.0
);
const CY: array<f32, 19> = array<f32, 19>(
    0.0,  0.0,  0.0,  1.0, -1.0,  0.0,  0.0,
    1.0, -1.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  1.0, -1.0,  1.0, -1.0
);
const CZ: array<f32, 19> = array<f32, 19>(
    0.0,  0.0,  0.0,  0.0,  0.0,  1.0, -1.0,
    0.0,  0.0,  0.0,  0.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0
);

// Exact opposite index for each q in D3Q19
const OPP: array<u32, 19> = array<u32, 19>(
    0u,  2u,  1u,  4u,  3u,  6u,  5u,
    8u,  7u, 10u,  9u, 12u, 11u, 14u, 13u, 16u, 15u, 18u, 17u
);

// Y-reflection map (cy -> -cy) for free-slip floor/ceiling
const Y_REFL: array<u32, 19> = array<u32, 19>(
    0u,  1u,  2u,  4u,  3u,  5u,  6u,
    9u, 10u,  7u,  8u, 11u, 12u, 13u, 14u, 18u, 17u, 16u, 15u
);

// Z-reflection map (cz -> -cz) for free-slip sidewalls
const Z_REFL: array<u32, 19> = array<u32, 19>(
    0u,  1u,  2u,  3u,  4u,  6u,  5u,
    7u,  8u,  9u, 10u, 13u, 14u, 11u, 12u, 17u, 18u, 15u, 16u
);

const W: array<f32, 19> = array<f32, 19>(
    0.33333334,
    0.055555556, 0.055555556, 0.055555556, 0.055555556, 0.055555556, 0.055555556,
    0.027777778, 0.027777778, 0.027777778, 0.027777778,
    0.027777778, 0.027777778, 0.027777778, 0.027777778,
    0.027777778, 0.027777778, 0.027777778, 0.027777778
);

var<workgroup> wg_fx: atomic<i32>;
var<workgroup> wg_fy: atomic<i32>;
var<workgroup> wg_fz: atomic<i32>;

@compute @workgroup_size(8, 4, 2)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    if (lidx == 0u) {
        atomicStore(&wg_fx, 0);
        atomicStore(&wg_fy, 0);
        atomicStore(&wg_fz, 0);
    }
    workgroupBarrier();

    let in_bounds = gid.x < NX && gid.y < NY && gid.z < NZ;
    var local_fx: f32 = 0.0;
    var local_fy: f32 = 0.0;
    var local_fz: f32 = 0.0;

    if (in_bounds) {
        let x = i32(gid.x);
        let y = i32(gid.y);
        let z = i32(gid.z);
        let idx = gid.x + NX * (gid.y + NY * gid.z);

        if (solid[idx] != 0u) {
            if (params.write_fields != 0u) {
                textureStore(vel_rho_tex, vec3<i32>(gid), vec4<f32>(0.0, 0.0, 0.0, 1.0));
            }
        } else {
            // 1. Pull-streaming with free-slip tunnel walls, outlet extrapolation, and obstacle bounce-back
            var f: array<f32, 19>;
            for (var q = 0u; q < 19u; q = q + 1u) {
                var sx = x - CXI[q];
                var sy = y - CYI[q];
                var sz = z - CZI[q];
                var sq = q;

                // Free-slip specular reflection on Y and Z walls
                if (sy < 0 || sy >= i32(NY)) {
                    sy = y;
                    sq = Y_REFL[sq];
                }
                if (sz < 0 || sz >= i32(NZ)) {
                    sz = z;
                    sq = Z_REFL[sq];
                }

                // Clamp X at inlet/outlet (inlet overwritten below; outlet = zero-gradient)
                if (sx < 0) {
                    sx = 0;
                } else if (sx >= i32(NX)) {
                    sx = i32(NX) - 1;
                }

                let nidx = u32(sx) + NX * (u32(sy) + NY * u32(sz));
                if (solid[nidx] != 0u) {
                    // Half-way bounce-back: pull post-collision opposite population from own cell
                    let f_bb = f_src[OPP[q] * NCELLS + idx];
                    f[q] = f_bb;
                    if (params.measure_forces != 0u) {
                        // Momentum transferred to solid across link: -2 * c_q * f_{opp}^*
                        let mom = -2.0 * f_bb;
                        local_fx = local_fx + mom * CX[q];
                        local_fy = local_fy + mom * CY[q];
                        local_fz = local_fz + mom * CZ[q];
                    }
                } else {
                    f[q] = f_src[sq * NCELLS + nidx];
                }
            }

            // 2. Macroscopic density and velocity
            var rho: f32 = 0.0;
            var ux: f32 = 0.0;
            var uy: f32 = 0.0;
            var uz: f32 = 0.0;
            for (var q = 0u; q < 19u; q = q + 1u) {
                let fq = f[q];
                rho = rho + fq;
                ux = ux + fq * CX[q];
                uy = uy + fq * CY[q];
                uz = uz + fq * CZ[q];
            }

            rho = clamp(rho, 0.5, 1.5);
            let inv_rho = 1.0 / rho;
            ux = ux * inv_rho;
            uy = uy * inv_rho;
            uz = uz * inv_rho;

            // 3. Regularized velocity inlet at x == 0 + gentle acoustic sponge near inlet/outlet
            let u_in = params.u0;

            if (gid.x == 0u) {
                // Keep local density smoothly near 1.0, prescribe (u_in, 0, 0) via regularized eq
                rho = mix(rho, 1.0, 0.35);
                ux = u_in;
                uy = 0.0;
                uz = 0.0;
                let u2 = ux * ux;
                for (var q = 0u; q < 19u; q = q + 1u) {
                    let cu = CX[q] * ux;
                    f[q] = W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
                }
            } else if (gid.x == NX - 1u) {
                // Soft pressure anchor at outlet (rho -> 1.0) to suppress acoustic reflections
                let target_rho = mix(rho, 1.0, 0.25);
                let u2 = ux * ux + uy * uy + uz * uz;
                for (var q = 0u; q < 19u; q = q + 1u) {
                    let cu = CX[q] * ux + CY[q] * uy + CZ[q] * uz;
                    let feq_old = W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
                    let feq_new = W[q] * target_rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
                    f[q] = feq_new + (f[q] - feq_old) * 0.5;
                }
                rho = target_rho;
            }

            // Clamp velocity to keep Ma well below stability bound
            let u_mag = sqrt(ux * ux + uy * uy + uz * uz);
            if (u_mag > 0.28) {
                let s = 0.28 / u_mag;
                ux = ux * s;
                uy = uy * s;
                uz = uz * s;
            }

            // 4. Smagorinsky LES subgrid eddy viscosity (keeps high-Re 3D wakes rock-solid)
            let u2 = ux * ux + uy * uy + uz * uz;
            var pi_xx = 0.0; var pi_yy = 0.0; var pi_zz = 0.0;
            var pi_xy = 0.0; var pi_xz = 0.0; var pi_yz = 0.0;
            for (var q = 1u; q < 19u; q = q + 1u) {
                let cu = CX[q] * ux + CY[q] * uy + CZ[q] * uz;
                let fneq = f[q] - W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
                pi_xx = pi_xx + CX[q] * CX[q] * fneq;
                pi_yy = pi_yy + CY[q] * CY[q] * fneq;
                pi_zz = pi_zz + CZ[q] * CZ[q] * fneq;
                pi_xy = pi_xy + CX[q] * CY[q] * fneq;
                pi_xz = pi_xz + CX[q] * CZ[q] * fneq;
                pi_yz = pi_yz + CY[q] * CZ[q] * fneq;
            }
            let pi_norm = sqrt(
                pi_xx * pi_xx + pi_yy * pi_yy + pi_zz * pi_zz
                + 2.0 * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz)
            );

            // Acoustic sponge: boost viscosity slightly in the first 8 and last 10 X layers
            var nu_local = params.nu;
            if (gid.x < 8u) {
                let t = 1.0 - f32(gid.x) / 8.0;
                nu_local = nu_local + 0.06 * t * t;
            } else if (gid.x > NX - 12u) {
                let t = f32(gid.x - (NX - 12u)) / 12.0;
                nu_local = nu_local + 0.08 * t * t;
            }

            let tau0 = 3.0 * nu_local + 0.5;
            let cs_sq = 0.0196; // C_s = 0.14
            let tau_eff = 0.5 * (tau0 + sqrt(tau0 * tau0 + 18.0 * 1.41421356 * cs_sq * pi_norm * inv_rho));
            let nu_eff = (tau_eff - 0.5) / 3.0;

            // TRT relaxation rates with exact magic parameter Lambda = 1/4
            let omega_p = 1.0 / tau_eff;
            let omega_m = (12.0 * nu_eff) / (6.0 * nu_eff + 1.0);

            // 5. TRT collision (pairs (1,2), (3,4), ..., (17,18))
            let feq0 = W[0] * rho * (1.0 - 1.5 * u2);
            f_dst[idx] = f[0] - omega_p * (f[0] - feq0);

            for (var k = 0u; k < 9u; k = k + 1u) {
                let a = 1u + 2u * k;
                let b = a + 1u;
                let cu = CX[a] * ux + CY[a] * uy + CZ[a] * uz;
                let w_rho = W[a] * rho;
                let feq_p = w_rho * (1.0 + 4.5 * cu * cu - 1.5 * u2);
                let feq_m = w_rho * (3.0 * cu);

                let fp = 0.5 * (f[a] + f[b]);
                let fm = 0.5 * (f[a] - f[b]);
                let fp_post = fp - omega_p * (fp - feq_p);
                let fm_post = fm - omega_m * (fm - feq_m);

                f_dst[a * NCELLS + idx] = fp_post + fm_post;
                f_dst[b * NCELLS + idx] = fp_post - fm_post;
            }

            if (params.write_fields != 0u) {
                textureStore(vel_rho_tex, vec3<i32>(gid), vec4<f32>(ux, uy, uz, rho));
            }
        }
    }

    // 6. Workgroup-aggregated fixed-point momentum-exchange force reduction
    if (params.measure_forces != 0u) {
        if (local_fx != 0.0 || local_fy != 0.0 || local_fz != 0.0) {
            let scale = 65536.0;
            atomicAdd(&wg_fx, i32(round(local_fx * scale)));
            atomicAdd(&wg_fy, i32(round(local_fy * scale)));
            atomicAdd(&wg_fz, i32(round(local_fz * scale)));
        }
        workgroupBarrier();
        if (lidx == 0u) {
            let fx = atomicLoad(&wg_fx);
            let fy = atomicLoad(&wg_fy);
            let fz = atomicLoad(&wg_fz);
            if (fx != 0) { atomicAdd(&forces[0], fx); }
            if (fy != 0) { atomicAdd(&forces[1], fy); }
            if (fz != 0) { atomicAdd(&forces[2], fz); }
        }
    }
}
