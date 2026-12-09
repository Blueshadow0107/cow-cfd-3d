// LBM initialization + SDF voxelizer (prepended with sdf.wgsl in Rust).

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
@group(0) @binding(1) var<storage, read_write> f_a: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> solid: array<u32>;
@group(0) @binding(4) var vel_rho_tex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var smoke_a_tex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var smoke_b_tex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var<storage, read_write> solid_stats: array<atomic<u32>>;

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
const W: array<f32, 19> = array<f32, 19>(
    0.33333334,
    0.055555556, 0.055555556, 0.055555556, 0.055555556, 0.055555556, 0.055555556,
    0.027777778, 0.027777778, 0.027777778, 0.027777778,
    0.027777778, 0.027777778, 0.027777778, 0.027777778,
    0.027777778, 0.027777778, 0.027777778, 0.027777778
);

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= NX || gid.y >= NY || gid.z >= NZ) {
        return;
    }
    let idx = gid.x + NX * (gid.y + NY * gid.z);
    let pos = vec3<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5, f32(gid.z) + 0.5);

    // Keep obstacle well clear of tunnel outer walls
    var is_solid = 0u;
    if (gid.x > 6u && gid.x < NX - 10u && gid.y > 2u && gid.y < NY - 3u && gid.z > 2u && gid.z < NZ - 3u) {
        let d = sd_scene(pos, params.preset, params.yaw, params.pitch);
        if (d <= 0.0) {
            is_solid = 1u;
            atomicAdd(&solid_stats[0], 1u);
        }
    }
    solid[idx] = is_solid;

    let ux = select(params.u0, 0.0, is_solid != 0u);
    let u2 = ux * ux;
    for (var q = 0u; q < 19u; q = q + 1u) {
        let cu = CX[q] * ux;
        let feq = W[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
        f_a[q * NCELLS + idx] = feq;
        f_b[q * NCELLS + idx] = feq;
    }

    let coord = vec3<i32>(gid);
    textureStore(vel_rho_tex, coord, vec4<f32>(ux, 0.0, 0.0, 1.0));
    textureStore(smoke_a_tex, coord, vec4<f32>(0.0));
    textureStore(smoke_b_tex, coord, vec4<f32>(0.0));
}
