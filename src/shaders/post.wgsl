// Post-processing compute shader:
// 1. Computes 3D vorticity magnitude |curl(u)|, Q-criterion (3D vortex cores), and Cp.
// 2. Advances 3D passive smoke ribbons via semi-Lagrangian backtrace (hardware trilinear!).
// Output post_tex (rgba16float): R = vort_mag, G = max(Q, 0), B = smoke_density, A = Cp.

const NX: u32 = 160u;
const NY: u32 = 80u;
const NZ: u32 = 80u;

struct PostParams {
    u0: f32,
    dt_smoke: f32,
    smoke_decay: f32,
    time: f32,
};

@group(0) @binding(0) var<uniform> params: PostParams;
@group(0) @binding(1) var vel_rho_tex: texture_3d<f32>;
@group(0) @binding(2) var smoke_in_tex: texture_3d<f32>;
@group(0) @binding(3) var lin_sampler: sampler;
@group(0) @binding(4) var smoke_out_tex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var post_tex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var<storage, read> solid: array<u32>;

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= NX || gid.y >= NY || gid.z >= NZ) {
        return;
    }
    let coord = vec3<i32>(gid);
    let idx = gid.x + NX * (gid.y + NY * gid.z);
    let is_solid = solid[idx] != 0u;

    let c = textureLoad(vel_rho_tex, coord, 0);
    let u = c.xyz;
    let rho = c.w;

    // 1. Central-difference 3D velocity gradient tensor grad(u)
    let xm = vec3<i32>(max(coord.x - 1, 0), coord.y, coord.z);
    let xp = vec3<i32>(min(coord.x + 1, i32(NX) - 1), coord.y, coord.z);
    let ym = vec3<i32>(coord.x, max(coord.y - 1, 0), coord.z);
    let yp = vec3<i32>(coord.x, min(coord.y + 1, i32(NY) - 1), coord.z);
    let zm = vec3<i32>(coord.x, coord.y, max(coord.z - 1, 0));
    let zp = vec3<i32>(coord.x, coord.y, min(coord.z + 1, i32(NZ) - 1));

    let dudx = (textureLoad(vel_rho_tex, xp, 0).xyz - textureLoad(vel_rho_tex, xm, 0).xyz) * 0.5;
    let dudy = (textureLoad(vel_rho_tex, yp, 0).xyz - textureLoad(vel_rho_tex, ym, 0).xyz) * 0.5;
    let dudz = (textureLoad(vel_rho_tex, zp, 0).xyz - textureLoad(vel_rho_tex, zm, 0).xyz) * 0.5;

    // Vorticity vector: omega = (dw/dy - dv/dz, du/dz - dw/dx, dv/dx - du/dy)
    let wx = dudy.z - dudz.y;
    let wy = dudz.x - dudx.z;
    let wz = dudx.y - dudy.x;
    let vort_mag = sqrt(wx * wx + wy * wy + wz * wz);

    // Symmetric strain-rate tensor S_ij = 0.5*(du_i/dx_j + du_j/dx_i)
    let sxx = dudx.x;
    let syy = dudy.y;
    let szz = dudz.z;
    let sxy = 0.5 * (dudy.x + dudx.y);
    let sxz = 0.5 * (dudz.x + dudx.z);
    let syz = 0.5 * (dudz.y + dudy.z);
    let s_sq = sxx * sxx + syy * syy + szz * szz + 2.0 * (sxy * sxy + sxz * sxz + syz * syz);

    // Antisymmetric rotation-rate tensor ||Omega||_F^2 = 0.5 * |omega|^2
    let om_sq = 0.5 * (wx * wx + wy * wy + wz * wz);

    // Q-criterion: Q = 0.5 * (||Omega||_F^2 - ||S||_F^2)
    // Suppress right inside and on immediate 1-cell solid neighbors to avoid staircase halo on hooves/legs
    var near_solid = is_solid;
    if (!near_solid) {
        let s_xm = solid[u32(xm.x) + NX * (u32(xm.y) + NY * u32(xm.z))];
        let s_xp = solid[u32(xp.x) + NX * (u32(xp.y) + NY * u32(xp.z))];
        let s_ym = solid[u32(ym.x) + NX * (u32(ym.y) + NY * u32(ym.z))];
        let s_yp = solid[u32(yp.x) + NX * (u32(yp.y) + NY * u32(yp.z))];
        let s_zm = solid[u32(zm.x) + NX * (u32(zm.y) + NY * u32(zm.z))];
        let s_zp = solid[u32(zp.x) + NX * (u32(zp.y) + NY * u32(zp.z))];
        near_solid = (s_xm | s_xp | s_ym | s_yp | s_zm | s_zp) != 0u;
    }
    var q_crit = max(0.5 * (om_sq - s_sq), 0.0);
    var vort_out = vort_mag;
    if (near_solid || gid.x < 4u || gid.x > NX - 6u) {
        q_crit = 0.0;
    }
    if (is_solid || gid.x < 3u || gid.x > NX - 4u) {
        vort_out = 0.0;
    }

    // Pressure coefficient Cp = (p - p0) / (0.5 * rho0 * U0^2), with p = rho / 3
    let dyn_p = max(0.5 * params.u0 * params.u0, 1e-6);
    let cp = ((rho - 1.0) / 3.0) / dyn_p;

    // 2. Semi-Lagrangian 3D smoke ribbon advection
    // Two-channel smoke: R = purple ribbon, G = teal ribbon (crisp multi-ribbon wind-tunnel rake!)
    var smoke = vec4<f32>(0.0);
    if (!is_solid) {
        let dims = vec3<f32>(f32(NX), f32(NY), f32(NZ));
        // Midpoint RK2 backtrace for crisp non-diffusive 3D smoke ribbons!
        let pos0 = vec3<f32>(gid) + 0.5;
        let uvw_mid = clamp((pos0 - u * (params.dt_smoke * 0.5)) / dims, vec3<f32>(0.002), vec3<f32>(0.998));
        let u_mid = textureSampleLevel(vel_rho_tex, lin_sampler, uvw_mid, 0.0).xyz;
        let uvw = (pos0 - u_mid * params.dt_smoke) / dims;
        if (uvw.x > 0.0 && uvw.x < 1.0 && uvw.y > 0.0 && uvw.y < 1.0 && uvw.z > 0.0 && uvw.z < 1.0) {
            smoke = textureSampleLevel(smoke_in_tex, lin_sampler, uvw, 0.0) * params.smoke_decay;
        }

        // Upstream smoke rake at x in [8..13]: 7 crisp centerline ribbons + flanking horn & leg streams
        let fx = f32(gid.x);
        let fy = f32(gid.y);
        let fz = f32(gid.z);
        if (fx >= 8.0 && fx <= 13.0) {
            let dx = (fx - 10.5) / 2.2;
            let dz_c = (fz - 40.0) / 1.7;
            // 7 vertical centerline ribbons (hooves y=22 through above horns y=56)
            for (var r = 0; r < 7; r = r + 1) {
                let ry = 22.0 + f32(r) * 5.6;
                let dy = (fy - ry) / 1.35;
                let g = exp(-(dx * dx + dy * dy + dz_c * dz_c));
                if (r % 2 == 0) {
                    smoke.r = max(smoke.r, g * 1.15);
                } else {
                    smoke.g = max(smoke.g, g * 1.15);
                }
            }
            // Flanking horn & shoulder streams (z = 40 +- 5.5)
            let dz_l = (abs(fz - 40.0) - 5.5) / 1.5;
            let dy_body = (fy - 39.0) / 1.4;
            let dy_horn = (fy - 51.0) / 1.4;
            let g_body = exp(-(dx * dx + dy_body * dy_body + dz_l * dz_l));
            let g_horn = exp(-(dx * dx + dy_horn * dy_horn + dz_l * dz_l));
            smoke.g = max(smoke.g, g_body * 1.05);
            smoke.r = max(smoke.r, g_horn * 1.05);
        }
    }

    textureStore(smoke_out_tex, coord, smoke);
    let smoke_total = clamp(smoke.r + smoke.g, 0.0, 1.5);
    // Pack smoke tint ratio into smoke_out, and pack post_tex: (vort_mag, q_crit, smoke_total, cp)
    textureStore(post_tex, coord, vec4<f32>(vort_out, q_crit, smoke_total, cp));
}
