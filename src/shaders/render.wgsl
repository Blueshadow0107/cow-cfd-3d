// Fullscreen 3D raymarcher for the 3D Cow Wind Tunnel (prepended with sdf.wgsl in Rust).
// Renders:
//  - Aurora Glass studio sky + 3D tunnel wireframe + floor grid
//  - Sphere-traced 3D Cow (Holstein spots + live surface Cp pressure heatmap!), Sphere, or NACA Wing
//  - Front-to-back 3D volumetric raymarch (Smoke + Q-criterion, Q-criterion, Vorticity, Speed, Cp)
//  - Optional interactive X/Y/Z 2D cross-section contour slice plane

struct CameraUniform {
    cam_pos: vec4<f32>,      // xyz = position in grid coords, w = fov_tan
    cam_right: vec4<f32>,    // xyz = right basis, w = aspect
    cam_up: vec4<f32>,       // xyz = up basis, w = time
    cam_fwd: vec4<f32>,      // xyz = forward basis, w = u0
    sim_info: vec4<f32>,     // x = yaw, y = pitch, z = slice_pos (0..1), w = vol_gain
    flags: vec4<u32>,        // x = preset, y = view_mode, z = slice_axis (0=off,1=Z,2=Y,3=X), w = skin_cp (0/1)
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var vel_rho_tex: texture_3d<f32>;
@group(0) @binding(2) var post_tex: texture_3d<f32>;
@group(0) @binding(3) var smoke_tex: texture_3d<f32>;
@group(0) @binding(4) var lin_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

// Ray vs AABB intersection [bmin, bmax]
fn intersect_box(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv_d = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let near = max(max(tmin.x, tmin.y), tmin.z);
    let far = min(min(tmax.x, tmax.y), tmax.z);
    return vec2<f32>(near, far);
}

// Aurora Glass palettes: #b482ff purple, #70e4c2 teal, coral-amber stagnation
fn palette_cp(cp: f32) -> vec3<f32> {
    let t = clamp(cp * 0.65, -1.0, 1.0);
    if (t >= 0.0) {
        // Stagnation (positive Cp): slate -> coral -> warm gold-white
        let c1 = vec3<f32>(0.96, 0.45, 0.52);
        let c2 = vec3<f32>(1.00, 0.88, 0.68);
        return mix(vec3<f32>(0.18, 0.20, 0.28), mix(c1, c2, smoothstep(0.35, 1.0, t)), smoothstep(0.0, 0.85, t));
    } else {
        // Suction (negative Cp): slate -> purple (#b482ff) -> luminous teal (#70e4c2)
        let s = -t;
        let c1 = vec3<f32>(0.706, 0.510, 1.000);
        let c2 = vec3<f32>(0.439, 0.894, 0.761);
        return mix(vec3<f32>(0.18, 0.20, 0.28), mix(c1, c2, smoothstep(0.4, 1.0, s)), smoothstep(0.0, 0.85, s));
    }
}

fn palette_vort(v: f32) -> vec3<f32> {
    let t = clamp(v, 0.0, 1.0);
    let c0 = vec3<f32>(0.16, 0.12, 0.34);
    let c1 = vec3<f32>(0.706, 0.510, 1.000); // Aurora purple
    let c2 = vec3<f32>(0.439, 0.894, 0.761); // Aurora teal
    let c3 = vec3<f32>(0.98, 0.96, 1.00);
    if (t < 0.38) {
        return mix(c0, c1, t / 0.38);
    } else if (t < 0.75) {
        return mix(c1, c2, (t - 0.38) / 0.37);
    }
    return mix(c2, c3, (t - 0.75) / 0.25);
}

fn palette_speed(s: f32) -> vec3<f32> {
    // s = |u| / u0 in [0..1.6]
    let t = clamp(s / 1.5, 0.0, 1.0);
    let c0 = vec3<f32>(0.08, 0.10, 0.20); // wake stagnation
    let c1 = vec3<f32>(0.44, 0.30, 0.78); // mid purple
    let c2 = vec3<f32>(0.44, 0.89, 0.76); // fast teal
    let c3 = vec3<f32>(0.98, 0.86, 0.65); // peak acceleration
    if (t < 0.45) {
        return mix(c0, c1, t / 0.45);
    } else if (t < 0.80) {
        return mix(c1, c2, (t - 0.45) / 0.35);
    }
    return mix(c2, c3, (t - 0.80) / 0.20);
}

// Smooth 3D value noise for organic Holstein cow spots
fn hash3(p: vec3<f32>) -> f32 {
    let q = fract(p * 0.1031);
    let r = q + dot(q, q.yzx + 33.33);
    return fract((r.x + r.y) * r.z);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(
            mix(hash3(i + vec3<f32>(0.0, 0.0, 0.0)), hash3(i + vec3<f32>(1.0, 0.0, 0.0)), u.x),
            mix(hash3(i + vec3<f32>(0.0, 1.0, 0.0)), hash3(i + vec3<f32>(1.0, 1.0, 0.0)), u.x),
            u.y
        ),
        mix(
            mix(hash3(i + vec3<f32>(0.0, 0.0, 1.0)), hash3(i + vec3<f32>(1.0, 0.0, 1.0)), u.x),
            mix(hash3(i + vec3<f32>(0.0, 1.0, 1.0)), hash3(i + vec3<f32>(1.0, 1.0, 1.0)), u.x),
            u.y
        ),
        u.z
    );
}

fn calc_normal(p: vec3<f32>, preset: u32, yaw: f32, pitch: f32) -> vec3<f32> {
    let e = 0.22;
    let k1 = vec3<f32>(1.0, -1.0, -1.0);
    let k2 = vec3<f32>(-1.0, -1.0, 1.0);
    let k3 = vec3<f32>(-1.0, 1.0, -1.0);
    let k4 = vec3<f32>(1.0, 1.0, 1.0);
    return normalize(
        k1 * sd_scene(p + k1 * e, preset, yaw, pitch)
        + k2 * sd_scene(p + k2 * e, preset, yaw, pitch)
        + k3 * sd_scene(p + k3 * e, preset, yaw, pitch)
        + k4 * sd_scene(p + k4 * e, preset, yaw, pitch)
    );
}

fn calc_ao(p: vec3<f32>, n: vec3<f32>, preset: u32, yaw: f32, pitch: f32) -> f32 {
    var occ = 0.0;
    var sca = 1.0;
    for (var i = 1; i <= 4; i = i + 1) {
        let h = 0.7 * f32(i);
        let d = sd_scene(p + n * h, preset, yaw, pitch) * BODY_SCALE;
        occ = occ + (h - d) * sca;
        sca = sca * 0.55;
    }
    return clamp(1.0 - 0.14 * occ, 0.22, 1.0);
}

// Subtle 3D wireframe box edges + floor grid
fn tunnel_decor(p: vec3<f32>, dims: vec3<f32>) -> vec4<f32> {
    let d0 = min(p, dims - p);
    // Count how many axes are near a boundary
    let edge_w = 0.45;
    let ex = smoothstep(edge_w, 0.0, d0.x);
    let ey = smoothstep(edge_w, 0.0, d0.y);
    let ez = smoothstep(edge_w, 0.0, d0.z);
    let edge = max(ex * ey, max(ey * ez, ex * ez));

    var col = vec3<f32>(0.706, 0.510, 1.000) * 0.65;
    var alpha = edge * 0.28;

    // Subtle floor grid on y == 0
    if (p.y < 0.6) {
        let gx = abs(fract(p.x / 16.0 + 0.5) - 0.5) * 16.0;
        let gz = abs(fract(p.z / 16.0 + 0.5) - 0.5) * 16.0;
        let grid = max(smoothstep(0.28, 0.0, gx), smoothstep(0.28, 0.0, gz));
        let fade = smoothstep(0.6, 0.0, p.y);
        // Wind direction arrows along floor centerline
        let ax = fract(p.x / 20.0 - cam.cam_up.w * 0.45);
        let az = abs(p.z - 40.0);
        let chev = smoothstep(0.4, 0.0, abs((ax * 20.0 - 10.0) + az * 0.85)) * step(az, 5.0);
        alpha = max(alpha, (grid * 0.14 + chev * 0.18) * fade);
        col = mix(col, vec3<f32>(0.439, 0.894, 0.761), chev * 0.7);
    }
    return vec4<f32>(col, alpha);
}

fn eval_slice_color(uvw: vec3<f32>, view_mode: u32, u0: f32) -> vec4<f32> {
    let vel_rho = textureSampleLevel(vel_rho_tex, lin_sampler, uvw, 0.0);
    let post = textureSampleLevel(post_tex, lin_sampler, uvw, 0.0);
    let smoke = textureSampleLevel(smoke_tex, lin_sampler, uvw, 0.0);

    if (view_mode == 3u) {
        // Speed slice
        let spd = length(vel_rho.xyz) / max(u0, 1e-4);
        return vec4<f32>(palette_speed(spd), 0.48);
    } else if (view_mode == 4u) {
        // Pressure Cp slice
        let cp = post.w;
        let a = clamp(abs(cp) * 0.55 + 0.12, 0.12, 0.62);
        return vec4<f32>(palette_cp(cp), a);
    } else {
        // Vorticity + speed background contour on slice
        let vort = clamp(post.x * 22.0, 0.0, 1.0);
        let spd = length(vel_rho.xyz) / max(u0, 1e-4);
        let base = palette_speed(spd) * 0.45;
        let vcol = palette_vort(vort);
        let scol = vec3<f32>(0.706, 0.510, 1.0) * smoke.r + vec3<f32>(0.439, 0.894, 0.761) * smoke.g;
        let col = mix(base, vcol, smoothstep(0.08, 0.55, vort)) + scol * 0.45;
        let a = clamp(0.16 + vort * 0.52 + (smoke.r + smoke.g) * 0.2, 0.16, 0.68);
        return vec4<f32>(col, a);
    }
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec3<f32>(f32(NX), f32(NY), f32(NZ));
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let fov_tan = cam.cam_pos.w;
    let aspect = cam.cam_right.w;

    let ro = cam.cam_pos.xyz;
    let rd = normalize(
        cam.cam_fwd.xyz
        + cam.cam_right.xyz * (ndc.x * aspect * fov_tan)
        + cam.cam_up.xyz * (ndc.y * fov_tan)
    );

    // Aurora Glass dark studio backdrop
    let bg_grad = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
    let radial = length(ndc * vec2<f32>(0.75, 1.0));
    var bg = mix(vec3<f32>(0.038, 0.042, 0.068), vec3<f32>(0.075, 0.068, 0.125), bg_grad);
    bg = bg + vec3<f32>(0.11, 0.07, 0.20) * exp(-radial * radial * 2.0) * 0.45;

    let hit_box = intersect_box(ro, rd, vec3<f32>(0.0), dims);
    if (hit_box.y < max(hit_box.x, 0.0)) {
        return vec4<f32>(bg, 1.0);
    }

    let t_enter = max(hit_box.x, 0.0);
    let t_exit = hit_box.y;

    let preset = cam.flags.x;
    let view_mode = cam.flags.y;
    let slice_axis = cam.flags.z;
    let skin_cp = cam.flags.w;
    let yaw = cam.sim_info.x;
    let pitch = cam.sim_info.y;
    let slice_pos = cam.sim_info.z;
    let vol_gain = cam.sim_info.w;
    let u0 = cam.cam_fwd.w;

    // 1. Sphere-trace analytical 3D obstacle SDF inside the tunnel box
    var t_obj = t_exit + 1.0;
    var hit_obj = false;
    var hit_mat = 0.0;
    {
        var t = t_enter;
        for (var i = 0; i < 96; i = i + 1) {
            let p = ro + rd * t;
            let res = sd_scene_mat(p, preset, yaw, pitch);
            let d_grid = res.x * BODY_SCALE;
            if (d_grid < 0.08) {
                t_obj = t;
                hit_obj = true;
                hit_mat = res.y;
                break;
            }
            t = t + max(d_grid * 0.85, 0.22);
            if (t > t_exit) {
                break;
            }
        }
    }

    // 2. Compute opaque surface shading for the cow / sphere / wing
    var surf_col = bg;
    if (hit_obj) {
        let p = ro + rd * t_obj;
        let n = calc_normal(p, preset, yaw, pitch);
        let ao = calc_ao(p, n, preset, yaw, pitch);
        let bp = world_to_body(p, yaw, pitch);

        // Base material albedo
        var albedo = vec3<f32>(0.90, 0.90, 0.93);
        var roughness = 0.55;
        if (preset == 0u) {
            // Holstein Cow procedural spots + anatomical details!
            let n1 = noise3(bp * 6.8 + vec3<f32>(1.7, 3.1, 0.9));
            let n2 = noise3(bp * 13.5 + vec3<f32>(5.2, 0.4, 2.8));
            let spot = smoothstep(0.49, 0.55, n1 * 0.72 + n2 * 0.28);
            let cow_white = vec3<f32>(0.93, 0.92, 0.90);
            let cow_black = vec3<f32>(0.11, 0.11, 0.15);
            albedo = mix(cow_white, cow_black, spot);
            if (hit_mat > 0.5 && hit_mat < 1.5) {
                albedo = vec3<f32>(0.88, 0.62, 0.66); // cute pink cow muzzle
                roughness = 0.4;
            } else if (hit_mat >= 1.5 && hit_mat < 2.5) {
                albedo = vec3<f32>(0.82, 0.76, 0.62); // bone horns
                roughness = 0.35;
            } else if (hit_mat >= 2.5 && hit_mat < 3.5) {
                albedo = vec3<f32>(0.14, 0.13, 0.16); // dark hooves
                roughness = 0.3;
            } else if (hit_mat >= 3.5 && hit_mat < 4.5) {
                albedo = vec3<f32>(0.90, 0.68, 0.72); // udder
            } else if (hit_mat >= 4.5) {
                albedo = vec3<f32>(0.12, 0.12, 0.15); // tail tuft
            }
        } else if (preset == 1u) {
            albedo = vec3<f32>(0.76, 0.78, 0.85);
            roughness = 0.28;
        } else {
            albedo = vec3<f32>(0.80, 0.82, 0.88);
            roughness = 0.25;
        }

        // Optional live aerodynamic surface Cp heatmap painted directly onto the cow!
        if (skin_cp != 0u) {
            // Sample fluid pressure 1.7 voxels off the surface along normal (clean boundary-layer Cp)
            let sample_p = clamp((p + n * 1.7) / dims, vec3<f32>(0.01), vec3<f32>(0.99));
            let cp = textureSampleLevel(post_tex, lin_sampler, sample_p, 0.0).w;
            let cp_col = palette_cp(cp * 2.1);
            // Keep subtle Holstein spot contrast visible underneath the Cp map!
            let lum = dot(albedo, vec3<f32>(0.3, 0.59, 0.11));
            albedo = mix(albedo, cp_col * (0.62 + 0.50 * lum), 0.78);
        }

        // 3-point Aurora studio lighting
        let l_key = normalize(vec3<f32>(-0.55, 0.78, 0.45));
        let l_fill = normalize(vec3<f32>(0.65, 0.25, -0.70));
        let v = -rd;
        let h_key = normalize(l_key + v);

        let diff_key = max(dot(n, l_key), 0.0);
        let diff_fill = max(dot(n, l_fill), 0.0);
        let spec = pow(max(dot(n, h_key), 0.0), mix(18.0, 64.0, 1.0 - roughness));
        let fres = pow(1.0 - max(dot(n, v), 0.0), 3.2);

        let ambient = mix(vec3<f32>(0.10, 0.12, 0.20), vec3<f32>(0.24, 0.20, 0.34), n.y * 0.5 + 0.5);
        surf_col = albedo * (ambient * 0.85 + vec3<f32>(1.0, 0.97, 0.94) * diff_key * 0.95 + vec3<f32>(0.44, 0.89, 0.76) * diff_fill * 0.28) * ao;
        surf_col = surf_col + vec3<f32>(0.95, 0.92, 1.0) * spec * 0.25;
        surf_col = surf_col + vec3<f32>(0.706, 0.510, 1.000) * fres * 0.38;
    }

    // 3. Optional 2D cross-section contour slice plane intersection
    var t_slice = -1.0;
    var slice_col = vec4<f32>(0.0);
    if (slice_axis != 0u) {
        var plane_val = 0.0;
        var ro_a = 0.0;
        var rd_a = 0.0;
        if (slice_axis == 1u) {
            plane_val = slice_pos * dims.z;
            ro_a = ro.z; rd_a = rd.z;
        } else if (slice_axis == 2u) {
            plane_val = slice_pos * dims.y;
            ro_a = ro.y; rd_a = rd.y;
        } else {
            plane_val = slice_pos * dims.x;
            ro_a = ro.x; rd_a = rd.x;
        }
        if (abs(rd_a) > 1e-5) {
            let ts = (plane_val - ro_a) / rd_a;
            if (ts > t_enter && ts < min(t_exit, t_obj)) {
                let ps = ro + rd * ts;
                if (ps.x >= 0.0 && ps.x <= dims.x && ps.y >= 0.0 && ps.y <= dims.y && ps.z >= 0.0 && ps.z <= dims.z) {
                    t_slice = ts;
                    let uvw = ps / dims;
                    slice_col = eval_slice_color(uvw, view_mode, u0);
                    // Crisp purple border around the slice plane
                    var bdist = 10.0;
                    if (slice_axis == 1u) {
                        bdist = min(min(ps.x, dims.x - ps.x), min(ps.y, dims.y - ps.y));
                    } else if (slice_axis == 2u) {
                        bdist = min(min(ps.x, dims.x - ps.x), min(ps.z, dims.z - ps.z));
                    } else {
                        bdist = min(min(ps.y, dims.y - ps.y), min(ps.z, dims.z - ps.z));
                    }
                    if (bdist < 0.7) {
                        slice_col = vec4<f32>(0.706, 0.510, 1.000, 0.75);
                    }
                }
            }
        }
    }

    // 4. Front-to-back 3D volumetric raymarch from t_enter to min(t_exit, t_obj)
    let t_max = min(t_exit, t_obj);
    let march_dist = max(t_max - t_enter, 0.0);
    let steps = 110;
    let dt = march_dist / f32(steps);

    // Subtle per-pixel jitter to eliminate slice banding
    let jitter = fract(sin(dot(in.pos.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453);

    var accum_rgb = vec3<f32>(0.0);
    var accum_a = 0.0;
    var slice_composited = false;

    // Front tunnel box edge decoration at entry
    {
        let p_in = ro + rd * (t_enter + 0.05);
        let dec = tunnel_decor(p_in, dims);
        accum_rgb = accum_rgb + dec.rgb * dec.a;
        accum_a = accum_a + dec.a;
    }

    if (march_dist > 0.05) {
        for (var i = 0; i < steps; i = i + 1) {
            if (accum_a > 0.96) {
                break;
            }
            let t = t_enter + (f32(i) + jitter) * dt;

            // Composite 2D slice plane at its exact depth!
            if (!slice_composited && t_slice > 0.0 && t >= t_slice) {
                let sa = slice_col.a * (1.0 - accum_a);
                accum_rgb = accum_rgb + slice_col.rgb * sa;
                accum_a = accum_a + sa;
                slice_composited = true;
            }

            let p = ro + rd * t;
            let uvw = p / dims;

            let post = textureSampleLevel(post_tex, lin_sampler, uvw, 0.0);
            let smoke = textureSampleLevel(smoke_tex, lin_sampler, uvw, 0.0);

            var sample_col = vec3<f32>(0.0);
            var sample_dens = 0.0;

            if (view_mode == 0u) {
                // View 0 (Default): 3D Smoke Ribbons + Q-Criterion Vortex Cores!
                let sr = smoke.r;
                let sg = smoke.g;
                let s_tot = sr + sg;
                // Q-criterion normalized by U0^2
                let q_norm = post.y / max(u0 * u0 * 0.011, 1e-6);
                let q_vis = smoothstep(0.08, 0.90, q_norm);

                let smoke_c = (vec3<f32>(0.74, 0.52, 1.00) * sr + vec3<f32>(0.42, 0.94, 0.78) * sg) / max(s_tot, 1e-4);
                let q_c = mix(vec3<f32>(0.88, 0.44, 1.00), vec3<f32>(1.00, 0.76, 0.48), smoothstep(0.25, 1.0, q_norm));

                let d_smoke = smoothstep(0.03, 0.72, s_tot) * 0.052 * vol_gain;
                let d_q = q_vis * 0.058 * vol_gain;
                sample_dens = d_smoke + d_q;
                if (sample_dens > 1e-5) {
                    sample_col = (smoke_c * d_smoke * 1.25 + q_c * d_q * 1.55) / sample_dens;
                }
            } else if (view_mode == 1u) {
                // View 1: Pure Q-Criterion 3D Vortex Cores (horseshoe, horn tips, leg wakes, wingtips!)
                let q_norm = post.y / max(u0 * u0 * 0.009, 1e-6);
                let q_vis = smoothstep(0.06, 0.85, q_norm);
                sample_dens = q_vis * 0.085 * vol_gain;
                sample_col = palette_vort(clamp(q_norm * 0.8 + 0.12, 0.0, 1.0)) * 1.35;
            } else if (view_mode == 2u) {
                // View 2: 3D Vorticity Magnitude |curl(u)|
                let v_norm = post.x / max(u0 * 0.28, 1e-4);
                let v_vis = smoothstep(0.14, 1.0, v_norm);
                sample_dens = v_vis * v_vis * 0.048 * vol_gain;
                sample_col = palette_vort(clamp(v_norm, 0.0, 1.0));
            } else if (view_mode == 3u) {
                // View 3: 3D Velocity Deficit (highlights wake bubble & acceleration!)
                let vel = textureSampleLevel(vel_rho_tex, lin_sampler, uvw, 0.0).xyz;
                let spd = length(vel) / max(u0, 1e-4);
                let deficit = clamp(1.0 - spd, 0.0, 1.0);
                let excess = clamp((spd - 1.12) * 2.5, 0.0, 1.0);
                let wake_vis = smoothstep(0.22, 0.85, deficit);
                sample_dens = (wake_vis * 0.032 + excess * 0.025) * vol_gain;
                sample_col = mix(vec3<f32>(0.706, 0.510, 1.0), vec3<f32>(0.439, 0.894, 0.761), excess / max(wake_vis + excess, 1e-4));
            } else {
                // View 4: 3D Pressure (Cp)
                let cp = post.w;
                let mag = smoothstep(0.18, 1.2, abs(cp));
                sample_dens = mag * 0.035 * vol_gain;
                sample_col = palette_cp(cp) * 1.15;
            }

            if (sample_dens > 1e-5) {
                let a = 1.0 - exp(-sample_dens * dt);
                let w = a * (1.0 - accum_a);
                accum_rgb = accum_rgb + sample_col * w;
                accum_a = accum_a + w;
            }
        }
    }

    // If slice was right at the end and wasn't hit inside the loop
    if (!slice_composited && t_slice > 0.0) {
        let sa = slice_col.a * (1.0 - accum_a);
        accum_rgb = accum_rgb + slice_col.rgb * sa;
        accum_a = accum_a + sa;
    }

    // Back tunnel box edge / floor decoration when ray misses the cow
    if (!hit_obj) {
        let p_out = ro + rd * (t_exit - 0.05);
        let dec = tunnel_decor(p_out, dims);
        let da = dec.a * (1.0 - accum_a);
        accum_rgb = accum_rgb + dec.rgb * da;
        accum_a = accum_a + da;
    }

    // Composite volumetric front over opaque cow / background
    var final_col = accum_rgb + surf_col * (1.0 - accum_a);

    // Gentle filmic ACES-ish tone map + slight gamma polish
    final_col = (final_col * (2.51 * final_col + 0.03)) / (final_col * (2.43 * final_col + 0.59) + 0.14);
    final_col = clamp(final_col, vec3<f32>(0.0), vec3<f32>(1.0));

    return vec4<f32>(final_col, 1.0);
}
