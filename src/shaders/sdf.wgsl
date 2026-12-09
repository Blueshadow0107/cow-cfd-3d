// Shared 3D analytical SDF for Cow (Bos taurus), Sphere, and Finite NACA 2412 Wing.
// Included via string concatenation into both voxelizer (lbm_init) and 3D raymarcher.

const NX: u32 = 160u;
const NY: u32 = 80u;
const NZ: u32 = 80u;
const NCELLS: u32 = 1024000u; // 160 * 80 * 80

// Body placement in lattice coordinates (Y-up, wind blows +X)
// Cow sits at x = 52 (about 1/3 down the tunnel), y = 36, z = 40, scale = 52 cells per unit length.
const BODY_CENTER: vec3<f32> = vec3<f32>(52.0, 38.0, 40.0);
const BODY_SCALE: f32 = 50.0;

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn sd_sphere(p: vec3<f32>, c: vec3<f32>, r: f32) -> f32 {
    return length(p - c) - r;
}

fn sd_ellipsoid(p: vec3<f32>, c: vec3<f32>, r: vec3<f32>) -> f32 {
    let q = p - c;
    let k0 = length(q / r);
    let k1 = length(q / (r * r));
    if (k0 < 1e-6) {
        return -min(r.x, min(r.y, r.z));
    }
    return k0 * (k0 - 1.0) / max(k1, 1e-6);
}

fn sd_capsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

fn sd_tapered_capsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, ra: f32, rb: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h) - mix(ra, rb, h);
}

fn world_to_body(pos_grid: vec3<f32>, yaw: f32, pitch: f32) -> vec3<f32> {
    var p = (pos_grid - BODY_CENTER) / BODY_SCALE;
    // Rotate by -yaw around Y, then +pitch around Z (so +pitch pitches nose/leading-edge UP into +X wind!)
    let cy = cos(-yaw);
    let sy = sin(-yaw);
    let p1 = vec3<f32>(cy * p.x + sy * p.z, p.y, -sy * p.x + cy * p.z);
    let cp = cos(pitch);
    let sp = sin(pitch);
    return vec3<f32>(cp * p1.x - sp * p1.y, sp * p1.x + cp * p1.y, p1.z);
}

// Sculpted 3D Holstein Cow facing -X (into +X wind), Y-up, symmetric across Z=0.
// Returns (signed_distance, material_hint):
//   0 = body (Holstein spots), 1 = muzzle/nose, 2 = horns, 3 = hooves, 4 = udder, 5 = tail tuft
fn sd_cow_mat(p: vec3<f32>) -> vec2<f32> {
    let q = vec3<f32>(p.x, p.y, abs(p.z));

    // --- Torso: barrel chest + ribcage + slightly drooping belly + rump + withers ---
    let chest = sd_ellipsoid(p, vec3<f32>(-0.18, 0.04, 0.0), vec3<f32>(0.18, 0.145, 0.135));
    let barrel = sd_ellipsoid(p, vec3<f32>(0.05, 0.015, 0.0), vec3<f32>(0.25, 0.165, 0.155));
    let rump = sd_ellipsoid(p, vec3<f32>(0.25, 0.05, 0.0), vec3<f32>(0.15, 0.14, 0.135));
    let withers = sd_ellipsoid(p, vec3<f32>(-0.18, 0.145, 0.0), vec3<f32>(0.11, 0.075, 0.09));
    var body = smin(chest, barrel, 0.07);
    body = smin(body, rump, 0.07);
    body = smin(body, withers, 0.06);

    // --- Neck & dewlap ---
    let neck = sd_tapered_capsule(p, vec3<f32>(-0.22, 0.07, 0.0), vec3<f32>(-0.37, 0.14, 0.0), 0.105, 0.072);
    let dewlap = sd_tapered_capsule(p, vec3<f32>(-0.23, -0.02, 0.0), vec3<f32>(-0.36, 0.07, 0.0), 0.055, 0.032);
    body = smin(body, neck, 0.055);
    body = smin(body, dewlap, 0.04);

    // --- Head & broad cow snout ---
    let skull = sd_ellipsoid(p, vec3<f32>(-0.40, 0.165, 0.0), vec3<f32>(0.095, 0.078, 0.072));
    let bridge = sd_tapered_capsule(p, vec3<f32>(-0.41, 0.16, 0.0), vec3<f32>(-0.50, 0.105, 0.0), 0.064, 0.048);
    let muzzle = sd_ellipsoid(p, vec3<f32>(-0.525, 0.09, 0.0), vec3<f32>(0.052, 0.048, 0.060));
    body = smin(body, skull, 0.04);
    body = smin(body, bridge, 0.035);
    let body_and_muzzle = smin(body, muzzle, 0.025);

    // --- Floppy ears (symmetric in Z) ---
    let ear = sd_tapered_capsule(q, vec3<f32>(-0.36, 0.19, 0.062), vec3<f32>(-0.33, 0.165, 0.145), 0.026, 0.015);
    var d = smin(body_and_muzzle, ear, 0.016);

    // --- Twin curved horns (symmetric in Z) ---
    let horn1 = sd_tapered_capsule(q, vec3<f32>(-0.37, 0.22, 0.048), vec3<f32>(-0.36, 0.27, 0.105), 0.022, 0.015);
    let horn2 = sd_tapered_capsule(q, vec3<f32>(-0.36, 0.27, 0.105), vec3<f32>(-0.39, 0.325, 0.092), 0.015, 0.006);
    let horns = smin(horn1, horn2, 0.012);

    // --- 4 Legs + hooves (symmetric in Z) ---
    // Front legs: shoulder -> knee -> fetlock -> hoof
    let fl_upper = sd_tapered_capsule(q, vec3<f32>(-0.19, -0.02, 0.088), vec3<f32>(-0.20, -0.17, 0.092), 0.048, 0.030);
    let fl_lower = sd_tapered_capsule(q, vec3<f32>(-0.20, -0.17, 0.092), vec3<f32>(-0.21, -0.31, 0.092), 0.028, 0.024);
    let fl_hoof = sd_ellipsoid(q, vec3<f32>(-0.218, -0.325, 0.092), vec3<f32>(0.034, 0.022, 0.026));

    // Hind legs: hip -> hock (angled slightly back) -> hoof
    let hl_upper = sd_tapered_capsule(q, vec3<f32>(0.24, 0.01, 0.092), vec3<f32>(0.29, -0.15, 0.095), 0.056, 0.033);
    let hl_lower = sd_tapered_capsule(q, vec3<f32>(0.29, -0.15, 0.095), vec3<f32>(0.255, -0.31, 0.094), 0.030, 0.024);
    let hl_hoof = sd_ellipsoid(q, vec3<f32>(0.248, -0.325, 0.094), vec3<f32>(0.034, 0.022, 0.026));

    let legs = min(smin(fl_upper, fl_lower, 0.015), smin(hl_upper, hl_lower, 0.018));
    let hooves = min(fl_hoof, hl_hoof);

    d = smin(d, legs, 0.032);
    d = smin(d, hooves, 0.008);
    d = smin(d, horns, 0.012);

    // --- Udder ---
    let udder = sd_ellipsoid(p, vec3<f32>(0.15, -0.135, 0.0), vec3<f32>(0.072, 0.052, 0.062));
    d = smin(d, udder, 0.024);

    // --- Tail + tuft ---
    let tail1 = sd_tapered_capsule(p, vec3<f32>(0.37, 0.09, 0.0), vec3<f32>(0.425, -0.02, 0.005), 0.022, 0.013);
    let tail2 = sd_tapered_capsule(p, vec3<f32>(0.425, -0.02, 0.005), vec3<f32>(0.435, -0.17, 0.018), 0.013, 0.011);
    let tuft = sd_ellipsoid(p, vec3<f32>(0.44, -0.20, 0.02), vec3<f32>(0.022, 0.042, 0.022));
    let tail = smin(tail1, tail2, 0.012);
    d = smin(d, tail, 0.015);
    d = smin(d, tuft, 0.010);

    // Determine surface material id for shading
    var mat = 0.0;
    if (muzzle < d + 0.014) { mat = 1.0; }
    if (horns < d + 0.010) { mat = 2.0; }
    if (hooves < d + 0.010) { mat = 3.0; }
    if (udder < d + 0.012) { mat = 4.0; }
    if (tuft < d + 0.010) { mat = 5.0; }

    return vec2<f32>(d, mat);
}

// 3D Sphere benchmark preset (R = 0.24 => D = 24 cells)
fn sd_sphere_preset(p: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(length(p) - 0.24, 0.0);
}

// 3D Finite NACA 2412 Wing (chord = 0.60, half-span = 0.42, rounded tips!)
fn sd_wing_preset(p: vec3<f32>) -> vec2<f32> {
    let chord = 0.62;
    let half_span = 0.44;
    let xc = clamp(p.x / chord + 0.35, 0.0, 1.0);
    // NACA 2412 camber (m=0.02, p=0.4) & thickness (t=0.14 for crisp 3D grid resolution)
    var yc = 0.0;
    if (xc < 0.4) {
        yc = (0.02 / 0.16) * (0.8 * xc - xc * xc);
    } else {
        yc = (0.02 / 0.36) * (0.2 + 0.8 * xc - xc * xc);
    }
    let yt = 5.0 * 0.14 * (
        0.2969 * sqrt(max(xc, 1e-5))
        - 0.1260 * xc
        - 0.3516 * xc * xc
        + 0.2843 * xc * xc * xc
        - 0.1015 * xc * xc * xc * xc
    );
    let dx = max(abs(p.x / chord + 0.35 - 0.5) - 0.5, 0.0) * chord;
    let dy = abs(p.y / chord - yc) - yt;
    let d2d = select(max(dx, dy * chord), length(vec2<f32>(dx, max(dy * chord, 0.0))), dx > 0.0);
    // Extrude along Z with rounded wingtips
    let dz = abs(p.z) - half_span;
    let d3d = min(max(d2d, dz), 0.0) + length(max(vec2<f32>(d2d, dz), vec2<f32>(0.0)));
    return vec2<f32>(d3d - 0.008, 0.0);
}

fn sd_scene_mat(pos_grid: vec3<f32>, preset: u32, yaw: f32, pitch: f32) -> vec2<f32> {
    let p = world_to_body(pos_grid, yaw, pitch);
    if (preset == 1u) {
        return sd_sphere_preset(p);
    } else if (preset == 2u) {
        return sd_wing_preset(p);
    }
    return sd_cow_mat(p);
}

fn sd_scene(pos_grid: vec3<f32>, preset: u32, yaw: f32, pitch: f32) -> f32 {
    return sd_scene_mat(pos_grid, preset, yaw, pitch).x;
}
