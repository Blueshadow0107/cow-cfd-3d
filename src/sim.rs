// Core 3D D3Q19 TRT LBM + Volumetric Raymarcher + HUD wgpu Engine.
// Runs interactively on a winit window OR headlessly via `--screenshot <path> --steps <N>`.

use bytemuck::{Pod, Zeroable};
use std::collections::VecDeque;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use wgpu::util::DeviceExt;

use crate::hud::{HUD_H, HUD_W, HudCanvas, HudState};

pub const NX: u32 = 160;
pub const NY: u32 = 80;
pub const NZ: u32 = 80;
pub const NCELLS: u64 = (NX as u64) * (NY as u64) * (NZ as u64);

const SDF_WGSL: &str = include_str!("shaders/sdf.wgsl");
const INIT_WGSL: &str = include_str!("shaders/lbm_init.wgsl");
const STEP_WGSL: &str = include_str!("shaders/lbm_step.wgsl");
const POST_WGSL: &str = include_str!("shaders/post.wgsl");
const RENDER_WGSL: &str = include_str!("shaders/render.wgsl");
const HUD_WGSL: &str = include_str!("shaders/hud.wgsl");

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct SimParams {
    pub u0: f32,
    pub nu: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub preset: u32,
    pub step: u32,
    pub write_fields: u32,
    pub measure_forces: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PostParams {
    pub u0: f32,
    pub dt_smoke: f32,
    pub smoke_decay: f32,
    pub time: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct CameraUniform {
    pub cam_pos: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub sim_info: [f32; 4],
    pub flags: [u32; 4],
}

pub struct OrbitCamera {
    pub target: [f32; 3],
    pub yaw: f32,   // radians around Y
    pub pitch: f32, // radians elevation
    pub dist: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: [68.0, 38.0, 40.0],
            yaw: 0.48,   // hero 3/4 FRONT-side angle showing snout, horns, chest & full 3D wake streaming right!
            pitch: 0.22,
            dist: 126.0,
        }
    }
}

impl OrbitCamera {
    pub fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        // Position relative to target (at yaw=0, camera sits at -X,+Z looking toward +X)
        let dir_to_cam = [-sy * cp, sp, cy * cp];
        let pos = [
            self.target[0] + dir_to_cam[0] * self.dist,
            self.target[1] + dir_to_cam[1] * self.dist,
            self.target[2] + dir_to_cam[2] * self.dist,
        ];
        let fwd = normalize([
            self.target[0] - pos[0],
            self.target[1] - pos[1],
            self.target[2] - pos[2],
        ]);
        let right = normalize(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        (pos, right, up, fwd)
    }
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / l, v[1] / l, v[2] / l]
}

pub struct SimConfig {
    pub preset: u32,      // 0=Cow, 1=Sphere, 2=Wing
    pub view_mode: u32,   // 0=Smoke+Q, 1=Q-Crit, 2=Vorticity, 3=Speed, 4=Cp
    pub slice_axis: u32,  // 0=Off, 1=Z, 2=Y, 3=X
    pub slice_pos: f32,   // 0.0..1.0
    pub skin_cp: bool,
    pub reynolds: f32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub vol_gain: f32,
    pub paused: bool,
    pub show_hud: bool,
    pub u0: f32,
    pub substeps: u32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            preset: 0,
            view_mode: 0,
            slice_axis: 0,
            slice_pos: 0.5,
            skin_cp: true,
            reynolds: 1400.0,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            vol_gain: 1.0,
            paused: false,
            show_hud: true,
            u0: 0.105,
            substeps: 5,
        }
    }
}

impl SimConfig {
    pub fn preset_name(&self) -> &'static str {
        match self.preset {
            1 => "SPHERE",
            2 => "NACA WING",
            _ => "COW",
        }
    }

    pub fn view_name(&self) -> &'static str {
        match self.view_mode {
            1 => "Q-CORES",
            2 => "VORTICITY",
            3 => "SPEED",
            4 => "PRESSURE",
            _ => "SMOKE+Q",
        }
    }

    pub fn slice_name(&self) -> String {
        match self.slice_axis {
            1 => format!("Z={:.0}%", self.slice_pos * 100.0),
            2 => format!("Y={:.0}%", self.slice_pos * 100.0),
            3 => format!("X={:.0}%", self.slice_pos * 100.0),
            _ => "OFF".to_string(),
        }
    }

    pub fn char_length(&self) -> f32 {
        match self.preset {
            1 => 24.0, // Sphere diameter
            2 => 31.0, // Wing chord
            _ => 46.0, // Cow length
        }
    }

    pub fn ref_area(&self) -> f32 {
        match self.preset {
            1 => std::f32::consts::PI * 12.0 * 12.0, // Sphere frontal area = 452.4
            2 => 31.0 * 44.0,                        // Wing planform area = 1364
            _ => {
                // Cow projected area blends from frontal (~315) to broadside (~740) with yaw
                let sy = self.yaw_deg.to_radians().sin().abs();
                let cy = self.yaw_deg.to_radians().cos().abs();
                315.0 * cy + 740.0 * sy
            }
        }
    }

    pub fn nu(&self) -> f32 {
        (self.u0 * self.char_length() / self.reynolds.max(80.0)).clamp(0.0012, 0.12)
    }
}

pub struct CfdEngine {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: SimConfig,
    pub camera: OrbitCamera,
    pub step_count: u32,
    pub ping: bool,
    pub smoke_ping: bool,
    pub sim_time: f32,

    // Live telemetry
    pub cd: f32,
    pub cl: f32,
    pub cy: f32,
    pub cd_hist: VecDeque<f32>,
    pub cl_hist: VecDeque<f32>,
    pub fps: f32,
    pub mlups: f32,

    // GPU buffers & pipelines
    sim_params_buf: wgpu::Buffer,
    post_params_buf: wgpu::Buffer,
    cam_buf: wgpu::Buffer,
    forces_buf: wgpu::Buffer,
    forces_read_buf: wgpu::Buffer,
    solid_stats_buf: wgpu::Buffer,

    init_pipeline: wgpu::ComputePipeline,
    init_bg: wgpu::BindGroup,

    step_pipeline: wgpu::ComputePipeline,
    step_bg_ab: wgpu::BindGroup,
    step_bg_ba: wgpu::BindGroup,

    post_pipeline: wgpu::ComputePipeline,
    post_bg_ab: wgpu::BindGroup,
    post_bg_ba: wgpu::BindGroup,

    render_pipeline: wgpu::RenderPipeline,
    render_bg_a: wgpu::BindGroup,
    render_bg_b: wgpu::BindGroup,

    hud_pipeline: wgpu::RenderPipeline,
    hud_tex: wgpu::Texture,
    hud_bg: wgpu::BindGroup,
    hud_canvas: HudCanvas,
}

impl CfdEngine {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        let config = SimConfig::default();

        // Storage buffers: f_a and f_b (19 * 1,024,000 * 4 bytes = 77.8 MB each)
        let f_bytes = 19 * NCELLS * 4;
        let f_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("f_a"),
            size: f_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let f_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("f_b"),
            size: f_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let solid_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("solid"),
            size: NCELLS * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let forces_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("forces"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let forces_read_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("forces_read"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let solid_stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("solid_stats"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let init_sim_params = SimParams {
            u0: config.u0,
            nu: config.nu(),
            yaw: 0.0,
            pitch: 0.0,
            preset: config.preset,
            step: 0,
            write_fields: 1,
            measure_forces: 0,
        };
        let sim_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim_params"),
            contents: bytemuck::bytes_of(&init_sim_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let post_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("post_params"),
            contents: bytemuck::bytes_of(&PostParams {
                u0: config.u0,
                dt_smoke: 4.5,
                smoke_decay: 0.992,
                time: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cam_uniform"),
            contents: bytemuck::bytes_of(&CameraUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // 3D Volume Textures (Rgba16Float: hardware trilinear filtering + storage write!)
        let vol_desc = |label| wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: NX,
                height: NY,
                depth_or_array_layers: NZ,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        };
        let vel_rho_tex = device.create_texture(&vol_desc("vel_rho_tex"));
        let post_tex = device.create_texture(&vol_desc("post_tex"));
        let smoke_a_tex = device.create_texture(&vol_desc("smoke_a_tex"));
        let smoke_b_tex = device.create_texture(&vol_desc("smoke_b_tex"));

        let vel_rho_view = vel_rho_tex.create_view(&Default::default());
        let post_view = post_tex.create_view(&Default::default());
        let smoke_a_view = smoke_a_tex.create_view(&Default::default());
        let smoke_b_view = smoke_b_tex.create_view(&Default::default());

        let lin_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lin_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // HUD 2D overlay texture
        let hud_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hud_tex"),
            size: wgpu::Extent3d {
                width: HUD_W,
                height: HUD_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let hud_view = hud_tex.create_view(&Default::default());

        // --- Shaders ---
        let init_src = format!("{SDF_WGSL}\n{INIT_WGSL}");
        let render_src = format!("{SDF_WGSL}\n{RENDER_WGSL}");

        let init_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lbm_init"),
            source: wgpu::ShaderSource::Wgsl(init_src.into()),
        });
        let step_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lbm_step"),
            source: wgpu::ShaderSource::Wgsl(STEP_WGSL.into()),
        });
        let post_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post"),
            source: wgpu::ShaderSource::Wgsl(POST_WGSL.into()),
        });
        let render_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render"),
            source: wgpu::ShaderSource::Wgsl(render_src.into()),
        });
        let hud_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hud"),
            source: wgpu::ShaderSource::Wgsl(HUD_WGSL.into()),
        });

        // --- Pipelines (using auto-derived bind group layouts for ultra-clean code!) ---
        let init_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("init_pipeline"),
            layout: None,
            module: &init_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let init_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("init_bg"),
            layout: &init_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sim_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: f_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: f_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: solid_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&vel_rho_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&smoke_a_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&smoke_b_view) },
                wgpu::BindGroupEntry { binding: 7, resource: solid_stats_buf.as_entire_binding() },
            ],
        });

        let step_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("step_pipeline"),
            layout: None,
            module: &step_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let step_bgl = step_pipeline.get_bind_group_layout(0);
        let mk_step_bg = |label, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &step_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: sim_params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: solid_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: forces_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&vel_rho_view) },
                ],
            })
        };
        let step_bg_ab = mk_step_bg("step_bg_ab", &f_a, &f_b);
        let step_bg_ba = mk_step_bg("step_bg_ba", &f_b, &f_a);

        let post_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("post_pipeline"),
            layout: None,
            module: &post_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let post_bgl = post_pipeline.get_bind_group_layout(0);
        let mk_post_bg = |label, s_in: &wgpu::TextureView, s_out: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &post_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: post_params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vel_rho_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(s_in) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&lin_sampler) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(s_out) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&post_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: solid_buf.as_entire_binding() },
                ],
            })
        };
        let post_bg_ab = mk_post_bg("post_bg_ab", &smoke_a_view, &smoke_b_view);
        let post_bg_ba = mk_post_bg("post_bg_ba", &smoke_b_view, &smoke_a_view);

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("render_pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &render_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let render_bgl = render_pipeline.get_bind_group_layout(0);
        let mk_render_bg = |label, smoke_v: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &render_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vel_rho_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&post_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(smoke_v) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&lin_sampler) },
                ],
            })
        };
        let render_bg_a = mk_render_bg("render_bg_a", &smoke_a_view);
        let render_bg_b = mk_render_bg("render_bg_b", &smoke_b_view);

        let hud_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hud_pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &hud_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &hud_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let hud_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hud_bg"),
            layout: &hud_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hud_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&lin_sampler) },
            ],
        });

        let mut engine = Self {
            device,
            queue,
            config,
            camera: OrbitCamera::default(),
            step_count: 0,
            ping: false,
            smoke_ping: false,
            sim_time: 0.0,
            cd: 0.0,
            cl: 0.0,
            cy: 0.0,
            cd_hist: VecDeque::with_capacity(140),
            cl_hist: VecDeque::with_capacity(140),
            fps: 60.0,
            mlups: 0.0,
            sim_params_buf,
            post_params_buf,
            cam_buf,
            forces_buf,
            forces_read_buf,
            solid_stats_buf,
            init_pipeline,
            init_bg,
            step_pipeline,
            step_bg_ab,
            step_bg_ba,
            post_pipeline,
            post_bg_ab,
            post_bg_ba,
            render_pipeline,
            render_bg_a,
            render_bg_b,
            hud_pipeline,
            hud_tex,
            hud_bg,
            hud_canvas: HudCanvas::new(),
        };
        engine.reset_sim();
        engine
    }

    pub fn reset_sim(&mut self) {
        self.step_count = 0;
        self.ping = false;
        self.smoke_ping = false;
        self.cd = 0.0;
        self.cl = 0.0;
        self.cy = 0.0;
        self.cd_hist.clear();
        self.cl_hist.clear();

        let p = SimParams {
            u0: self.config.u0,
            nu: self.config.nu(),
            yaw: self.config.yaw_deg.to_radians(),
            pitch: self.config.pitch_deg.to_radians(),
            preset: self.config.preset,
            step: 0,
            write_fields: 1,
            measure_forces: 0,
        };
        self.queue.write_buffer(&self.sim_params_buf, 0, bytemuck::bytes_of(&p));
        self.queue.write_buffer(&self.solid_stats_buf, 0, &[0u8; 16]);
        self.queue.write_buffer(&self.forces_buf, 0, &[0u8; 16]);

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut cpass = enc.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&self.init_pipeline);
            cpass.set_bind_group(0, &self.init_bg, &[]);
            cpass.dispatch_workgroups(NX / 8, NY / 4, NZ / 4);
        }
        self.queue.submit([enc.finish()]);
    }

    /// Run `substeps` LBM iterations + 1 post-processing/smoke pass.
    /// Optionally measures exact 3D momentum-exchange forces on the last substep.
    pub fn step_sim(&mut self, substeps: u32, read_forces: bool) {
        if substeps == 0 {
            return;
        }
        for i in 0..substeps {
            let is_last = i + 1 == substeps;
            let measure = is_last && read_forces;
            if measure {
                self.queue.write_buffer(&self.forces_buf, 0, &[0u8; 16]);
            }
            let p = SimParams {
                u0: self.config.u0,
                nu: self.config.nu(),
                yaw: self.config.yaw_deg.to_radians(),
                pitch: self.config.pitch_deg.to_radians(),
                preset: self.config.preset,
                step: self.step_count,
                write_fields: if is_last { 1 } else { 0 },
                measure_forces: if measure { 1 } else { 0 },
            };
            self.queue.write_buffer(&self.sim_params_buf, 0, bytemuck::bytes_of(&p));

            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut cpass = enc.begin_compute_pass(&Default::default());
                cpass.set_pipeline(&self.step_pipeline);
                cpass.set_bind_group(0, if self.ping { &self.step_bg_ba } else { &self.step_bg_ab }, &[]);
                cpass.dispatch_workgroups(NX / 8, NY / 4, NZ / 2);
            }
            if measure {
                enc.copy_buffer_to_buffer(&self.forces_buf, 0, &self.forces_read_buf, 0, 16);
            }
            self.queue.submit([enc.finish()]);
            self.ping = !self.ping;
            self.step_count += 1;
        }

        // Run post-processing (vorticity, Q-criterion, Cp, semi-Lagrangian 3D smoke)
        let post_p = PostParams {
            u0: self.config.u0,
            dt_smoke: (substeps as f32).min(6.0),
            smoke_decay: 0.997,
            time: self.sim_time,
        };
        self.queue.write_buffer(&self.post_params_buf, 0, bytemuck::bytes_of(&post_p));
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut cpass = enc.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&self.post_pipeline);
            cpass.set_bind_group(0, if self.smoke_ping { &self.post_bg_ba } else { &self.post_bg_ab }, &[]);
            cpass.dispatch_workgroups(NX / 8, NY / 4, NZ / 4);
        }
        self.queue.submit([enc.finish()]);
        self.smoke_ping = !self.smoke_ping;

        if read_forces {
            self.finish_force_readback();
        }
    }

    fn finish_force_readback(&mut self) {
        let slice = self.forces_read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(Ok(())) = rx.recv() {
            if let Ok(data) = slice.get_mapped_range() {
                let ints: &[i32] = bytemuck::cast_slice(&data);
                let fx = ints[0] as f32 / 65536.0;
                let fy = ints[1] as f32 / 65536.0;
                let fz = ints[2] as f32 / 65536.0;
                drop(data);
                self.forces_read_buf.unmap();

                let q_ref = 0.5 * self.config.u0 * self.config.u0 * self.config.ref_area();
                if q_ref > 1e-6 && self.step_count > 15 {
                    let raw_cd = (fx / q_ref).clamp(-2.0, 5.0);
                    let raw_cl = (fy / q_ref).clamp(-3.0, 3.0);
                    let raw_cy = (fz / q_ref).clamp(-3.0, 3.0);
                    if self.cd_hist.is_empty() {
                        self.cd = raw_cd;
                        self.cl = raw_cl;
                        self.cy = raw_cy;
                    } else {
                        // Gentle EMA smoothing against high-frequency acoustic slosh
                        self.cd = self.cd * 0.80 + raw_cd * 0.20;
                        self.cl = self.cl * 0.80 + raw_cl * 0.20;
                        self.cy = self.cy * 0.80 + raw_cy * 0.20;
                    }
                    if self.cd_hist.len() >= 140 {
                        self.cd_hist.pop_front();
                        self.cl_hist.pop_front();
                    }
                    self.cd_hist.push_back(self.cd);
                    self.cl_hist.push_back(self.cl);
                }
            } else {
                self.forces_read_buf.unmap();
            }
        }
    }

    pub fn update_hud(&mut self) {
        let state = HudState {
            preset_name: self.config.preset_name(),
            view_name: self.config.view_name(),
            slice_name: self.config.slice_name(),
            skin_cp: self.config.skin_cp,
            paused: self.config.paused,
            reynolds: self.config.reynolds,
            yaw_deg: self.config.yaw_deg,
            pitch_deg: self.config.pitch_deg,
            cd: self.cd,
            cl: self.cl,
            cy: self.cy,
            fps: self.fps,
            mlups: self.mlups,
            step: self.step_count,
            show_hud: self.config.show_hud,
            cd_hist: self.cd_hist.clone(),
            cl_hist: self.cl_hist.clone(),
        };
        self.hud_canvas.render(&state);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.hud_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.hud_canvas.pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(HUD_W * 4),
                rows_per_image: Some(HUD_H),
            },
            wgpu::Extent3d {
                width: HUD_W,
                height: HUD_H,
                depth_or_array_layers: 1,
            },
        );
    }

    pub fn render_to_view(&mut self, view: &wgpu::TextureView, width: u32, height: u32) {
        let (pos, right, up, fwd) = self.camera.basis();
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let fov_tan = (42.0_f32.to_radians() * 0.5).tan();
        let cam_u = CameraUniform {
            cam_pos: [pos[0], pos[1], pos[2], fov_tan],
            cam_right: [right[0], right[1], right[2], aspect],
            cam_up: [up[0], up[1], up[2], self.sim_time],
            cam_fwd: [fwd[0], fwd[1], fwd[2], self.config.u0],
            sim_info: [
                self.config.yaw_deg.to_radians(),
                self.config.pitch_deg.to_radians(),
                self.config.slice_pos,
                self.config.vol_gain,
            ],
            flags: [
                self.config.preset,
                self.config.view_mode,
                self.config.slice_axis,
                if self.config.skin_cp { 1 } else { 0 },
            ],
        };
        self.queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_u));

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_rpass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.04, g: 0.045, b: 0.07, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.render_pipeline);
            // Note: smoke_ping flipped after post_pass, so latest smoke is in B if smoke_ping==true, else A
            rpass.set_bind_group(0, if self.smoke_ping { &self.render_bg_b } else { &self.render_bg_a }, &[]);
            rpass.draw(0..3, 0..1);

            if self.config.show_hud {
                rpass.set_pipeline(&self.hud_pipeline);
                rpass.set_bind_group(0, &self.hud_bg, &[]);
                rpass.draw(0..3, 0..1);
            }
        }
        self.queue.submit([enc.finish()]);
    }

    pub fn save_offscreen_png(&mut self, path: &Path, width: u32, height: u32) -> Result<(), String> {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("snap_tex"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        self.update_hud();
        self.render_to_view(&view, width, height);

        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = ((unpadded_bpr + align - 1) / align) * align;
        let read_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snap_read_buf"),
            size: (padded_bpr * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &read_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        self.queue.submit([enc.finish()]);

        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;

        let mapped = slice.get_mapped_range().map_err(|e| format!("{e:?}"))?;
        let mut raw = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height {
            let start = (row * padded_bpr) as usize;
            raw.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
        }
        drop(mapped);
        read_buf.unmap();

        let file = File::create(path).map_err(|e| e.to_string())?;
        let mut enc_png = png::Encoder::new(BufWriter::new(file), width, height);
        enc_png.set_color(png::ColorType::Rgba);
        enc_png.set_depth(png::BitDepth::Eight);
        let mut writer = enc_png.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(&raw).map_err(|e| e.to_string())?;
        Ok(())
    }
}
