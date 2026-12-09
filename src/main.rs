mod hud;
mod sim;

use sim::{CfdEngine, NCELLS};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--screenshot") {
        let out_path = PathBuf::from(args.get(pos + 1).expect("--screenshot requires a path"));
        let steps: u32 = args
            .iter()
            .position(|a| a == "--steps")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(450);
        let preset: u32 = args
            .iter()
            .position(|a| a == "--preset")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let view_mode: u32 = args
            .iter()
            .position(|a| a == "--view")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let slice_axis: u32 = args
            .iter()
            .position(|a| a == "--slice")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let pitch_deg: f32 = args
            .iter()
            .position(|a| a == "--pitch")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        run_headless(out_path, steps, preset, view_mode, slice_axis, pitch_deg);
        return;
    }

    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("event loop error");
}

fn create_device(instance: &wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> (wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: surface,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("no Vulkan/GPU adapter found");
    let info = adapter.get_info();
    eprintln!("[cow-cfd-3d] GPU: {} ({:?})", info.name, info.backend);

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("cow-cfd-3d-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("failed to request wgpu device");
    (adapter, device, queue)
}

fn run_headless(out_path: PathBuf, steps: u32, preset: u32, view_mode: u32, slice_axis: u32, pitch_deg: f32) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let (_adapter, device, queue) = create_device(&instance, None);
    let mut engine = CfdEngine::new(device, queue, wgpu::TextureFormat::Rgba8Unorm);
    engine.config.preset = preset;
    engine.config.view_mode = view_mode;
    engine.config.slice_axis = slice_axis;
    engine.config.pitch_deg = pitch_deg;
    engine.reset_sim();

    let t0 = Instant::now();
    let chunk = 5u32;
    let chunks = (steps + chunk - 1) / chunk;
    for c in 0..chunks {
        let measure = (c % 2 == 0) || (c + 1 == chunks);
        engine.sim_time += 0.016;
        engine.step_sim(chunk, measure);
    }
    let dt = t0.elapsed().as_secs_f32().max(1e-4);
    engine.mlups = (engine.step_count as f64 * NCELLS as f64 / 1e6 / dt as f64) as f32;
    engine.fps = 60.0;

    eprintln!(
        "[headless] preset={} steps={} elapsed={:.2}s ({:.1} MLUPS) CD={:+.3} CL={:+.3} CY={:+.3}",
        engine.config.preset_name(),
        engine.step_count,
        dt,
        engine.mlups,
        engine.cd,
        engine.cl,
        engine.cy
    );

    engine
        .save_offscreen_png(&out_path, 1280, 720)
        .expect("failed to save screenshot PNG");
    eprintln!("[headless] saved {}", out_path.display());
}

struct GpuWindow {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surf_cfg: wgpu::SurfaceConfiguration,
    engine: CfdEngine,
    last_frame: Instant,
    frame_idx: u64,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    snap_counter: u32,
}

#[derive(Default)]
struct App {
    gpu: Option<GpuWindow>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("3D Cow Wind Tunnel — D3Q19 TRT LBM (Rust + wgpu)")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(window.clone()).expect("create surface");
        let (adapter, device, queue) = create_device(&instance, Some(&surface));

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
            .unwrap_or(caps.formats[0]);
        let size = window.inner_size();
        let surf_cfg = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surf_cfg);

        let mut engine = CfdEngine::new(device, queue, format);
        engine.update_hud();

        self.gpu = Some(GpuWindow {
            window,
            surface,
            surf_cfg,
            engine,
            last_frame: Instant::now(),
            frame_idx: 0,
            dragging: false,
            last_cursor: None,
            snap_counter: 0,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(g) = self.gpu.as_mut() else { return };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    g.surf_cfg.width = new_size.width;
                    g.surf_cfg.height = new_size.height;
                    g.surface.configure(&g.engine.device, &g.surf_cfg);
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                g.dragging = state == ElementState::Pressed;
                if !g.dragging {
                    g.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if g.dragging {
                    if let Some((lx, ly)) = g.last_cursor {
                        let dx = (position.x - lx) as f32;
                        let dy = (position.y - ly) as f32;
                        g.engine.camera.yaw -= dx * 0.007;
                        g.engine.camera.pitch = (g.engine.camera.pitch + dy * 0.006).clamp(-1.35, 1.35);
                    }
                    g.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.03,
                };
                g.engine.camera.dist = (g.engine.camera.dist * (1.0 - scroll * 0.09)).clamp(48.0, 280.0);
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                let PhysicalKey::Code(code) = event.physical_key else { return };
                let mut need_reset = false;
                let mut need_hud = true;
                match code {
                    KeyCode::Escape => event_loop.exit(),
                    KeyCode::Digit1 => { g.engine.config.preset = 0; g.engine.config.pitch_deg = 0.0; need_reset = true; }
                    KeyCode::Digit2 => { g.engine.config.preset = 1; g.engine.config.pitch_deg = 0.0; need_reset = true; }
                    KeyCode::Digit3 => { g.engine.config.preset = 2; g.engine.config.pitch_deg = 12.0; need_reset = true; }
                    KeyCode::KeyV => { g.engine.config.view_mode = (g.engine.config.view_mode + 1) % 5; }
                    KeyCode::KeyC => { g.engine.config.skin_cp = !g.engine.config.skin_cp; }
                    KeyCode::KeyX => { g.engine.config.slice_axis = (g.engine.config.slice_axis + 1) % 4; }
                    KeyCode::BracketLeft => { g.engine.config.slice_pos = (g.engine.config.slice_pos - 0.03).clamp(0.05, 0.95); }
                    KeyCode::BracketRight => { g.engine.config.slice_pos = (g.engine.config.slice_pos + 0.03).clamp(0.05, 0.95); }
                    KeyCode::KeyQ => { g.engine.config.yaw_deg = (g.engine.config.yaw_deg - 10.0).clamp(-90.0, 90.0); need_reset = true; }
                    KeyCode::KeyE => { g.engine.config.yaw_deg = (g.engine.config.yaw_deg + 10.0).clamp(-90.0, 90.0); need_reset = true; }
                    KeyCode::KeyW => { g.engine.config.pitch_deg = (g.engine.config.pitch_deg + 4.0).clamp(-24.0, 28.0); need_reset = true; }
                    KeyCode::KeyS => { g.engine.config.pitch_deg = (g.engine.config.pitch_deg - 4.0).clamp(-24.0, 28.0); need_reset = true; }
                    KeyCode::ArrowUp => { g.engine.config.reynolds = (g.engine.config.reynolds * 1.25).clamp(200.0, 5000.0); }
                    KeyCode::ArrowDown => { g.engine.config.reynolds = (g.engine.config.reynolds / 1.25).clamp(200.0, 5000.0); }
                    KeyCode::Minus => { g.engine.config.vol_gain = (g.engine.config.vol_gain * 0.85).clamp(0.3, 3.0); }
                    KeyCode::Equal => { g.engine.config.vol_gain = (g.engine.config.vol_gain * 1.18).clamp(0.3, 3.0); }
                    KeyCode::Space => { g.engine.config.paused = !g.engine.config.paused; }
                    KeyCode::KeyR => { g.engine.camera = Default::default(); need_reset = true; }
                    KeyCode::KeyH => { g.engine.config.show_hud = !g.engine.config.show_hud; }
                    KeyCode::KeyP => {
                        g.snap_counter += 1;
                        let p = PathBuf::from(format!("/tmp/cow-cfd-3d-{:02}.png", g.snap_counter));
                        match g.engine.save_offscreen_png(&p, 1280, 720) {
                            Ok(()) => eprintln!("[snap] saved {}", p.display()),
                            Err(e) => eprintln!("[snap] error: {e}"),
                        }
                    }
                    _ => { need_hud = false; }
                }
                if need_reset {
                    g.engine.reset_sim();
                }
                if need_hud {
                    g.engine.update_hud();
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - g.last_frame).as_secs_f32().clamp(0.001, 0.25);
                g.last_frame = now;
                let inst_fps = 1.0 / dt;
                g.engine.fps = g.engine.fps * 0.90 + inst_fps * 0.10;
                g.engine.sim_time += dt;

                if !g.engine.config.paused {
                    let sub = g.engine.config.substeps;
                    let measure = g.frame_idx % 4 == 0;
                    g.engine.step_sim(sub, measure);
                    let inst_mlups = (sub as f32 * NCELLS as f32 / 1e6) / dt;
                    g.engine.mlups = g.engine.mlups * 0.90 + inst_mlups * 0.10;
                }

                if g.frame_idx % 4 == 0 {
                    g.engine.update_hud();
                }
                g.frame_idx += 1;

                match g.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                        let view = frame.texture.create_view(&Default::default());
                        g.engine.render_to_view(&view, g.surf_cfg.width, g.surf_cfg.height);
                        g.engine.queue.present(frame);
                    }
                    wgpu::CurrentSurfaceTexture::Outdated => {
                        g.surface.configure(&g.engine.device, &g.surf_cfg);
                    }
                    _ => {}
                }
                g.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(g) = &self.gpu {
            g.window.request_redraw();
        }
    }
}
