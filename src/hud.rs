// Minimal Aurora Glass HUD rasterizer (zero extra crates!).
// Renders translucent dark-slate glass cards, #b482ff purple + #70e4c2 teal accents,
// crisp 5x7 bitmap monospace text (2x scaled), and a live CD/CL sparkline.

use std::collections::VecDeque;

pub const HUD_W: u32 = 1280;
pub const HUD_H: u32 = 720;

pub struct HudState {
    pub preset_name: &'static str,
    pub view_name: &'static str,
    pub slice_name: String,
    pub skin_cp: bool,
    pub paused: bool,
    pub reynolds: f32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub cd: f32,
    pub cl: f32,
    pub cy: f32,
    pub fps: f32,
    pub mlups: f32,
    pub step: u32,
    pub show_hud: bool,
    pub cd_hist: VecDeque<f32>,
    pub cl_hist: VecDeque<f32>,
}

pub struct HudCanvas {
    pub pixels: Vec<u8>,
}

impl HudCanvas {
    pub fn new() -> Self {
        Self {
            pixels: vec![0u8; (HUD_W * HUD_H * 4) as usize],
        }
    }

    pub fn clear(&mut self) {
        self.pixels.fill(0);
    }

    #[inline]
    fn blend_px(&mut self, x: i32, y: i32, col: [u8; 4]) {
        if x < 0 || y < 0 || x >= HUD_W as i32 || y >= HUD_H as i32 || col[3] == 0 {
            return;
        }
        let i = ((y as u32 * HUD_W + x as u32) * 4) as usize;
        let sa = col[3] as f32 / 255.0;
        let da = self.pixels[i + 3] as f32 / 255.0;
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 1e-5 {
            return;
        }
        for c in 0..3 {
            let sc = col[c] as f32 / 255.0;
            let dc = self.pixels[i + c] as f32 / 255.0;
            let oc = (sc * sa + dc * da * (1.0 - sa)) / out_a;
            self.pixels[i + c] = (oc.clamp(0.0, 1.0) * 255.0) as u8;
        }
        self.pixels[i + 3] = (out_a.clamp(0.0, 1.0) * 255.0) as u8;
    }

    fn fill_rounded_rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, r: i32, fill: [u8; 4], border: [u8; 4]) {
        let rf = r as f32;
        for y in y0..(y0 + h) {
            for x in x0..(x0 + w) {
                let lx = (x - x0) as f32 + 0.5;
                let ly = (y - y0) as f32 + 0.5;
                let dx = (rf - lx).max(0.0).max(lx - (w as f32 - rf));
                let dy = (rf - ly).max(0.0).max(ly - (h as f32 - rf));
                let dist = (dx * dx + dy * dy).sqrt() - rf;
                if dist <= 0.0 {
                    if dist >= -1.2 {
                        self.blend_px(x, y, border);
                    } else {
                        self.blend_px(x, y, fill);
                    }
                }
            }
        }
    }

    fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut x = x0;
        let mut y = y0;
        loop {
            self.blend_px(x, y, col);
            self.blend_px(x, y + 1, col);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    fn draw_text(&mut self, x: i32, y: i32, scale: i32, text: &str, col: [u8; 4]) {
        let mut cx = x;
        for ch in text.chars() {
            let g = glyph_5x7(ch);
            for row in 0..7 {
                let bits = g[row];
                for bit in 0..5 {
                    if (bits >> (4 - bit)) & 1 != 0 {
                        for sy in 0..scale {
                            for sx in 0..scale {
                                self.blend_px(cx + bit * scale + sx, y + row as i32 * scale + sy, col);
                            }
                        }
                    }
                }
            }
            cx += 6 * scale;
        }
    }

    pub fn render(&mut self, s: &HudState) {
        self.clear();
        if !s.show_hud {
            return;
        }

        // Aurora Glass tokens (#b482ff purple, #70e4c2 teal, translucent dark slate)
        let glass = [14, 16, 25, 192];
        let border_purple = [180, 130, 255, 86];
        let border_subtle = [180, 130, 255, 48];
        let txt_primary = [240, 240, 248, 255];
        let txt_muted = [165, 168, 190, 235];
        let purple = [180, 130, 255, 255];
        let teal = [112, 228, 194, 255];
        let coral = [245, 128, 140, 255];

        // --- Top-left: Telemetry & Sparkline Card ---
        self.fill_rounded_rect(18, 18, 344, 198, 12, glass, border_purple);
        self.draw_text(32, 30, 2, "3D COW WIND TUNNEL", purple);
        self.draw_text(258, 33, 1, "D3Q19 TRT", teal);

        let body_line = format!("BODY: {}   VIEW: {}", s.preset_name, s.view_name);
        self.draw_text(32, 54, 1, &body_line, txt_muted);

        let params_line = format!(
            "RE {:.0}  YAW {:+.0}  PITCH {:+.0}  CP:{}",
            s.reynolds,
            s.yaw_deg,
            s.pitch_deg,
            if s.skin_cp { "ON" } else { "OFF" }
        );
        self.draw_text(32, 68, 1, &params_line, txt_muted);

        // Live aerodynamic force readouts
        let cd_str = format!("CD {:+.2}", s.cd);
        let cl_str = format!("CL {:+.2}", s.cl);
        let cy_str = format!("CY {:+.2}", s.cy);
        self.draw_text(32, 86, 2, &cd_str, purple);
        self.draw_text(148, 86, 2, &cl_str, teal);
        self.draw_text(262, 86, 1, &cy_str, txt_muted);

        // Sparkline box
        let sx = 32;
        let sy = 112;
        let sw = 314;
        let sh = 66;
        self.fill_rounded_rect(sx, sy, sw, sh, 8, [9, 11, 18, 200], border_subtle);

        // Zero line for CL/CD
        let zero_y = sy + (sh as f32 * 0.72) as i32;
        for gx in (sx + 6..sx + sw - 6).step_by(6) {
            self.blend_px(gx, zero_y, [120, 124, 150, 90]);
        }

        // Plot CD (purple) and CL (teal)
        let n = s.cd_hist.len().max(2);
        let map_y = |v: f32| -> i32 {
            // Range [-0.8 .. 2.2]
            let norm = ((v + 0.8) / 3.0).clamp(0.0, 1.0);
            sy + sh - 6 - (norm * (sh - 12) as f32) as i32
        };
        if s.cd_hist.len() >= 2 {
            for i in 1..s.cd_hist.len() {
                let x0 = sx + 6 + ((i - 1) as f32 / (n - 1) as f32 * (sw - 12) as f32) as i32;
                let x1 = sx + 6 + (i as f32 / (n - 1) as f32 * (sw - 12) as f32) as i32;
                self.draw_line(x0, map_y(s.cd_hist[i - 1]), x1, map_y(s.cd_hist[i]), purple);
                self.draw_line(x0, map_y(s.cl_hist[i - 1]), x1, map_y(s.cl_hist[i]), teal);
            }
        }
        self.draw_text(sx + sw - 46, sy + 6, 1, "CD", purple);
        self.draw_text(sx + sw - 24, sy + 6, 1, "CL", teal);

        // Status footer inside card
        let status = if s.paused {
            format!("PAUSED   STEP {}   SLICE {}", s.step, s.slice_name)
        } else {
            format!(
                "{:.0} FPS  {:.0} MLUPS  STEP {}  {}",
                s.fps, s.mlups, s.step, s.slice_name
            )
        };
        self.draw_text(32, 190, 1, &status, if s.paused { coral } else { txt_muted });

        // --- Bottom-left: Compact Hotkey Strip ---
        self.fill_rounded_rect(18, HUD_H as i32 - 58, 790, 40, 10, glass, border_subtle);
        self.draw_text(
            30,
            HUD_H as i32 - 48,
            1,
            "DRAG:ORBIT  SCROLL:ZOOM  1/2/3:COW/SPHERE/WING  V:VIEW  C:SKIN CP  X:SLICE  [/]:SCRUB",
            txt_primary,
        );
        self.draw_text(
            30,
            HUD_H as i32 - 32,
            1,
            "Q/E:YAW  W/S:PITCH  UP/DN:RE  -/=:GAIN  SPACE:PAUSE  R:RESET  P:SNAP  H:HUD",
            txt_muted,
        );
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        _ => [0; 7],
    }
}
