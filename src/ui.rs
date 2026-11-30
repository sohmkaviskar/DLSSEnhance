use crate::depth::{self, DepthShape};
use crate::grade::{apply_grade, GradeParams};
use crate::harness::{self, NrSettings};
use crate::image_io::{load_image_rgba8, save_rgba8};
use crate::presets::{self, SavedPreset};
use crate::scaling::{
    downsample_filter, reconstruct_rgb_residual, resize_rgba8, scaled_dimensions,
    upsample_filter, DownsampleFilter, ScaleReconstruction, ScalingConfig, ScalingDomain,
    UpsampleFilter,
};
use crate::upscale::{self, UpscaleMode};
use crate::video;
use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, Mesh, Pos2, Rect, RichText, Stroke, TextureHandle,
    TextureOptions, Vec2,
};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

// Apple-inspired dark studio palette
const BG_CANVAS: Color32 = Color32::from_rgb(20, 20, 22);
const BG_PANEL: Color32 = Color32::from_rgb(28, 28, 31);
const BG_SURFACE: Color32 = Color32::from_rgb(38, 38, 42);
const BORDER_HAIRLINE: Color32 = Color32::from_rgb(52, 52, 58);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(245, 245, 247);
const TEXT_SECONDARY: Color32 = Color32::from_rgb(142, 142, 147);
const ACCENT_BLUE: Color32 = Color32::from_rgb(10, 132, 255);

#[derive(Clone, Copy, PartialEq)]
enum ViewMode {
    Split,
    Original,
    Enhanced,
    Depth,
    View3D,
}

#[derive(Clone, Copy, PartialEq)]
enum PresetId {
    Off,
    Preset1,
    Preset2,
    Preset3,
    Custom,
}

enum WorkerEvent {
    Status(String),
    DepthOnly {
        raw_depth: Vec<f32>,
        w: u32,
        h: u32,
    },
    Done {
        raw_depth: Vec<f32>,
        depth_w: u32,
        depth_h: u32,
        enh_width: u32,
        enh_height: u32,
        enhanced_rgba8: Vec<u8>,
        elapsed_secs: f32,
    },
    TaskComplete(String),
    Error(String),
}

pub struct DlssStudioApp {
    engine_dir: PathBuf,
    depth_model: PathBuf,
    upscaler_model: PathBuf,

    input_path: Option<PathBuf>,
    width: u32,
    height: u32,
    enh_width: u32,
    enh_height: u32,
    original_rgba8: Option<Vec<u8>>,
    enhanced_raw_rgba8: Option<Vec<u8>>,

    // Raw & reshaped depth cache
    raw_depth_r32f: Option<Vec<f32>>,
    depth_w: u32,
    depth_h: u32,
    depth_shape: DepthShape,
    applied_depth_shape: DepthShape,

    tex_original: Option<TextureHandle>,
    tex_enhanced: Option<TextureHandle>,
    tex_depth: Option<TextureHandle>,

    view_mode: ViewMode,
    split_pos: f32,
    zoom: f32,
    pan: Vec2,
    parallax_offset: Vec2,
    parallax_strength: f32,

    // DLSS-NR controls
    preset: PresetId,
    model_style: u32,
    overall_intensity: f32,
    structure_intensity: f32,
    global_tone_intensity: f32,
    local_tone_intensity: f32,
    character_mask: bool,
    skin_structure_strength: f32,

    // Custom presets
    saved_presets: Vec<SavedPreset>,
    new_preset_name: String,

    // Scaling
    scaling: ScalingConfig,

    // Advanced
    frames: u32,
    use_depth: bool,
    upscale_mode: UpscaleMode,

    // Post-DLSS linear grade
    grade: GradeParams,
    applied_grade: GradeParams,
    applied_global_tone: f32,

    // Background worker
    rx: Option<Receiver<WorkerEvent>>,
    is_busy: bool,
    status_text: String,
    is_error: bool,
}

impl DlssStudioApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        engine_dir: PathBuf,
        depth_model: PathBuf,
        upscaler_model: PathBuf,
    ) -> Self {
        apply_apple_theme(&cc.egui_ctx);
        let saved_presets = presets::list_presets(&presets::presets_dir());
        let mut app = Self {
            engine_dir,
            depth_model,
            upscaler_model,
            input_path: None,
            width: 0,
            height: 0,
            enh_width: 0,
            enh_height: 0,
            original_rgba8: None,
            enhanced_raw_rgba8: None,
            raw_depth_r32f: None,
            depth_w: 0,
            depth_h: 0,
            depth_shape: DepthShape::default(),
            applied_depth_shape: DepthShape::default(),
            tex_original: None,
            tex_enhanced: None,
            tex_depth: None,
            view_mode: ViewMode::Split,
            split_pos: 0.5,
            zoom: 1.0,
            pan: Vec2::ZERO,
            parallax_offset: Vec2::ZERO,
            parallax_strength: 18.0,
            preset: PresetId::Preset1,
            model_style: 2,
            overall_intensity: 0.78,
            structure_intensity: 0.89,
            global_tone_intensity: 0.98,
            local_tone_intensity: 0.35,
            character_mask: true,
            skin_structure_strength: 0.98,
            saved_presets,
            new_preset_name: "MyPreset".to_string(),
            scaling: ScalingConfig::default(),
            frames: 8,
            use_depth: true,
            upscale_mode: UpscaleMode::Off,
            grade: GradeParams::default(),
            applied_grade: GradeParams::default(),
            applied_global_tone: 0.98,
            rx: None,
            is_busy: false,
            status_text: "Drop an image or click Open Image to begin".to_string(),
            is_error: false,
        };
        app.apply_preset(PresetId::Preset1);
        app
    }

    fn apply_preset(&mut self, p: PresetId) {
        self.preset = p;
        match p {
            PresetId::Off => self.overall_intensity = 0.0,
            PresetId::Preset1 => {
                self.model_style = 2;
                self.overall_intensity = 0.78;
                self.structure_intensity = 0.89;
                self.global_tone_intensity = 0.98;
                self.local_tone_intensity = 0.35;
                self.character_mask = true;
                self.skin_structure_strength = 0.98;
            }
            PresetId::Preset2 => {
                self.model_style = 1;
                self.overall_intensity = 1.00;
                self.structure_intensity = 1.15;
                self.global_tone_intensity = 1.00;
                self.local_tone_intensity = 0.55;
                self.character_mask = true;
                self.skin_structure_strength = 1.00;
            }
            PresetId::Preset3 => {
                self.model_style = 0;
                self.overall_intensity = 0.55;
                self.structure_intensity = 0.65;
                self.global_tone_intensity = 0.95;
                self.local_tone_intensity = 0.25;
                self.character_mask = false;
                self.skin_structure_strength = 0.80;
            }
            PresetId::Custom => {}
        }
    }

    fn current_nr_settings(&self) -> NrSettings {
        NrSettings {
            intensity: self.overall_intensity,
            local_tone: self.local_tone_intensity,
            local_structure: self.structure_intensity,
            style: self.model_style,
            character_mask: self.character_mask,
            skin_strength: self.skin_structure_strength,
        }
    }

    fn effective_grade(&self) -> GradeParams {
        GradeParams {
            exposure_ev: self.grade.exposure_ev,
            contrast: self.grade.contrast * self.global_tone_intensity,
            saturation: self.grade.saturation,
        }
    }

    fn load_file(&mut self, ctx: &egui::Context, path: PathBuf) {
        match load_image_rgba8(&path) {
            Ok((w, h, rgba)) => {
                self.width = w;
                self.height = h;
                self.enh_width = w;
                self.enh_height = h;
                self.tex_original = Some(upload_rgba_texture(ctx, "original", w, h, &rgba));
                self.original_rgba8 = Some(rgba);
                self.enhanced_raw_rgba8 = None;
                self.raw_depth_r32f = None;
                self.tex_enhanced = None;
                self.tex_depth = None;
                self.zoom = 1.0;
                self.pan = Vec2::ZERO;
                self.grade = GradeParams::default();
                self.applied_grade = self.effective_grade();
                self.applied_global_tone = self.global_tone_intensity;
                self.input_path = Some(path.clone());
                self.status_text = format!(
                    "Loaded {} ({w}×{h})",
                    path.file_name().unwrap_or_default().to_string_lossy()
                );
                self.is_error = false;
            }
            Err(e) => {
                self.status_text = e;
                self.is_error = true;
            }
        }
    }

    fn generate_depth_only(&mut self) {
        let Some(ref rgba) = self.original_rgba8 else { return };
        if self.is_busy {
            return;
        }
        let rgba = rgba.clone();
        let w = self.width;
        let h = self.height;
        let depth_model = self.depth_model.clone();
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.is_busy = true;
        self.is_error = false;
        self.status_text = "Estimating depth (Depth Anything V2)...".to_string();

        std::thread::spawn(move || match depth::estimate_depth(&depth_model, w, h, &rgba) {
            Ok(raw_depth) => {
                let _ = tx.send(WorkerEvent::DepthOnly { raw_depth, w, h });
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Error(e));
            }
        });
    }

    fn start_enhance(&mut self, ctx: &egui::Context) {
        let Some(ref rgba) = self.original_rgba8 else { return };
        if self.is_busy {
            return;
        }
        if self.preset == PresetId::Off || self.overall_intensity <= 0.001 {
            self.enhanced_raw_rgba8 = Some(rgba.clone());
            self.enh_width = self.width;
            self.enh_height = self.height;
            self.tex_enhanced = Some(upload_rgba_texture(ctx, "enhanced", self.width, self.height, rgba));
            self.status_text = "DLSS-NR Off (passthrough)".to_string();
            return;
        }

        let rgba = rgba.clone();
        let w = self.width;
        let h = self.height;
        let engine_dir = self.engine_dir.clone();
        let depth_model = self.depth_model.clone();
        let upscaler_model = self.upscaler_model.clone();
        let upscale_mode = self.upscale_mode;
        let frames = self.frames;
        let use_depth = self.use_depth;
        let scaling = self.scaling;
        let depth_shape = self.depth_shape;
        let cached_raw_depth = if scaling.scale_percent == 100 && self.depth_w == w && self.depth_h == h {
            self.raw_depth_r32f.clone()
        } else {
            None
        };
        let settings = self.current_nr_settings();

        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.is_busy = true;
        self.is_error = false;
        self.status_text = "Starting pipeline...".to_string();

        std::thread::spawn(move || {
            let t0 = Instant::now();
            let (sw, sh) = scaled_dimensions(w, h, scaling.scale_percent);
            let input_scaled = if sw == w && sh == h {
                rgba.clone()
            } else {
                let _ = tx.send(WorkerEvent::Status(format!("Scaling input to {sw}×{sh}...")));
                resize_rgba8(&rgba, w, h, sw, sh, downsample_filter(scaling.downsample), scaling.domain)
            };

            let raw_depth = if !use_depth {
                depth::flat_depth(sw, sh, 0.5)
            } else if let Some(d) = cached_raw_depth {
                d
            } else {
                let _ = tx.send(WorkerEvent::Status("Estimating depth (Depth Anything V2)...".into()));
                match depth::estimate_depth(&depth_model, sw, sh, &input_scaled) {
                    Ok(d) => d,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(e));
                        return;
                    }
                }
            };
            let shaped_depth = depth::reshape_depth(&raw_depth, depth_shape);

            let _ = tx.send(WorkerEvent::Status(format!("Running {frames} DLSS 5 pass(es) at {sw}×{sh}...")));
            let proc_scaled = match harness::run_still_passes(
                &engine_dir,
                sw,
                sh,
                &input_scaled,
                Some(&shaped_depth),
                frames,
                &settings,
            ) {
                Ok(p) => p,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(e));
                    return;
                }
            };

            let final_rgba = if sw == w && sh == h {
                proc_scaled
            } else {
                match scaling.reconstruction {
                    ScaleReconstruction::RgbResidual => reconstruct_rgb_residual(
                        &rgba,
                        &input_scaled,
                        &proc_scaled,
                        sw,
                        sh,
                        w,
                        h,
                        upsample_filter(scaling.upsample),
                        scaling.domain,
                    ),
                    ScaleReconstruction::ProcessedImage => resize_rgba8(
                        &proc_scaled,
                        sw,
                        sh,
                        w,
                        h,
                        upsample_filter(scaling.upsample),
                        scaling.domain,
                    ),
                }
            };

            let (enh_w, enh_h, final_rgba) = match upscale::upscale_image(
                &upscaler_model,
                w,
                h,
                &final_rgba,
                upscale_mode,
                |idx, total| {
                    let _ = tx.send(WorkerEvent::Status(format!(
                        "Upscaling tile {idx}/{total} (UltraSharp)..."
                    )));
                },
            ) {
                Ok(res) => res,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(e));
                    return;
                }
            };

            let _ = tx.send(WorkerEvent::Done {
                raw_depth,
                depth_w: sw,
                depth_h: sh,
                enh_width: enh_w,
                enh_height: enh_h,
                enhanced_rgba8: final_rgba,
                elapsed_secs: t0.elapsed().as_secs_f32(),
            });
        });
    }

    fn start_batch(&mut self) {
        if self.is_busy {
            return;
        }
        let Some(files) = rfd::FileDialog::new()
            .add_filter("Images", &["png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp"])
            .pick_files()
        else {
            return;
        };
        if files.is_empty() {
            return;
        }
        let Some(out_dir) = rfd::FileDialog::new().pick_folder() else {
            return;
        };

        let engine_dir = self.engine_dir.clone();
        let depth_model = self.depth_model.clone();
        let upscaler_model = self.upscaler_model.clone();
        let upscale_mode = self.upscale_mode;
        let frames = self.frames;
        let use_depth = self.use_depth;
        let depth_shape = self.depth_shape;
        let settings = self.current_nr_settings();
        let grade = self.effective_grade();

        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.is_busy = true;
        self.is_error = false;
        let total = files.len();
        self.status_text = format!("Starting batch ({total} files)...");

        std::thread::spawn(move || {
            let t0 = Instant::now();
            for (idx, path) in files.iter().enumerate() {
                let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
                let _ = tx.send(WorkerEvent::Status(format!("Batch {}/{}: {name}", idx + 1, total)));

                let (w, h, rgba) = match load_image_rgba8(path) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(e));
                        return;
                    }
                };
                let depth_plane = if use_depth {
                    match depth::estimate_depth(&depth_model, w, h, &rgba) {
                        Ok(raw) => depth::reshape_depth(&raw, depth_shape),
                        Err(e) => {
                            let _ = tx.send(WorkerEvent::Error(e));
                            return;
                        }
                    }
                } else {
                    depth::flat_depth(w, h, 0.5)
                };
                let enhanced = match harness::run_still_passes(
                    &engine_dir,
                    w,
                    h,
                    &rgba,
                    Some(&depth_plane),
                    frames,
                    &settings,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(e));
                        return;
                    }
                };
                let (ow, oh, up) = match upscale::upscale_image(
                    &upscaler_model,
                    w,
                    h,
                    &enhanced,
                    upscale_mode,
                    |_, _| {},
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(e));
                        return;
                    }
                };
                let graded = apply_grade(&up, grade);
                let stem = path.file_stem().unwrap_or_default().to_string_lossy();
                let out_path = out_dir.join(format!("{stem}_dlss5.png"));
                if let Err(e) = save_rgba8(&out_path, ow, oh, &graded) {
                    let _ = tx.send(WorkerEvent::Error(e));
                    return;
                }
            }
            let _ = tx.send(WorkerEvent::TaskComplete(format!(
                "Batch done: {total} images in {:.1}s",
                t0.elapsed().as_secs_f32()
            )));
        });
    }

    fn start_video(&mut self) {
        if self.is_busy {
            return;
        }
        let Some(input) = rfd::FileDialog::new()
            .add_filter("Video", &["mp4", "mkv", "mov", "avi", "webm"])
            .pick_file()
        else {
            return;
        };
        let Some(output) = rfd::FileDialog::new()
            .add_filter("MP4 Video", &["mp4"])
            .set_file_name("enhanced.mp4")
            .save_file()
        else {
            return;
        };

        let engine_dir = self.engine_dir.clone();
        let depth_model = self.depth_model.clone();
        let upscaler_model = self.upscaler_model.clone();
        let settings = self.current_nr_settings();
        let use_depth = self.use_depth;
        let depth_shape = self.depth_shape;
        let upscale_mode = self.upscale_mode;
        let grade = self.effective_grade();

        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.is_busy = true;
        self.is_error = false;
        self.status_text = "Starting video enhancement...".to_string();

        std::thread::spawn(move || {
            let t0 = Instant::now();
            match video::process_video(
                &input,
                &output,
                &engine_dir,
                &depth_model,
                &upscaler_model,
                &settings,
                use_depth,
                depth_shape,
                upscale_mode,
                grade,
                |frame, total| {
                    let msg = if total > 0 {
                        format!("Video frame {frame}/{total}...")
                    } else {
                        format!("Video frame {frame}...")
                    };
                    let _ = tx.send(WorkerEvent::Status(msg));
                },
            ) {
                Ok(n) => {
                    let _ = tx.send(WorkerEvent::TaskComplete(format!(
                        "Video done: {n} frames in {:.1}s",
                        t0.elapsed().as_secs_f32()
                    )));
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(e));
                }
            }
        });
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        let mut finished = false;
        if let Some(ref rx) = self.rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    WorkerEvent::Status(s) => self.status_text = s,
                    WorkerEvent::DepthOnly { raw_depth, w, h } => {
                        let shaped = depth::reshape_depth(&raw_depth, self.depth_shape);
                        self.tex_depth = Some(upload_depth_texture(ctx, w, h, &shaped));
                        self.raw_depth_r32f = Some(raw_depth);
                        self.depth_w = w;
                        self.depth_h = h;
                        self.applied_depth_shape = self.depth_shape;
                        self.view_mode = ViewMode::Depth;
                        self.status_text = format!("Depth mask ready ({w}×{h})");
                        self.is_error = false;
                        self.is_busy = false;
                        finished = true;
                    }
                    WorkerEvent::Done {
                        raw_depth,
                        depth_w,
                        depth_h,
                        enh_width,
                        enh_height,
                        enhanced_rgba8,
                        elapsed_secs,
                    } => {
                        let shaped = depth::reshape_depth(&raw_depth, self.depth_shape);
                        self.tex_depth = Some(upload_depth_texture(ctx, depth_w, depth_h, &shaped));
                        self.raw_depth_r32f = Some(raw_depth);
                        self.depth_w = depth_w;
                        self.depth_h = depth_h;
                        self.applied_depth_shape = self.depth_shape;

                        let eff = self.effective_grade();
                        let graded = apply_grade(&enhanced_rgba8, eff);
                        self.enh_width = enh_width;
                        self.enh_height = enh_height;
                        self.tex_enhanced = Some(upload_rgba_texture(
                            ctx,
                            "enhanced",
                            enh_width,
                            enh_height,
                            &graded,
                        ));
                        self.enhanced_raw_rgba8 = Some(enhanced_rgba8);
                        self.applied_grade = eff;
                        self.applied_global_tone = self.global_tone_intensity;
                        self.status_text = format!("Done ({enh_width}×{enh_height}) in {elapsed_secs:.2}s");
                        self.is_error = false;
                        self.is_busy = false;
                        finished = true;
                    }
                    WorkerEvent::TaskComplete(msg) => {
                        self.status_text = msg;
                        self.is_error = false;
                        self.is_busy = false;
                        finished = true;
                    }
                    WorkerEvent::Error(e) => {
                        self.status_text = e;
                        self.is_error = true;
                        self.is_busy = false;
                        finished = true;
                    }
                }
            }
        }
        if finished {
            self.rx = None;
        }
        if self.is_busy {
            ctx.request_repaint();
        }
    }

    fn refresh_depth_preview_if_needed(&mut self, ctx: &egui::Context) {
        if self.depth_shape != self.applied_depth_shape {
            if let Some(ref raw) = self.raw_depth_r32f {
                let shaped = depth::reshape_depth(raw, self.depth_shape);
                self.tex_depth = Some(upload_depth_texture(ctx, self.depth_w, self.depth_h, &shaped));
                self.applied_depth_shape = self.depth_shape;
            }
        }
    }

    fn refresh_grade_if_needed(&mut self, ctx: &egui::Context) {
        let eff = self.effective_grade();
        if eff != self.applied_grade || (self.global_tone_intensity - self.applied_global_tone).abs() > 1e-4 {
            if let Some(ref raw) = self.enhanced_raw_rgba8 {
                let graded = apply_grade(raw, eff);
                self.tex_enhanced = Some(upload_rgba_texture(
                    ctx,
                    "enhanced",
                    self.enh_width,
                    self.enh_height,
                    &graded,
                ));
                self.applied_grade = eff;
                self.applied_global_tone = self.global_tone_intensity;
            }
        }
    }

    fn export_image(&mut self, comparison: bool) {
        let Some(ref raw) = self.enhanced_raw_rgba8 else { return };
        let Some(ref orig) = self.original_rgba8 else { return };
        let default_name = if comparison { "comparison.png" } else { "enhanced.png" };

        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG Image", &["png"])
            .add_filter("JPEG Image", &["jpg", "jpeg"])
            .set_file_name(default_name)
            .save_file()
        {
            let graded = apply_grade(raw, self.effective_grade());
            let res = if comparison {
                let orig_matched = if self.width == self.enh_width && self.height == self.enh_height {
                    orig.clone()
                } else {
                    resize_rgba8(
                        orig,
                        self.width,
                        self.height,
                        self.enh_width,
                        self.enh_height,
                        image::imageops::FilterType::Triangle,
                        ScalingDomain::Srgb,
                    )
                };
                let split_buf = build_side_by_side(&orig_matched, &graded, self.enh_width, self.enh_height);
                save_rgba8(&path, self.enh_width * 2, self.enh_height, &split_buf)
            } else {
                save_rgba8(&path, self.enh_width, self.enh_height, &graded)
            };
            match res {
                Ok(()) => {
                    self.status_text = format!(
                        "Exported {}",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                    self.is_error = false;
                }
                Err(e) => {
                    self.status_text = e;
                    self.is_error = true;
                }
            }
        }
    }
}

impl eframe::App for DlssStudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker(ctx);
        self.refresh_depth_preview_if_needed(ctx);

        let dropped: Option<PathBuf> = ctx.input(|i| i.raw.dropped_files.first().and_then(|f| f.path.clone()));
        if let Some(path) = dropped {
            self.load_file(ctx, path);
        }

        // Top toolbar
        egui::TopBottomPanel::top("toolbar")
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(14, 9))
                    .stroke(Stroke::new(1.0_f32, BORDER_HAIRLINE)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("DLSS 5 Studio").size(15.0).strong().color(TEXT_PRIMARY));
                    ui.add_space(8.0);

                    if ui.button("Open").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Images", &["png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp"])
                            .pick_file()
                        {
                            self.load_file(ctx, path);
                        }
                    }

                    if ui.add_enabled(!self.is_busy, egui::Button::new("Batch")).clicked() {
                        self.start_batch();
                    }

                    if ui.add_enabled(!self.is_busy, egui::Button::new("Video")).clicked() {
                        self.start_video();
                    }

                    let can_export = self.enhanced_raw_rgba8.is_some() && !self.is_busy;
                    if ui.add_enabled(can_export, egui::Button::new("Export")).clicked() {
                        self.export_image(false);
                    }
                    if ui.add_enabled(can_export, egui::Button::new("Export Split")).clicked() {
                        self.export_image(true);
                    }

                    ui.separator();

                    for (mode, label) in [
                        (ViewMode::Split, "Split"),
                        (ViewMode::Original, "Original"),
                        (ViewMode::Enhanced, "Enhanced"),
                        (ViewMode::Depth, "Depth"),
                        (ViewMode::View3D, "3D"),
                    ] {
                        if ui.selectable_label(self.view_mode == mode, label).clicked() {
                            self.view_mode = mode;
                        }
                    }

                    ui.separator();
                    for (z, lbl) in [(1.0_f32, "Fit"), (2.0_f32, "2×"), (4.0_f32, "4×")] {
                        if pill_button(ui, (self.zoom - z).abs() < 0.05, lbl).clicked() {
                            self.zoom = z;
                            if z == 1.0 {
                                self.pan = Vec2::ZERO;
                            }
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let status_color = if self.is_error {
                            Color32::from_rgb(255, 69, 58)
                        } else if self.is_busy {
                            ACCENT_BLUE
                        } else {
                            TEXT_SECONDARY
                        };
                        ui.label(RichText::new(&self.status_text).size(12.0).color(status_color));
                    });
                });
            });

        // Right inspector panel
        egui::SidePanel::right("inspector")
            .exact_width(324.0)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::same(14))
                    .stroke(Stroke::new(1.0_f32, BORDER_HAIRLINE)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    section_header(ui, "PRESET");
                    ui.horizontal(|ui| {
                        for (p, label) in [
                            (PresetId::Off, "Off"),
                            (PresetId::Preset1, "Preset #1"),
                            (PresetId::Preset2, "Preset #2"),
                            (PresetId::Preset3, "Preset #3"),
                        ] {
                            if pill_button(ui, self.preset == p, label).clicked() {
                                self.apply_preset(p);
                            }
                        }
                    });

                    if !self.saved_presets.is_empty() {
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            for sp in self.saved_presets.clone() {
                                if pill_button(ui, false, &sp.name).clicked() {
                                    self.model_style = sp.style;
                                    self.overall_intensity = sp.intensity;
                                    self.structure_intensity = sp.local_structure;
                                    self.global_tone_intensity = sp.global_tone;
                                    self.local_tone_intensity = sp.local_tone;
                                    self.character_mask = sp.character_mask;
                                    self.skin_structure_strength = sp.skin_strength;
                                    self.frames = sp.frames;
                                    self.preset = PresetId::Custom;
                                    self.status_text = format!("Loaded preset '{}'", sp.name);
                                }
                            }
                        });
                    }

                    ui.add_space(10.0);
                    section_header(ui, "MODEL");
                    ui.horizontal(|ui| {
                        for (idx, label) in [(0, "Model A"), (1, "Model B"), (2, "Model C")] {
                            if pill_button(ui, self.model_style == idx, label).clicked() {
                                self.model_style = idx;
                                self.preset = PresetId::Custom;
                            }
                        }
                    });

                    ui.add_space(10.0);
                    section_header(ui, "DLSS-NR");
                    if slider_row(ui, "Overall Intensity", &mut self.overall_intensity, 0.0..=1.5) {
                        self.preset = PresetId::Custom;
                    }
                    if slider_row(ui, "Structure Intensity", &mut self.structure_intensity, 0.0..=1.5) {
                        self.preset = PresetId::Custom;
                    }
                    if slider_row(ui, "Global Tone", &mut self.global_tone_intensity, 0.5..=1.5) {
                        self.preset = PresetId::Custom;
                    }
                    if slider_row(ui, "Local Tone", &mut self.local_tone_intensity, 0.0..=1.5) {
                        self.preset = PresetId::Custom;
                    }

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Character Mask").size(12.5).color(TEXT_PRIMARY));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if pill_button(ui, self.character_mask, "On").clicked() {
                                self.character_mask = true;
                            }
                            if pill_button(ui, !self.character_mask, "Off").clicked() {
                                self.character_mask = false;
                            }
                        });
                    });
                    if slider_row(ui, "Skin Structure", &mut self.skin_structure_strength, 0.0..=1.5) {
                        self.preset = PresetId::Custom;
                    }

                    ui.add_space(8.0);
                    section_header(ui, "AI UPSCALER (ULTRASHARP FP16)");
                    ui.horizontal(|ui| {
                        for (m, lbl) in [
                            (UpscaleMode::Off, "Off (1×)"),
                            (UpscaleMode::X2, "2×"),
                            (UpscaleMode::X4, "4×"),
                        ] {
                            if pill_button(ui, self.upscale_mode == m, lbl).clicked() {
                                self.upscale_mode = m;
                            }
                        }
                    });

                    ui.add_space(8.0);
                    egui::CollapsingHeader::new(RichText::new("Depth Mask").strong().color(TEXT_PRIMARY))
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.checkbox(&mut self.use_depth, "Depth Anything V2 Guidance");
                            if ui
                                .add_enabled(
                                    self.original_rgba8.is_some() && !self.is_busy,
                                    egui::Button::new("Generate Depth Preview"),
                                )
                                .clicked()
                            {
                                self.generate_depth_only();
                            }
                            slider_row(ui, "Contrast", &mut self.depth_shape.contrast, 0.2..=3.0);
                            slider_row(ui, "Near Clamp", &mut self.depth_shape.near_clamp, 0.2..=1.0);
                            slider_row(ui, "Far Clamp", &mut self.depth_shape.far_clamp, 0.0..=0.8);
                            ui.checkbox(&mut self.depth_shape.invert, "Invert Depth");
                        });

                    ui.add_space(6.0);
                    egui::CollapsingHeader::new(RichText::new("Scaling").strong().color(TEXT_PRIMARY))
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.add(
                                egui::Slider::new(&mut self.scaling.scale_percent, 25..=200)
                                    .suffix("%")
                                    .text("Resolution"),
                            );
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Domain").size(12.0).color(TEXT_SECONDARY));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    for (d, lbl) in [(ScalingDomain::Srgb, "sRGB"), (ScalingDomain::Linear, "Linear")] {
                                        if pill_button(ui, self.scaling.domain == d, lbl).clicked() {
                                            self.scaling.domain = d;
                                        }
                                    }
                                });
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Downsample").size(12.0).color(TEXT_SECONDARY));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    for (f, lbl) in [
                                        (DownsampleFilter::Nearest, "Nearest"),
                                        (DownsampleFilter::Bilinear, "Bilinear"),
                                        (DownsampleFilter::Area, "Area"),
                                    ] {
                                        if pill_button(ui, self.scaling.downsample == f, lbl).clicked() {
                                            self.scaling.downsample = f;
                                        }
                                    }
                                });
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Upsample").size(12.0).color(TEXT_SECONDARY));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    for (f, lbl) in [
                                        (UpsampleFilter::Nearest, "Nearest"),
                                        (UpsampleFilter::Bicubic, "Bicubic"),
                                        (UpsampleFilter::Bilinear, "Bilinear"),
                                    ] {
                                        if pill_button(ui, self.scaling.upsample == f, lbl).clicked() {
                                            self.scaling.upsample = f;
                                        }
                                    }
                                });
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Reconstruct").size(12.0).color(TEXT_SECONDARY));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    for (r, lbl) in [
                                        (ScaleReconstruction::ProcessedImage, "Processed"),
                                        (ScaleReconstruction::RgbResidual, "RGB residual"),
                                    ] {
                                        if pill_button(ui, self.scaling.reconstruction == r, lbl).clicked() {
                                            self.scaling.reconstruction = r;
                                        }
                                    }
                                });
                            });
                        });

                    ui.add_space(6.0);
                    egui::CollapsingHeader::new(RichText::new("Advanced & Presets").strong().color(TEXT_PRIMARY))
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.add(egui::Slider::new(&mut self.frames, 1..=16).text("Pass Count"));
                            slider_row(ui, "3D Parallax", &mut self.parallax_strength, 0.0..=48.0);
                            ui.horizontal(|ui| {
                                ui.text_edit_singleline(&mut self.new_preset_name);
                                if ui.button("Save Preset").clicked() && !self.new_preset_name.trim().is_empty() {
                                    let sp = SavedPreset {
                                        name: self.new_preset_name.trim().to_string(),
                                        style: self.model_style,
                                        intensity: self.overall_intensity,
                                        local_structure: self.structure_intensity,
                                        global_tone: self.global_tone_intensity,
                                        local_tone: self.local_tone_intensity,
                                        character_mask: self.character_mask,
                                        skin_strength: self.skin_structure_strength,
                                        frames: self.frames,
                                    };
                                    match presets::save_preset(&presets::presets_dir(), &sp) {
                                        Ok(_) => {
                                            self.saved_presets = presets::list_presets(&presets::presets_dir());
                                            self.status_text = format!("Saved preset '{}'", sp.name);
                                        }
                                        Err(e) => {
                                            self.status_text = e;
                                            self.is_error = true;
                                        }
                                    }
                                }
                            });
                        });

                    ui.add_space(6.0);
                    egui::CollapsingHeader::new(RichText::new("Colour Grade").strong().color(TEXT_PRIMARY))
                        .default_open(false)
                        .show(ui, |ui| {
                            slider_row(ui, "Exposure", &mut self.grade.exposure_ev, -2.0..=2.0);
                            slider_row(ui, "Contrast", &mut self.grade.contrast, 0.5..=1.5);
                            slider_row(ui, "Saturation", &mut self.grade.saturation, 0.0..=2.0);
                            if self.enhanced_raw_rgba8.is_some()
                                && !self.is_busy
                                && ui.button("Apply Grade").clicked()
                            {
                                self.refresh_grade_if_needed(ctx);
                            }
                        });

                    ui.add_space(14.0);
                    let can_run = self.original_rgba8.is_some() && !self.is_busy;
                    let btn = egui::Button::new(
                        RichText::new(if self.is_busy { "Processing..." } else { "Enhance" })
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(if can_run { ACCENT_BLUE } else { BG_SURFACE })
                    .min_size(Vec2::new(ui.available_width(), 34.0))
                    .corner_radius(CornerRadius::same(8));

                    if ui.add_enabled(can_run, btn).clicked() {
                        self.start_enhance(ctx);
                    }

                    ui.add_space(6.0);
                    if ui
                        .add_sized([ui.available_width(), 28.0], egui::Button::new("Reset"))
                        .clicked()
                    {
                        self.apply_preset(PresetId::Preset1);
                        self.scaling = ScalingConfig::default();
                        self.depth_shape = DepthShape::default();
                        self.frames = 8;
                        self.use_depth = true;
                        self.upscale_mode = UpscaleMode::Off;
                        self.grade = GradeParams::default();
                        self.zoom = 1.0;
                        self.pan = Vec2::ZERO;
                    }
                });
            });

        // Central image viewport
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_CANVAS).inner_margin(egui::Margin::same(16)))
            .show(ctx, |ui| {
                let avail = ui.available_rect_before_wrap();
                let Some(ref orig_tex) = self.tex_original else {
                    draw_empty_state(ui, avail);
                    return;
                };

                // Handle scroll-wheel zoom and Shift/Right-drag pan
                if ui.rect_contains_pointer(avail) {
                    let scroll_y = ctx.input(|i| i.raw_scroll_delta.y);
                    if scroll_y.abs() > 0.1 {
                        let factor = if scroll_y > 0.0 { 1.15 } else { 1.0 / 1.15 };
                        self.zoom = (self.zoom * factor).clamp(1.0, 8.0);
                        if self.zoom <= 1.01 {
                            self.zoom = 1.0;
                            self.pan = Vec2::ZERO;
                        }
                    }
                    let pan_delta = ctx.input(|i| {
                        if i.pointer.secondary_down() || i.pointer.middle_down() || (i.modifiers.shift && i.pointer.primary_down()) {
                            i.pointer.delta()
                        } else {
                            Vec2::ZERO
                        }
                    });
                    if pan_delta != Vec2::ZERO {
                        self.pan += pan_delta;
                    }
                }

                let base_rect = fit_aspect(avail, self.width as f32, self.height as f32);
                let zoomed_size = base_rect.size() * self.zoom;
                let img_rect = Rect::from_center_size(base_rect.center() + self.pan, zoomed_size);

                ui.set_clip_rect(avail);
                match self.view_mode {
                    ViewMode::Original => {
                        ui.put(img_rect, egui::Image::new(orig_tex).fit_to_exact_size(img_rect.size()));
                    }
                    ViewMode::Enhanced => {
                        let tex = self.tex_enhanced.as_ref().unwrap_or(orig_tex);
                        ui.put(img_rect, egui::Image::new(tex).fit_to_exact_size(img_rect.size()));
                    }
                    ViewMode::Depth => {
                        let tex = self.tex_depth.as_ref().unwrap_or(orig_tex);
                        ui.put(img_rect, egui::Image::new(tex).fit_to_exact_size(img_rect.size()));
                    }
                    ViewMode::Split => {
                        if let Some(ref enh_tex) = self.tex_enhanced {
                            draw_split_view(ui, img_rect, orig_tex, enh_tex, &mut self.split_pos);
                        } else {
                            ui.put(img_rect, egui::Image::new(orig_tex).fit_to_exact_size(img_rect.size()));
                        }
                    }
                    ViewMode::View3D => {
                        let tex = self.tex_enhanced.as_ref().unwrap_or(orig_tex);
                        if let Some(ref raw_d) = self.raw_depth_r32f {
                            let shaped = depth::reshape_depth(raw_d, self.depth_shape);
                            draw_3d_parallax(
                                ui,
                                img_rect,
                                tex,
                                &shaped,
                                self.depth_w,
                                self.depth_h,
                                &mut self.parallax_offset,
                                self.parallax_strength,
                            );
                        } else {
                            ui.put(img_rect, egui::Image::new(tex).fit_to_exact_size(img_rect.size()));
                            ui.painter().text(
                                avail.center(),
                                egui::Align2::CENTER_CENTER,
                                "Click Enhance or Generate Depth Preview for 3D parallax",
                                egui::FontId::proportional(14.0),
                                TEXT_PRIMARY,
                            );
                        }
                    }
                }
            });
    }
}

fn build_side_by_side(left: &[u8], right: &[u8], w: u32, h: u32) -> Vec<u8> {
    let row_bytes = (w as usize) * 4;
    let mut out = vec![255u8; row_bytes * 2 * (h as usize)];
    for y in 0..(h as usize) {
        let src_off = y * row_bytes;
        let dst_off = y * row_bytes * 2;
        out[dst_off..dst_off + row_bytes].copy_from_slice(&left[src_off..src_off + row_bytes]);
        out[dst_off + row_bytes..dst_off + row_bytes * 2]
            .copy_from_slice(&right[src_off..src_off + row_bytes]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn draw_3d_parallax(
    ui: &mut egui::Ui,
    rect: Rect,
    tex: &TextureHandle,
    depth: &[f32],
    dw: u32,
    dh: u32,
    offset: &mut Vec2,
    strength: f32,
) {
    let resp = ui.interact(rect, ui.id().with("view3d_drag"), egui::Sense::click_and_drag());
    if resp.dragged() {
        *offset += resp.drag_delta() * 0.008;
        offset.x = offset.x.clamp(-1.0, 1.0);
        offset.y = offset.y.clamp(-1.0, 1.0);
    } else if resp.double_clicked() {
        *offset = Vec2::ZERO;
    }

    let grid = 64usize;
    let mut mesh = Mesh::with_texture(tex.id());
    for gy in 0..=grid {
        let v = gy as f32 / grid as f32;
        let dy = ((v * (dh - 1) as f32).round() as u32).min(dh - 1);
        for gx in 0..=grid {
            let u = gx as f32 / grid as f32;
            let dx = ((u * (dw - 1) as f32).round() as u32).min(dw - 1);
            let d = depth[(dy * dw + dx) as usize] - 0.5;
            let px = rect.left() + u * rect.width() + offset.x * d * strength;
            let py = rect.top() + v * rect.height() + offset.y * d * strength;
            mesh.vertices.push(egui::epaint::Vertex {
                pos: Pos2::new(px, py),
                uv: Pos2::new(u, v),
                color: Color32::WHITE,
            });
        }
    }
    let stride = grid + 1;
    for gy in 0..grid {
        for gx in 0..grid {
            let i0 = (gy * stride + gx) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + stride as u32;
            let i3 = i2 + 1;
            mesh.add_triangle(i0, i1, i2);
            mesh.add_triangle(i1, i3, i2);
        }
    }
    ui.painter().add(mesh);
}

fn section_header(ui: &mut egui::Ui, title: &str) {
    ui.label(RichText::new(title).size(11.0).strong().color(TEXT_SECONDARY));
    ui.add_space(4.0);
}

fn pill_button(ui: &mut egui::Ui, active: bool, label: &str) -> egui::Response {
    let text = RichText::new(label)
        .size(11.5)
        .color(if active { Color32::WHITE } else { TEXT_PRIMARY });
    let btn = egui::Button::new(text)
        .fill(if active { ACCENT_BLUE } else { BG_SURFACE })
        .corner_radius(CornerRadius::same(6));
    ui.add(btn)
}

fn slider_row(
    ui: &mut egui::Ui,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
) -> bool {
    ui.add(egui::Slider::new(val, range).max_decimals(2).text(label))
        .changed()
}

fn draw_empty_state(ui: &mut egui::Ui, rect: Rect) {
    let painter = ui.painter();
    painter.rect_stroke(
        rect.shrink(24.0),
        CornerRadius::same(14),
        Stroke::new(1.0_f32, BORDER_HAIRLINE),
        egui::StrokeKind::Inside,
    );
    painter.text(
        rect.center() - Vec2::new(0.0, 10.0),
        egui::Align2::CENTER_CENTER,
        "Drop a photo here",
        egui::FontId::proportional(18.0),
        TEXT_PRIMARY,
    );
    painter.text(
        rect.center() + Vec2::new(0.0, 14.0),
        egui::Align2::CENTER_CENTER,
        "PNG, JPEG, TIFF, or WebP • Open, Batch, or Video in the toolbar",
        egui::FontId::proportional(12.5),
        TEXT_SECONDARY,
    );
}

fn draw_split_view(
    ui: &mut egui::Ui,
    rect: Rect,
    orig: &TextureHandle,
    enh: &TextureHandle,
    split_pos: &mut f32,
) {
    let resp = ui.interact(rect, ui.id().with("split_drag"), egui::Sense::click_and_drag());
    let shift = ui.input(|i| i.modifiers.shift);
    if !shift && (resp.dragged() || resp.clicked()) {
        if let Some(pos) = resp.interact_pointer_pos() {
            *split_pos = ((pos.x - rect.left()) / rect.width()).clamp(0.02, 0.98);
        }
    }

    let split_x = rect.left() + rect.width() * *split_pos;
    let left_rect = Rect::from_min_max(rect.min, Pos2::new(split_x, rect.max.y));
    let right_rect = Rect::from_min_max(Pos2::new(split_x, rect.min.y), rect.max);

    let painter = ui.painter();
    painter.image(
        orig.id(),
        left_rect,
        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(*split_pos, 1.0)),
        Color32::WHITE,
    );
    painter.image(
        enh.id(),
        right_rect,
        Rect::from_min_max(Pos2::new(*split_pos, 0.0), Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );

    painter.line_segment(
        [Pos2::new(split_x, rect.top()), Pos2::new(split_x, rect.bottom())],
        Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 210)),
    );
    let handle_center = Pos2::new(split_x, rect.center().y);
    painter.circle_filled(handle_center, 13.0, Color32::from_rgba_unmultiplied(28, 28, 31, 220));
    painter.circle_stroke(
        handle_center,
        13.0,
        Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 200)),
    );
    painter.text(
        handle_center,
        egui::Align2::CENTER_CENTER,
        "‹›",
        egui::FontId::proportional(13.0),
        TEXT_PRIMARY,
    );
}

fn fit_aspect(bounds: Rect, w: f32, h: f32) -> Rect {
    if w <= 0.0 || h <= 0.0 {
        return bounds;
    }
    let scale = (bounds.width() / w).min(bounds.height() / h);
    let size = Vec2::new(w * scale, h * scale);
    Rect::from_center_size(bounds.center(), size)
}

fn upload_rgba_texture(ctx: &egui::Context, name: &str, w: u32, h: u32, rgba: &[u8]) -> TextureHandle {
    let img = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba);
    ctx.load_texture(name, img, TextureOptions::LINEAR)
}

fn upload_depth_texture(ctx: &egui::Context, w: u32, h: u32, depth: &[f32]) -> TextureHandle {
    let mut rgba = Vec::with_capacity(depth.len() * 4);
    for &d in depth {
        let v = (d.clamp(0.0, 1.0) * 255.0).round() as u8;
        rgba.extend_from_slice(&[v, v, v, 255]);
    }
    upload_rgba_texture(ctx, "depth", w, h, &rgba)
}

fn apply_apple_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.window_fill = BG_CANVAS;
    style.visuals.panel_fill = BG_PANEL;
    style.visuals.widgets.noninteractive.bg_fill = BG_SURFACE;
    style.visuals.widgets.inactive.bg_fill = BG_SURFACE;
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(52, 52, 58);
    style.visuals.widgets.active.bg_fill = ACCENT_BLUE;
    style.visuals.selection.bg_fill = ACCENT_BLUE;
    style.visuals.widgets.inactive.corner_radius = CornerRadius::same(7);
    style.visuals.widgets.hovered.corner_radius = CornerRadius::same(7);
    style.visuals.widgets.active.corner_radius = CornerRadius::same(7);
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.slider_width = 140.0;
    ctx.set_style(style);
}
