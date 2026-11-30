use libloading::{Library, Symbol};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use windows_sys::Win32::System::LibraryLoader::SetDllDirectoryW;

type CreateFn = unsafe extern "system" fn(u32, u32, *const c_char) -> *mut c_void;
type ProcessGuidedFn = unsafe extern "system" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    u32,
) -> c_int;
type ProcessFn =
    unsafe extern "system" fn(*mut c_void, *const c_void, *mut c_void, u32) -> c_int;
type ResetFn = unsafe extern "system" fn(*mut c_void);
type DestroyFn = unsafe extern "system" fn(*mut c_void);
type LastErrorFn = unsafe extern "system" fn() -> *const c_char;

/// Parameters passed to `te_dlss5_native.dll` on instance creation.
#[derive(Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct NrSettings {
    pub intensity: f32,
    pub local_tone: f32,
    pub local_structure: f32,
    pub style: u32,
    pub character_mask: bool,
    pub skin_strength: f32,
}

/// Long-lived DLSS 5 neural rendering session keeping temporal history across frames.
pub struct NrSession {
    _lib: Library,
    handle: *mut c_void,
    process: ProcessFn,
    process_guided: ProcessGuidedFn,
    _reset: ResetFn,
    destroy: DestroyFn,
    expected_len: usize,
}

impl NrSession {
    pub fn new(
        engine_dir: &Path,
        width: u32,
        height: u32,
        settings: &NrSettings,
    ) -> Result<Self, String> {
        let engine_dir = abs_dir(engine_dir)?;
        let expected_len = (width as usize) * (height as usize) * 4;
        set_dll_dir(&engine_dir);

        let dll_path = engine_dir.join("te_dlss5_native.dll");
        let lib = unsafe { Library::new(&dll_path) }
            .map_err(|e| format!("failed to load {}: {e}", dll_path.display()))?;

        unsafe {
            let create: CreateFn = *lib
                .get::<CreateFn>(b"te_nr_create\0")
                .map_err(|e| format!("missing te_nr_create: {e}"))?;
            let process: ProcessFn = *lib
                .get::<ProcessFn>(b"te_nr_process_rgba\0")
                .map_err(|e| format!("missing te_nr_process_rgba: {e}"))?;
            let process_guided: ProcessGuidedFn = *lib
                .get::<ProcessGuidedFn>(b"te_nr_process_rgba_guided\0")
                .map_err(|e| format!("missing te_nr_process_rgba_guided: {e}"))?;
            let reset: ResetFn = *lib
                .get::<ResetFn>(b"te_nr_reset\0")
                .map_err(|e| format!("missing te_nr_reset: {e}"))?;
            let destroy: DestroyFn = *lib
                .get::<DestroyFn>(b"te_nr_destroy\0")
                .map_err(|e| format!("missing te_nr_destroy: {e}"))?;
            let last_error: Option<Symbol<LastErrorFn>> = lib.get(b"te_nr_last_error\0").ok();

            let cfg = json!({
                "runtimeDir": engine_dir.to_string_lossy(),
                "style": settings.style,
                "intensity": settings.intensity,
                "localToneStrength": settings.local_tone,
                "localStructureStrength": settings.local_structure,
                "characterMask": settings.character_mask,
                "skinStructureStrength": settings.skin_strength,
                "guidance": "zero",
                "depthInterval": 1,
            });
            let cfg_c = CString::new(cfg.to_string())
                .map_err(|e| format!("invalid settings JSON: {e}"))?;

            let handle = create(width, height, cfg_c.as_ptr());
            if handle.is_null() {
                let msg = last_error
                    .as_ref()
                    .and_then(|f| {
                        let ptr = f();
                        (!ptr.is_null()).then(|| CStr::from_ptr(ptr).to_string_lossy().into_owned())
                    })
                    .unwrap_or_else(|| "unknown error".to_string());
                return Err(format!("te_nr_create failed: {msg}"));
            }

            Ok(Self {
                _lib: lib,
                handle,
                process,
                process_guided,
                _reset: reset,
                destroy,
                expected_len,
            })
        }
    }

    /// Evaluates one `RGBA8` frame on this handle, preserving temporal history.
    pub fn process_frame(
        &mut self,
        rgba8: &[u8],
        depth_r32f: Option<&[f32]>,
    ) -> Result<Vec<u8>, String> {
        if rgba8.len() != self.expected_len {
            return Err(format!(
                "RGBA8 size mismatch: got {}, expected {}",
                rgba8.len(),
                self.expected_len
            ));
        }
        let mut out = vec![0u8; self.expected_len];
        let depth_ptr = depth_r32f
            .map(|d| d.as_ptr() as *const c_void)
            .unwrap_or(std::ptr::null());

        let rc = unsafe {
            if !depth_ptr.is_null() {
                (self.process_guided)(
                    self.handle,
                    rgba8.as_ptr() as *const c_void,
                    std::ptr::null(),
                    depth_ptr,
                    out.as_mut_ptr() as *mut c_void,
                    self.expected_len as u32,
                )
            } else {
                (self.process)(
                    self.handle,
                    rgba8.as_ptr() as *const c_void,
                    out.as_mut_ptr() as *mut c_void,
                    self.expected_len as u32,
                )
            }
        };
        if rc != 0 {
            return Err(format!("DLSSNR evaluation failed with code {rc}"));
        }

        // Prevent DLSS 5 from lifting near-black shadows into a grey haze.
        for (dst, src) in out.chunks_exact_mut(4).zip(rgba8.chunks_exact(4)) {
            let max_in = src[0].max(src[1]).max(src[2]) as f32;
            if max_in < 28.0 {
                let t = (max_in / 28.0).clamp(0.0, 1.0);
                for c in 0..3 {
                    let v = src[c] as f32 * (1.0 - t) + dst[c] as f32 * t;
                    dst[c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Ok(out)
    }
}

impl Drop for NrSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Checks that all required runtime DLLs exist in `engine_dir` and that
/// `te_dlss5_native.dll` loads with its expected exports.
pub fn probe_engine(engine_dir: &Path) -> Result<(), String> {
    let engine_dir = abs_dir(engine_dir)?;
    let required = [
        "nvngx_dlss.dll",
        "nvngx_dlssnr.dll",
        "renodx-dlss5.addon64",
        "te_dlss5_native.dll",
    ];
    for name in required {
        let p = engine_dir.join(name);
        let ok = p.is_file();
        println!("{name}: {}", if ok { 1 } else { 0 });
        if !ok {
            return Err(format!("missing runtime file: {}", p.display()));
        }
    }

    set_dll_dir(&engine_dir);
    let dll_path = engine_dir.join("te_dlss5_native.dll");
    let lib = unsafe { Library::new(&dll_path) }
        .map_err(|e| format!("failed to load {}: {e}", dll_path.display()))?;

    unsafe {
        let _: Symbol<CreateFn> = lib
            .get(b"te_nr_create\0")
            .map_err(|e| format!("missing te_nr_create: {e}"))?;
        let _: Symbol<ProcessGuidedFn> = lib
            .get(b"te_nr_process_rgba_guided\0")
            .map_err(|e| format!("missing te_nr_process_rgba_guided: {e}"))?;
        let _: Symbol<DestroyFn> = lib
            .get(b"te_nr_destroy\0")
            .map_err(|e| format!("missing te_nr_destroy: {e}"))?;
    }
    println!("te_dlss5_native_loaded: 1");
    Ok(())
}

/// Runs `frames` consecutive DLSS 5 neural rendering passes on a single
/// `te_dlss5_native.dll` instance so temporal history can settle.
pub fn run_still_passes(
    engine_dir: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    depth_r32f: Option<&[f32]>,
    frames: u32,
    settings: &NrSettings,
) -> Result<Vec<u8>, String> {
    let mut session = NrSession::new(engine_dir, width, height, settings)?;
    let mut out = Vec::new();
    for _ in 0..frames.max(1) {
        out = session.process_frame(rgba8, depth_r32f)?;
    }
    Ok(out)
}

fn abs_dir(dir: &Path) -> Result<std::path::PathBuf, String> {
    std::path::absolute(dir).map_err(|e| format!("invalid engine dir {}: {e}", dir.display()))
}

pub fn set_dll_dir(dir: &Path) {
    let wide: Vec<u16> = dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    unsafe {
        SetDllDirectoryW(wide.as_ptr());
    }
}
