use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Serialize, Deserialize)]
pub struct SavedPreset {
    pub name: String,
    pub style: u32,
    pub intensity: f32,
    pub local_structure: f32,
    pub global_tone: f32,
    pub local_tone: f32,
    pub character_mask: bool,
    pub skin_strength: f32,
    pub frames: u32,
}

pub fn presets_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("presets");
        }
    }
    PathBuf::from("presets")
}

pub fn list_presets(dir: &Path) -> Vec<SavedPreset> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else { return out };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("json") {
            if let Ok(text) = fs::read_to_string(&p) {
                if let Ok(preset) = serde_json::from_str::<SavedPreset>(&text) {
                    out.push(preset);
                }
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn save_preset(dir: &Path, preset: &SavedPreset) -> Result<PathBuf, String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create presets dir {}: {e}", dir.display()))?;
    let safe_name: String = preset
        .name
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let path = dir.join(format!("{safe_name}.json"));
    let json = serde_json::to_string_pretty(preset)
        .map_err(|e| format!("failed to serialize preset: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("failed to write preset: {e}"))?;
    Ok(path)
}
