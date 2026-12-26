//! Krea 2 LoRA training backend powered by `kohya-ss/musubi-tuner`.
//!
//! Architecture & quality choices (grounded in `krea-ai/krea-2` and
//! `kohya-ss/musubi-tuner` docs + issue #1053):
//! - **TRAIN on Krea 2 RAW, RUN/PREVIEW on Krea 2 Turbo**: RAW is undistilled
//!   and malleable; LoRAs trained on RAW transfer seamlessly to 8-step Turbo.
//! - **Anti-crunch boundary exclusion**: excludes `first`, `last.linear`,
//!   `tmlp.*`, and `tproj.1` from LoRA injection so deterministic Euler 8-step
//!   Turbo inference stays crisp without coherent patch-grid edge noise.
//! - **Native resolution-aware flow shift**: `--timestep_sampling krea2_shift`
//!   reproduces Krea 2's exact 256–1280px shift schedule across aspect buckets.
//! - **Pre-cached latents + Qwen3-VL-4B embeddings**: completely removes the
//!   text encoder and VAE from VRAM during training so 12 GB+ GPUs run cleanly.

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::dataset::{self, DatasetSource};
use super::gpu::{GpuBackend, LocalGpu, PrecisionMode, SamplePreviewMode, TurboAssets, VramPlan};
use super::health::PromptRole;
use super::runs;

/// Public, ungated Comfy-Org Krea 2 weights (shared with ComfyUI's models dir).
const KREA2_RAW_URL: &str =
    "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/diffusion_models/krea2_raw_bf16.safetensors?download=true";
const KREA2_TE_BF16_URL: &str =
    "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_bf16.safetensors?download=true";
const KREA2_VAE_URL: &str =
    "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/vae/qwen_image_vae.safetensors?download=true";
/// The full Turbo model: previews on it are exactly what Generate will draw.
/// Only usable for previews without block swap (24 GB+ of VRAM).
const KREA2_TURBO_URL: &str =
    "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/diffusion_models/krea2_turbo_bf16.safetensors?download=true";
/// The raw→turbo difference as a rank-64 LoRA: Turbo previews on any card.
const KREA2_TURBO_LORA_URL: &str =
    "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/loras/krea2_turbo_lora_rank_64_bf16.safetensors?download=true";

/// Public, ungated Comfy-Org Z-Image (base) weights.
const ZIMAGE_DIT_URL: &str =
    "https://huggingface.co/Comfy-Org/z_image/resolve/main/split_files/diffusion_models/z_image_bf16.safetensors?download=true";
const ZIMAGE_TE_URL: &str =
    "https://huggingface.co/Comfy-Org/z_image/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors?download=true";
const ZIMAGE_VAE_URL: &str =
    "https://huggingface.co/Comfy-Org/z_image/resolve/main/split_files/vae/ae.safetensors?download=true";

/// Download sizes, for the disk-space check before a setup starts.
const GB: u64 = 1_000_000_000;
const SIZE_TRAINER_ENV: u64 = 3 * GB;
const SIZE_KREA2_RAW: u64 = 26_300_000_000;
const SIZE_KREA2_TURBO: u64 = 26_300_000_000;
const SIZE_KREA2_TE: u64 = 8_900_000_000;
const SIZE_KREA2_VAE: u64 = 250_000_000;
/// Downloaded once and converted: both copies are on disk for a moment.
const SIZE_KREA2_TURBO_LORA: u64 = 1_000_000_000;
const SIZE_ZIMAGE_DIT: u64 = 12_400_000_000;
const SIZE_ZIMAGE_TE: u64 = 8_100_000_000;
const SIZE_ZIMAGE_VAE: u64 = 340_000_000;

/// The exact `kohya-ss/musubi-tuner` commit this app drives (release v0.3.6).
/// Every flag in [`build_train_args`], the `steps:` progress line, and the
/// preview / checkpoint file names were read against this commit. Pinned so an
/// upstream rename can't break training without an app update; to move to a
/// newer trainer, change this one line and re-check those against its source.
const MUSUBI_REF: &str = "f8a1b03794a49239a3539015075f5123d6c07d66";

fn musubi_zip_url() -> String {
    format!("https://github.com/kohya-ss/musubi-tuner/archive/{MUSUBI_REF}.zip")
}

/// Written into the musubi-tuner folder: which commit it holds.
const MUSUBI_REF_FILE: &str = ".clarity_ref";
/// Written into the training environment once its packages installed cleanly:
/// the trainer commit they were installed for.
const ENV_OK_FILE: &str = ".clarity_env_ok";

/// Boundary + timestep MLP exclusion regexes (musubi-tuner issue #1053):
/// keeps Krea 2 RAW → Turbo LoRAs free of structured edge crunch under Euler.
pub const ANTI_CRUNCH_EXCLUDE: &str =
    "exclude_patterns=['first','last\\.linear','tmlp\\..*','tproj\\.1']";

/// Official Krea 2 authors' attention-only target set for long high-detail runs.
pub const ATTENTION_ONLY_EXCLUDE: &str =
    "exclude_patterns=['.*\\.mlp\\..*','first','last\\.linear','tmlp\\..*','txtmlp\\..*','tproj\\.1','txtfusion\\..*']";

/// Which model a LoRA is trained for.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum BaseModel {
    /// Trained on Krea 2 RAW, used with Krea 2 Turbo.
    #[default]
    Krea2,
    /// Trained on Z-Image (base), used with Z-Image Turbo.
    ZImage,
}

impl BaseModel {
    pub fn label(self) -> &'static str {
        match self {
            BaseModel::Krea2 => "Krea 2",
            BaseModel::ZImage => "Z-Image",
        }
    }

    /// The trainer's scripts: cache latents, cache captions, train.
    fn scripts(self) -> [&'static str; 3] {
        match self {
            BaseModel::Krea2 => ["krea2_cache_latents.py", "krea2_cache_text_encoder_outputs.py", "krea2_train_network.py"],
            BaseModel::ZImage => ["zimage_cache_latents.py", "zimage_cache_text_encoder_outputs.py", "zimage_train_network.py"],
        }
    }

    /// The most transformer blocks the trainer can keep off the GPU.
    fn max_blocks_to_swap(self) -> u8 {
        match self {
            BaseModel::Krea2 => 26,
            BaseModel::ZImage => 28,
        }
    }
}

/// The optimizer a run uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum Optimizer {
    /// AdamW 8-bit on NVIDIA (less VRAM), AdamW elsewhere (bitsandbytes is
    /// NVIDIA-only).
    #[default]
    Auto,
    AdamW,
    AdamW8bit,
    /// Sets its own step size from the gradients; uses the least memory.
    Adafactor,
}

impl Optimizer {
    pub fn label(self) -> &'static str {
        match self {
            Optimizer::Auto => "Auto",
            Optimizer::AdamW => "AdamW",
            Optimizer::AdamW8bit => "AdamW 8-bit",
            Optimizer::Adafactor => "Adafactor",
        }
    }

    /// What `--optimizer_type` is given on `backend`.
    fn arg(self, backend: GpuBackend) -> &'static str {
        match self {
            Optimizer::Auto if backend == GpuBackend::Cuda => "adamw8bit",
            Optimizer::Auto | Optimizer::AdamW => "adamw",
            // Asked for by name on a card it can't run on: the nearest thing.
            Optimizer::AdamW8bit if backend == GpuBackend::Cuda => "adamw8bit",
            Optimizer::AdamW8bit => "adamw",
            Optimizer::Adafactor => "adafactor",
        }
    }
}

/// Training goal presets with community-calibrated Krea 2 defaults.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum TrainPreset {
    #[default]
    Character,
    Style,
    Object,
    MaxDetail,
}

impl TrainPreset {
    pub fn label(self) -> &'static str {
        match self {
            TrainPreset::Character => "Character",
            TrainPreset::Style => "Style",
            TrainPreset::Object => "Object",
            TrainPreset::MaxDetail => "Max Detail",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            TrainPreset::Character => "Faces & people — rank 32, lr 1e-4, 1500 steps, anti-crunch lock.",
            TrainPreset::Style => "Art styles & aesthetics — rank 32/16, lr 8e-5, 1200 steps, softer alpha.",
            TrainPreset::Object => "Products, outfits & props — rank 32, lr 1e-4, 1200 steps, multi-res buckets.",
            TrainPreset::MaxDetail => "Long attention-only run — rank 64, lr 5e-5, 2500 steps, max prompt adherence.",
        }
    }

    pub fn default_steps(self) -> u32 {
        match self {
            TrainPreset::Character => 1500,
            TrainPreset::Style | TrainPreset::Object => 1200,
            TrainPreset::MaxDetail => 2500,
        }
    }

    pub fn default_rank(self) -> u16 {
        match self {
            TrainPreset::MaxDetail => 64,
            _ => 32,
        }
    }

    pub fn default_alpha(self) -> u16 {
        match self {
            TrainPreset::Style => 16,
            TrainPreset::MaxDetail => 64,
            _ => 32,
        }
    }

    pub fn default_lr(self) -> f32 {
        match self {
            TrainPreset::Character | TrainPreset::Object => 1e-4,
            TrainPreset::Style => 8e-5,
            TrainPreset::MaxDetail => 5e-5,
        }
    }

    pub fn default_preview_every(self) -> u32 {
        match self {
            TrainPreset::Character | TrainPreset::MaxDetail => 250,
            TrainPreset::Style | TrainPreset::Object => 200,
        }
    }
}

/// Complete, serializable Krea 2 training job request (used locally AND over Link).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Krea2JobConfig {
    pub lora_name: String,
    pub trigger_word: String,
    pub preset: TrainPreset,
    pub steps: u32,
    pub learning_rate: f32,
    pub rank: u16,
    pub alpha: u16,
    pub resolution: u32,
    pub preview_every: u32,
    /// Freeze `first`, `last.linear`, `tmlp.*`, `tproj.1` to prevent Turbo edge noise.
    pub anti_crunch: bool,
    /// Generate live sample previews at Step 0 and every `preview_every` steps.
    pub live_previews: bool,
    /// Optional custom prompts; empty fields fall back to clean preset defaults.
    pub prompt_subject: String,
    pub prompt_scene: String,
    pub prompt_control: String,
    /// Which model the LoRA is for.
    pub base: BaseModel,
    /// Draw previews the Turbo way (8 steps) when the files for it are there.
    pub turbo_previews: bool,
    /// Save a checkpoint every this many steps; 0 saves one with each preview.
    pub checkpoint_every: u32,
    /// How many times each image is seen per epoch.
    pub repeats: u32,
    pub batch_size: u32,
    /// Steps whose gradients are added up before the weights change.
    pub grad_accum: u32,
    pub optimizer: Optimizer,
    /// Share of the LoRA's neurons left out at each step (0 = none).
    pub network_dropout: f32,
    pub seed: u32,
    /// Steps a run this one continues had already trained. Every step this
    /// run reports (progress, previews, checkpoints) is counted from there.
    pub step_offset: u32,
    /// The learning rate this LoRA's first run started at, for a run that
    /// continues another (0: this is the first, or a run from before this was
    /// kept). A run's own `learning_rate` is already where its schedule had
    /// got to, so what comes after is worked out from this one — otherwise
    /// each run trained on from the last would start lower than it, until
    /// more training changed nothing.
    pub first_learning_rate: f32,
}

impl Default for Krea2JobConfig {
    fn default() -> Self {
        let preset = TrainPreset::Character;
        Self {
            lora_name: "my_krea2_lora".into(),
            trigger_word: "sks".into(),
            preset,
            steps: preset.default_steps(),
            learning_rate: preset.default_lr(),
            rank: preset.default_rank(),
            alpha: preset.default_alpha(),
            resolution: 1024,
            preview_every: preset.default_preview_every(),
            anti_crunch: true,
            live_previews: true,
            prompt_subject: String::new(),
            prompt_scene: String::new(),
            prompt_control: String::new(),
            base: BaseModel::Krea2,
            turbo_previews: true,
            checkpoint_every: 0,
            repeats: 1,
            batch_size: 1,
            grad_accum: 1,
            optimizer: Optimizer::Auto,
            network_dropout: 0.0,
            seed: 42,
            step_offset: 0,
            first_learning_rate: 0.0,
        }
    }
}

impl Krea2JobConfig {
    /// Apply a preset's calibrated defaults while preserving name, trigger, and
    /// user-edited custom prompts.
    pub fn apply_preset(&mut self, preset: TrainPreset) {
        self.preset = preset;
        self.steps = preset.default_steps();
        self.learning_rate = preset.default_lr();
        self.rank = preset.default_rank();
        self.alpha = preset.default_alpha();
        self.preview_every = preset.default_preview_every();
    }

    /// Safe filesystem stem for the output `.safetensors`: ASCII letters,
    /// digits, `_` and `-` only, at most 64 characters, never empty and never a
    /// name Windows reserves (`con`, `nul`, `com1`, …).
    pub fn clean_name(&self) -> String {
        let s: String = self
            .lora_name
            .trim()
            .chars()
            .take(64)
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        let low = s.to_ascii_lowercase();
        let reserved = matches!(low.as_str(), "con" | "prn" | "aux" | "nul")
            || (low.len() == 4
                && (low.starts_with("com") || low.starts_with("lpt"))
                && low.ends_with(|c: char| c.is_ascii_digit()));
        if s.is_empty() {
            "krea2_lora".into()
        } else if reserved {
            format!("lora_{s}")
        } else {
            s
        }
    }

    /// This job with every number inside the range the trainer is run with
    /// and every text safe to write into its files.
    ///
    /// [`run_training`] applies it to every job, so one that came over Link —
    /// from another app version, or from a paired device sending whatever it
    /// likes — can't ask this PC for a million steps, a NaN learning rate, or
    /// smuggle extra options into the trainer's prompt file.
    pub fn sanitized(&self) -> Self {
        let steps = self.steps.clamp(MIN_STEPS, MAX_STEPS);
        Self {
            lora_name: self.clean_name(),
            trigger_word: clean_text(&self.trigger_word, 64),
            preset: self.preset,
            steps,
            learning_rate: if self.learning_rate.is_finite() {
                self.learning_rate.clamp(1e-6, 1e-3)
            } else {
                self.preset.default_lr()
            },
            rank: self.rank.clamp(4, 128),
            alpha: self.alpha.clamp(1, 128),
            resolution: self.resolution.clamp(512, 1280),
            preview_every: self.preview_every.clamp(50, steps),
            anti_crunch: self.anti_crunch,
            live_previews: self.live_previews,
            prompt_subject: clean_text(&self.prompt_subject, MAX_PROMPT_CHARS),
            prompt_scene: clean_text(&self.prompt_scene, MAX_PROMPT_CHARS),
            prompt_control: clean_text(&self.prompt_control, MAX_PROMPT_CHARS),
            base: self.base,
            turbo_previews: self.turbo_previews,
            checkpoint_every: if self.checkpoint_every == 0 { 0 } else { self.checkpoint_every.clamp(50, steps) },
            repeats: self.repeats.clamp(1, 20),
            batch_size: self.batch_size.clamp(1, 8),
            grad_accum: self.grad_accum.clamp(1, 16),
            optimizer: self.optimizer,
            network_dropout: if self.network_dropout.is_finite() { self.network_dropout.clamp(0.0, 0.5) } else { 0.0 },
            seed: self.seed,
            step_offset: self.step_offset.min(MAX_STEPS * 4),
            first_learning_rate: if self.first_learning_rate.is_finite() { self.first_learning_rate.clamp(0.0, 1e-3) } else { 0.0 },
        }
    }

    /// The learning rate this LoRA's first run started at: this run's own,
    /// unless it continues another. (For one that does and doesn't say — a
    /// run from before that was kept — the preset's, the likeliest.)
    pub fn starting_rate(&self) -> f32 {
        if self.first_learning_rate > 0.0 {
            self.first_learning_rate
        } else if self.step_offset > 0 {
            self.preset.default_lr()
        } else {
            self.learning_rate
        }
    }

    /// The job that trains this one's finished LoRA for `more` steps more,
    /// from `done`. Gently — at three tenths of the rate the first run
    /// started at — since the LoRA is already where its schedule left it;
    /// and the same again however many times it is asked for.
    pub fn extended(&self, done: u32, more: u32) -> Krea2JobConfig {
        let first = self.starting_rate();
        Krea2JobConfig {
            steps: more,
            step_offset: done,
            learning_rate: (first * 0.3).max(1e-6),
            first_learning_rate: first,
            ..self.clone()
        }
    }

    /// The job that carries on from `done` steps of this one toward its
    /// `steps`: the steps that are left, at the learning rate this run's
    /// cosine schedule had reached by then. `None` when fewer than
    /// [`MIN_STEPS`] would be left.
    ///
    /// (The trainer's own `--resume` restores the optimizer but starts its
    /// step count — and so its learning-rate schedule and its step limit —
    /// from zero again, so a run is carried on as a new one that loads the
    /// checkpoint's weights.)
    pub fn continued(&self, done: u32) -> Option<Krea2JobConfig> {
        let total = self.step_offset.saturating_add(self.steps);
        let left = total.checked_sub(done).filter(|left| *left >= MIN_STEPS)?;
        // Where this run's own schedule was at `done`.
        let through = (done.saturating_sub(self.step_offset) as f32 / self.steps.max(1) as f32).clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * through).cos());
        Some(Krea2JobConfig {
            steps: left,
            step_offset: done,
            // Never so low that the rest of the run learns nothing.
            learning_rate: (self.learning_rate * cosine.max(0.15)).max(1e-6),
            first_learning_rate: self.starting_rate(),
            ..self.clone()
        })
    }

    /// The step this run ends at, counting what came before it.
    pub fn end_step(&self) -> u32 {
        self.step_offset.saturating_add(self.steps)
    }

    /// How often a checkpoint is saved.
    pub fn save_every(&self) -> u32 {
        let steps = self.steps.max(MIN_STEPS);
        match self.checkpoint_every {
            0 => self.preview_every.clamp(50, steps),
            n => n.clamp(50, steps),
        }
    }

    /// Build the 3 validation prompts (Subject, New Scene, No-Trigger Control).
    pub fn resolved_prompts(&self) -> [String; 3] {
        let trig = self.trigger_word.trim();
        let prefix = if trig.is_empty() { String::new() } else { format!("{trig}, ") };
        let subject = if !self.prompt_subject.trim().is_empty() {
            self.prompt_subject.trim().to_string()
        } else {
            match self.preset {
                TrainPreset::Character | TrainPreset::MaxDetail => format!(
                    "{prefix}close-up portrait, soft natural window light, crisp skin and hair detail, shallow depth of field, 85mm photograph"
                ),
                TrainPreset::Style => format!(
                    "{prefix}a sunlit coastal town perched on dramatic cliffs overlooking turquoise water, rich atmosphere, masterwork"
                ),
                TrainPreset::Object => format!(
                    "{prefix}studio product photograph on warm matte stone surface, soft directional lighting, ultra crisp detail"
                ),
            }
        };
        let scene = if !self.prompt_scene.trim().is_empty() {
            self.prompt_scene.trim().to_string()
        } else {
            match self.preset {
                TrainPreset::Character | TrainPreset::MaxDetail => format!(
                    "{prefix}candid medium shot walking through a rainy neon Tokyo street at dusk, cinematic lighting, natural expression"
                ),
                TrainPreset::Style => format!(
                    "{prefix}an astronaut standing in a quiet ancient forest filled with glowing fireflies at twilight"
                ),
                TrainPreset::Object => format!(
                    "{prefix}placed on a rustic wooden cafe table beside a ceramic cup in morning sunlight, editorial photo"
                ),
            }
        };
        let control = if !self.prompt_control.trim().is_empty() {
            self.prompt_control.trim().to_string()
        } else {
            match self.preset {
                TrainPreset::Style => {
                    "a quiet modern living room with warm afternoon light through sheer curtains, crisp editorial photograph".into()
                }
                _ => "candid portrait of a random person outdoors in soft overcast daylight, natural skin texture, 50mm photo".into(),
            }
        };
        [subject, scene, control]
    }
}

/// Fewest and most steps a run is given (the Advanced field offers 100–6000).
pub const MIN_STEPS: u32 = 50;
pub const MAX_STEPS: u32 = 10_000;
/// Longest preview prompt kept.
const MAX_PROMPT_CHARS: usize = 600;

/// `text` as one clean line of at most `max_chars`: control characters and
/// line breaks become spaces, and nothing in it can read as an option in
/// musubi-tuner's prompt file — that file is one prompt per line, a leading
/// `#` is a comment, and ` --x value` after the prompt sets an option (`--i`
/// names an image file to read), so runs of `-` are cut down to one.
fn clean_text(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for c in text.chars() {
        let c = if c.is_control() { ' ' } else { c };
        if c == '-' && last_dash {
            continue;
        }
        last_dash = c == '-';
        out.push(c);
    }
    let one_line = out.split_whitespace().collect::<Vec<_>>().join(" ");
    one_line.trim_start_matches('#').trim().chars().take(max_chars).collect::<String>().trim().to_string()
}

/// What files/components are already installed locally for Krea 2 training.
#[derive(Clone, Debug, Default)]
pub struct InstallStatus {
    /// The model these are the files of.
    pub base: BaseModel,
    pub python: Option<PathBuf>,
    pub musubi_dir: Option<PathBuf>,
    /// The model that is trained on (Krea 2 RAW, or Z-Image base).
    pub raw_dit: Option<PathBuf>,
    /// Krea 2 only: the full Turbo model, for previews without block swap.
    pub turbo_dit: Option<PathBuf>,
    /// Krea 2 only: the Turbo LoRA in the trainer's format, for previews on
    /// any card.
    pub turbo_lora: Option<PathBuf>,
    pub text_encoder: Option<PathBuf>,
    pub vae: Option<PathBuf>,
}

impl InstallStatus {
    pub fn ready(&self) -> bool {
        self.python.is_some()
            && self.musubi_dir.is_some()
            && self.raw_dit.is_some()
            && self.text_encoder.is_some()
            && self.vae.is_some()
    }

    pub fn missing_summary(&self) -> Vec<&'static str> {
        let krea2 = self.base == BaseModel::Krea2;
        let mut m = Vec::new();
        if self.python.is_none() {
            m.push("Training Python environment");
        }
        if self.musubi_dir.is_none() {
            m.push("Musubi Tuner (training engine)");
        }
        if self.raw_dit.is_none() {
            m.push(if krea2 { "Krea 2 RAW model (~26.3 GB)" } else { "Z-Image base model (~12.3 GB)" });
        }
        if self.text_encoder.is_none() {
            m.push(if krea2 { "Qwen3-VL 4B encoder (~8.9 GB)" } else { "Qwen3 4B encoder (~8.0 GB)" });
        }
        if self.vae.is_none() {
            m.push(if krea2 { "Qwen-Image VAE (~243 MB)" } else { "Z-Image VAE (~335 MB)" });
        }
        m
    }

    /// The Turbo files previews can be drawn with.
    pub fn turbo(&self) -> TurboAssets {
        TurboAssets { dit: self.turbo_dit.is_some(), lora: self.turbo_lora.is_some() }
    }

    /// Bytes [`run_setup`] would still download for `plan`.
    pub fn bytes_to_download(&self, plan: SetupPlan) -> u64 {
        let krea2 = self.base == BaseModel::Krea2;
        let mut need = 0;
        if self.python.is_none() || self.musubi_dir.is_none() {
            need += SIZE_TRAINER_ENV;
        }
        if self.raw_dit.is_none() {
            need += if krea2 { SIZE_KREA2_RAW } else { SIZE_ZIMAGE_DIT };
        }
        if self.text_encoder.is_none() {
            need += if krea2 { SIZE_KREA2_TE } else { SIZE_ZIMAGE_TE };
        }
        if self.vae.is_none() {
            need += if krea2 { SIZE_KREA2_VAE } else { SIZE_ZIMAGE_VAE };
        }
        if krea2 && plan.turbo_lora && self.turbo_lora.is_none() {
            need += SIZE_KREA2_TURBO_LORA;
        }
        if krea2 && plan.turbo_dit && self.turbo_dit.is_none() {
            need += SIZE_KREA2_TURBO;
        }
        need
    }
}

/// What a setup run is to get.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SetupPlan {
    pub base: BaseModel,
    /// Krea 2: the Turbo LoRA (~470 MB), for fast previews on any card.
    pub turbo_lora: bool,
    /// Krea 2: the full Turbo model (~26.3 GB), for cards that train without
    /// block swap.
    pub turbo_dit: bool,
}

impl SetupPlan {
    /// What training `base` needs, with the small Turbo LoRA for Krea 2.
    pub fn for_base(base: BaseModel) -> SetupPlan {
        SetupPlan { base, turbo_lora: base == BaseModel::Krea2, turbo_dit: false }
    }
}

/// Root folder for training engine + run outputs (`<models_root>/training`).
pub fn training_root() -> PathBuf {
    crate::tagger::models_root().join("training")
}

/// Shared ComfyUI root (`<models_root>/comfyui`).
pub fn comfy_root() -> PathBuf {
    crate::tagger::models_root().join("comfyui")
}

/// ComfyUI's LoRA folder where finished Krea 2 LoRAs land so Generate sees them immediately.
pub fn comfy_loras_dir() -> PathBuf {
    comfy_root().join("ComfyUI").join("models").join("loras")
}

/// The standalone Python inside `base` (`<base>/python/...`).
fn standalone_python(base: &Path) -> PathBuf {
    if cfg!(windows) {
        base.join("python").join("python.exe")
    } else {
        base.join("python").join("bin").join("python3")
    }
}

/// ComfyUI's Python (Generate's). Training only ever *reads* it — as the base
/// of its own environment, for the PyTorch already installed there — and never
/// installs anything into it.
fn comfy_python() -> PathBuf {
    standalone_python(&comfy_root())
}

/// Training's own standalone Python, downloaded only when ComfyUI's isn't there.
fn own_python() -> PathBuf {
    standalone_python(&training_root())
}

/// The trainer's private Python environment (`<models_root>/training/venv`): a
/// virtual environment on top of [`comfy_python`] or [`own_python`] that sees
/// the base's PyTorch but keeps musubi-tuner's pinned packages (transformers,
/// diffusers, accelerate, …) to itself, so setting up training can never
/// change what Text to Image runs on.
pub fn train_env_dir() -> PathBuf {
    training_root().join("venv")
}

fn env_python(env: &Path) -> PathBuf {
    if cfg!(windows) {
        env.join("Scripts").join("python.exe")
    } else {
        env.join("bin").join("python")
    }
}

/// The `home = …` folder a virtual environment was made from.
fn env_home(env: &Path) -> Option<PathBuf> {
    let cfg = std::fs::read_to_string(env.join("pyvenv.cfg")).ok()?;
    cfg.lines().find_map(|l| {
        let (k, v) = l.split_once('=')?;
        (k.trim() == "home").then(|| PathBuf::from(v.trim()))
    })
}

/// Whether the environment in `env` is complete for this app's trainer commit
/// and the Python it was built on is still there (deleting ComfyUI's folder
/// would otherwise leave a broken environment that looks installed).
fn env_ready(env: &Path) -> bool {
    env_python(env).is_file()
        && std::fs::read_to_string(env.join(ENV_OK_FILE)).is_ok_and(|s| s.trim() == MUSUBI_REF)
        && env_home(env).is_some_and(|home| home.is_dir())
}

/// Musubi-tuner checkout root (`<models_root>/training/musubi-tuner`).
pub fn musubi_root() -> PathBuf {
    training_root().join("musubi-tuner")
}

/// Whether `root` holds the pinned trainer commit, scripts included.
fn musubi_ready(root: &Path) -> bool {
    std::fs::read_to_string(root.join(MUSUBI_REF_FILE)).is_ok_and(|s| s.trim() == MUSUBI_REF)
        && [BaseModel::Krea2, BaseModel::ZImage]
            .iter()
            .flat_map(|base| base.scripts())
            .all(|name| musubi_script(root, name).is_some())
}

/// Files only training uses (`<models_root>/training/models`): they would
/// only clutter Generate's pickers in ComfyUI's folders.
fn training_models_dir() -> PathBuf {
    training_root().join("models")
}

/// The Turbo LoRA converted to the trainer's own key names.
fn turbo_lora_path() -> PathBuf {
    training_models_dir().join("krea2_turbo_lora_rank_64.safetensors")
}

/// Locate the Krea 2 script inside `musubi_root()` (supports both top-level and
/// `src/musubi_tuner/` layouts in kohya-ss/musubi-tuner).
fn musubi_script(root: &Path, name: &str) -> Option<PathBuf> {
    let a = root.join("src").join("musubi_tuner").join(name);
    if a.is_file() {
        return Some(a);
    }
    let b = root.join(name);
    if b.is_file() {
        return Some(b);
    }
    None
}

fn find_first_existing(dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    candidates.iter().map(|c| dir.join(c)).find(|p| p.is_file())
}

/// Inspect local disk for everything required to train Krea 2 LoRAs.
///
/// Only full-precision (bf16) weights count. musubi-tuner quantizes them to
/// fp8 itself while loading; ComfyUI's ready-made `*_fp8_scaled` files (what
/// Generate downloads) are a different format its Krea 2 loader doesn't read,
/// so accepting them here would only move the failure into the training run.
pub fn inspect_install() -> InstallStatus {
    inspect_install_for(BaseModel::Krea2)
}

/// [`inspect_install`] for either model. The trainer and its environment are
/// the same for both; the weights are each model's own.
pub fn inspect_install_for(base: BaseModel) -> InstallStatus {
    let env = train_env_dir();
    let musubi = musubi_root();
    let turbo_lora = turbo_lora_path();
    InstallStatus {
        python: env_ready(&env).then(|| env_python(&env)),
        musubi_dir: musubi_ready(&musubi).then_some(musubi),
        turbo_lora: (base == BaseModel::Krea2 && turbo_lora.is_file()).then_some(turbo_lora),
        ..weights_in(&comfy_root().join("ComfyUI").join("models"), base)
    }
}

/// The training weights for `base` present in a ComfyUI `models` folder.
fn weights_in(models: &Path, base: BaseModel) -> InstallStatus {
    let diff = models.join("diffusion_models");
    match base {
        BaseModel::Krea2 => InstallStatus {
            base,
            raw_dit: find_first_existing(&diff, &["krea2_raw_bf16.safetensors", "raw.safetensors"]),
            turbo_dit: find_first_existing(&diff, &["krea2_turbo_bf16.safetensors", "turbo.safetensors"]),
            text_encoder: find_first_existing(&models.join("text_encoders"), &["qwen3vl_4b_bf16.safetensors"]),
            vae: find_first_existing(&models.join("vae"), &["qwen_image_vae.safetensors"]),
            ..Default::default()
        },
        // The base model, not the Turbo one Generate draws with: a LoRA
        // trained on the distilled model undoes its distillation.
        BaseModel::ZImage => InstallStatus {
            base,
            raw_dit: find_first_existing(&diff, &["z_image_bf16.safetensors"]),
            text_encoder: find_first_existing(&models.join("text_encoders"), &["qwen_3_4b.safetensors"]),
            vae: find_first_existing(&models.join("vae"), &["ae.safetensors"]),
            ..Default::default()
        },
    }
}

/// Progress messages emitted during setup or training (consumed by both the
/// local UI and the Link host RPC streamer).
#[derive(Clone, Debug)]
pub enum EngineEvent {
    Stage(String),
    Log(String),
    Progress {
        step: u32,
        total_steps: u32,
        loss: Option<f32>,
        secs_per_step: Option<f32>,
    },
    Preview {
        step: u32,
        role: PromptRole,
        path: PathBuf,
    },
    Checkpoint {
        step: u32,
        path: PathBuf,
    },
}

/// What setup and training answer when the user stops them.
pub(crate) const CANCELLED: &str = "Cancelled";

/// Set up everything missing for local Krea 2 LoRA training: the pinned
/// `musubi-tuner`, a private Python environment for it, and the public
/// Comfy-Org Krea 2 RAW / Qwen3-VL 4B / Qwen-Image VAE weights.
///
/// Nothing is installed into ComfyUI's Python: musubi-tuner pins its own
/// transformers / diffusers / accelerate / huggingface-hub versions, and
/// putting those where Text to Image runs could break it.
///
/// `plan` says for which model, and which of the optional Turbo files for
/// previews to get as well. Whatever is already there is left as it is, so
/// this is also how the Turbo files are added to a finished setup.
pub fn run_setup(plan: SetupPlan, cancel: &AtomicBool, emit: &mut dyn FnMut(EngineEvent)) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let _ = (plan, cancel, emit);
        Err("Local LoRA training needs an NVIDIA or AMD GPU (use Link to train on another PC).".into())
    }
    #[cfg(not(target_os = "macos"))]
    {
        setup_steps(plan, cancel, emit)
    }
}

#[cfg(not(target_os = "macos"))]
fn setup_steps(plan: SetupPlan, cancel: &AtomicBool, emit: &mut dyn FnMut(EngineEvent)) -> Result<(), String> {
    let stop_if_cancelled = || if cancel.load(Ordering::SeqCst) { Err(CANCELLED.to_string()) } else { Ok(()) };
    let root = training_root();
    let models = comfy_root().join("ComfyUI").join("models");
    std::fs::create_dir_all(&root).map_err(|e| format!("create training dir: {e}"))?;
    // Before the first byte: a download that fills the drive 30 GB in helps
    // nobody. (What a stopped download already fetched counts as still
    // needed, so this errs on the side of asking for too much room.)
    let need = inspect_install_for(plan.base).bytes_to_download(plan);
    if need > 0 {
        runs::check_free_space(&root, need + 2 * GB, "the training setup")?;
    }
    for sub in ["diffusion_models", "text_encoders", "vae", "loras"] {
        std::fs::create_dir_all(models.join(sub)).map_err(|e| format!("create models dir: {e}"))?;
    }

    // 1. The trainer's source, at the pinned commit.
    let musubi = musubi_root();
    if !musubi_ready(&musubi) {
        emit(EngineEvent::Stage("Downloading Musubi Tuner (Krea 2 trainer)…".into()));
        let zip = root.join("musubi-tuner.zip");
        download_file(&musubi_zip_url(), &zip, "Musubi Tuner", cancel, emit)?;
        emit(EngineEvent::Stage("Extracting Musubi Tuner…".into()));
        let unpack = root.join("musubi-tuner.unpack");
        remove_dir_if_there(&unpack)?;
        extract_zip(&zip, &unpack)?;
        let _ = std::fs::remove_file(&zip);
        // A GitHub archive holds one top folder (`musubi-tuner-<commit>`).
        let top = only_subdir(&unpack).ok_or("The Musubi Tuner download had an unexpected layout")?;
        remove_dir_if_there(&musubi)?;
        std::fs::rename(&top, &musubi).map_err(|e| format!("move musubi-tuner: {e}"))?;
        let _ = std::fs::remove_dir_all(&unpack);
        std::fs::write(musubi.join(MUSUBI_REF_FILE), MUSUBI_REF).map_err(|e| format!("mark musubi-tuner: {e}"))?;
        // Its packages belong to whichever trainer was here before.
        let _ = std::fs::remove_file(train_env_dir().join(ENV_OK_FILE));
    }
    stop_if_cancelled()?;

    // 2. The trainer's own Python environment.
    let env = train_env_dir();
    if !env_ready(&env) {
        let base = base_python(cancel, emit)?;
        stop_if_cancelled()?;
        emit(EngineEvent::Stage("Creating the training environment…".into()));
        remove_dir_if_there(&env)?;
        let base_s = base.to_string_lossy().to_string();
        let env_s = env.to_string_lossy().to_string();
        // `--system-site-packages`: the environment sees the base's PyTorch
        // (no second multi-GB copy), while everything pip installs from here
        // on lands in the environment and shadows the base's version.
        run_cmd_logged(&root, &base_s, &["-m", "venv", "--system-site-packages", &env_s], &[], cancel, emit)?;
        let env_py = env_python(&env);
        if !env_py.is_file() {
            return Err("Couldn't create the training environment (no Python in it).".into());
        }
        let env_py_s = env_py.to_string_lossy().to_string();

        emit(EngineEvent::Stage("Installing Krea 2 training packages…".into()));
        // musubi-tuner's own requirement list (its pyproject.toml pins exact
        // versions for this commit) rather than a list kept by hand here.
        run_cmd_logged(
            &musubi,
            &env_py_s,
            &["-m", "pip", "install", "--no-warn-script-location", "--disable-pip-version-check", "-e", "."],
            &[],
            cancel,
            emit,
        )?;
        stop_if_cancelled()?;

        // The packages must not have swapped the GPU build of PyTorch for
        // another one: say so now instead of training on the CPU for days.
        emit(EngineEvent::Stage("Checking PyTorch can use the GPU…".into()));
        run_cmd_logged(&musubi, &env_py_s, &["-c", TORCH_GPU_CHECK], &[], cancel, emit).map_err(|e| {
            if e == CANCELLED { e } else { format!("PyTorch in the training environment can't use this PC's GPU ({e}).") }
        })?;
        std::fs::write(env.join(ENV_OK_FILE), MUSUBI_REF).map_err(|e| format!("mark training environment: {e}"))?;
    }
    stop_if_cancelled()?;

    // 3. The model's training weights (ungated Comfy-Org repositories).
    let status = inspect_install_for(plan.base);
    // (url, folder in ComfyUI's models, file name, what to call it, size)
    let weights: [(bool, &str, &str, &str, &str, &str); 3] = match plan.base {
        BaseModel::Krea2 => [
            (status.vae.is_none(), KREA2_VAE_URL, "vae", "qwen_image_vae.safetensors", "Qwen-Image VAE", "~243 MB"),
            (status.text_encoder.is_none(), KREA2_TE_BF16_URL, "text_encoders", "qwen3vl_4b_bf16.safetensors", "Qwen3-VL 4B encoder", "~8.9 GB"),
            (status.raw_dit.is_none(), KREA2_RAW_URL, "diffusion_models", "krea2_raw_bf16.safetensors", "Krea 2 RAW base model", "~26.3 GB"),
        ],
        BaseModel::ZImage => [
            (status.vae.is_none(), ZIMAGE_VAE_URL, "vae", "ae.safetensors", "Z-Image VAE", "~335 MB"),
            (status.text_encoder.is_none(), ZIMAGE_TE_URL, "text_encoders", "qwen_3_4b.safetensors", "Qwen3 4B encoder", "~8.0 GB"),
            (status.raw_dit.is_none(), ZIMAGE_DIT_URL, "diffusion_models", "z_image_bf16.safetensors", "Z-Image base model", "~12.3 GB"),
        ],
    };
    for (missing, url, folder, file, what, size) in weights {
        if missing {
            emit(EngineEvent::Stage(format!("Downloading {what} ({size})…")));
            download_file(url, &models.join(folder).join(file), what, cancel, emit)?;
        }
    }

    // 4. Krea 2: the Turbo files previews are drawn with (both optional).
    if plan.base == BaseModel::Krea2 {
        if plan.turbo_lora && status.turbo_lora.is_none() {
            fetch_turbo_lora(&musubi, &env_python(&env), cancel, emit)?;
        }
        if plan.turbo_dit && status.turbo_dit.is_none() {
            emit(EngineEvent::Stage("Downloading Krea 2 Turbo model for previews (~26.3 GB)…".into()));
            download_file(
                KREA2_TURBO_URL,
                &models.join("diffusion_models").join("krea2_turbo_bf16.safetensors"),
                "Krea 2 Turbo",
                cancel,
                emit,
            )?;
        }
    }

    let after = inspect_install_for(plan.base);
    if !after.ready() {
        return Err(format!("Setup finished but still missing: {}", after.missing_summary().join(", ")));
    }
    emit(EngineEvent::Stage(format!("{} trainer is ready", plan.base.label())));
    Ok(())
}

/// Download the Turbo LoRA and convert it to the trainer's format.
///
/// Comfy-Org publishes it with ComfyUI's key names
/// (`diffusion_model.blocks.0.attn.gate.lora_down.weight`); the trainer's
/// `--turbo_lora` reads its own (`lora_unet_blocks_0_attn_gate.…`, with an
/// `alpha` per module). The trainer's own `convert_lora.py` does exactly that
/// renaming. A failure here is not a failed setup: previews then run on the
/// RAW model, as they did before.
#[cfg(not(target_os = "macos"))]
fn fetch_turbo_lora(musubi: &Path, python: &Path, cancel: &AtomicBool, emit: &mut dyn FnMut(EngineEvent)) -> Result<(), String> {
    let dir = training_models_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("create training models dir: {e}"))?;
    let downloaded = dir.join("krea2_turbo_lora_comfy.safetensors");
    emit(EngineEvent::Stage("Downloading Krea 2 Turbo LoRA for fast previews (~470 MB)…".into()));
    download_file(KREA2_TURBO_LORA_URL, &downloaded, "Krea 2 Turbo LoRA", cancel, emit)?;

    emit(EngineEvent::Stage("Converting the Turbo LoRA for the trainer…".into()));
    let converted = turbo_lora_path();
    let tmp = crate::net::part_path(&converted);
    let _ = std::fs::remove_file(&tmp);
    let result = match musubi_script(musubi, "convert_lora.py") {
        None => Err("convert_lora.py missing from musubi-tuner".to_string()),
        Some(script) => run_cmd_logged(
            musubi,
            &python.to_string_lossy(),
            &[
                &script.to_string_lossy(),
                "--input",
                &downloaded.to_string_lossy(),
                "--output",
                &tmp.to_string_lossy(),
                "--target",
                "default",
            ],
            &[("PYTHONPATH", musubi.join("src").to_string_lossy().to_string()), ("PYTHONIOENCODING", "utf-8".into())],
            cancel,
            emit,
        ),
    };
    let result = result.and_then(|()| {
        // A LoRA the trainer would find nothing in is worse than none: it
        // would draw 8-step previews on a model that needs 24.
        if !lora_has_trainer_keys(&tmp) {
            return Err("the converted file isn't in the trainer's format".to_string());
        }
        std::fs::rename(&tmp, &converted).map_err(|e| format!("keep the converted Turbo LoRA: {e}"))
    });
    let _ = std::fs::remove_file(&tmp);
    match result {
        Ok(()) => {
            let _ = std::fs::remove_file(&downloaded);
            Ok(())
        }
        Err(e) if e == CANCELLED => Err(e),
        Err(e) => {
            let _ = std::fs::remove_file(&downloaded);
            emit(EngineEvent::Log(format!("Couldn't prepare the Turbo LoRA ({e}); previews will use the RAW model.")));
            Ok(())
        }
    }
}

/// The JSON header of a `.safetensors` file: 8 bytes of length, then that
/// many bytes of JSON. `None` for anything else.
fn read_safetensors_header(path: &Path) -> Option<(serde_json::Map<String, serde_json::Value>, u64)> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len).ok()?;
    let len = u64::from_le_bytes(len);
    // (A LoRA's header is tens of kilobytes; 100 MB is the format's own cap.)
    if len == 0 || len > 100_000_000 || len + 8 > file.metadata().ok()?.len() {
        return None;
    }
    let mut json = vec![0u8; len as usize];
    file.read_exact(&mut json).ok()?;
    match serde_json::from_slice(&json).ok()? {
        serde_json::Value::Object(map) => Some((map, len)),
        _ => None,
    }
}

/// Whether a LoRA file is in the trainer's own format: modules named
/// `lora_unet_…`, each with its `lora_down`.
fn lora_has_trainer_keys(path: &Path) -> bool {
    read_safetensors_header(path)
        .is_some_and(|(header, _)| header.keys().any(|k| k.starts_with("lora_unet_") && k.ends_with(".lora_down.weight")))
}

/// Run by the training environment's Python at the end of setup: fails unless
/// PyTorch imports and reports a usable GPU (AMD's ROCm build answers through
/// the same `torch.cuda` API).
#[cfg(not(target_os = "macos"))]
const TORCH_GPU_CHECK: &str = "import sys, torch\n\
print('PyTorch', torch.__version__)\n\
sys.exit(0 if torch.cuda.is_available() else 'PyTorch ' + torch.__version__ + ' reports no usable GPU')\n";

/// The Python the training environment is built on, with a working PyTorch.
///
/// ComfyUI's, when Generate has set it up: its PyTorch (NVIDIA's or AMD's) is
/// reused as is and nothing is written there. Otherwise training downloads a
/// standalone Python of its own into the training folder, so setting up
/// training first can never race or half-build Generate's install.
#[cfg(not(target_os = "macos"))]
fn base_python(cancel: &AtomicBool, emit: &mut dyn FnMut(EngineEvent)) -> Result<PathBuf, String> {
    let shared = comfy_python();
    if shared.is_file() && python_has_torch(&shared) {
        emit(EngineEvent::Log("Using the PyTorch already installed for Generate.".into()));
        return Ok(shared);
    }
    if let Some(card) = crate::voice::rocm_card() {
        // AMD's PyTorch build is installed by Generate's setup; a second
        // installer for it here would be a second place to get it wrong.
        return Err(format!(
            "This PC has an AMD GPU ({card}). Run Generate → Setup Requirements once (it installs AMD's PyTorch), then set up training again."
        ));
    }

    let root = training_root();
    let own = own_python();
    if !own.is_file() {
        emit(EngineEvent::Stage("Downloading standalone Python…".into()));
        let tarball = root.join("python.tar.gz");
        download_file(&crate::pixal3d::py_tarball_url(), &tarball, "Python", cancel, emit)?;
        emit(EngineEvent::Stage("Extracting Python…".into()));
        run_cmd_logged(&root, "tar", &["-xzf", "python.tar.gz"], &[], cancel, emit)?;
        let _ = std::fs::remove_file(&tarball);
        if !own.is_file() {
            return Err("Python didn't extract where it was expected.".into());
        }
    }
    if !python_has_torch(&own) {
        emit(EngineEvent::Stage("Installing PyTorch…".into()));
        let own_s = own.to_string_lossy().to_string();
        // The same build Generate installs (CUDA 12.8 covers RTX 50-series).
        run_cmd_logged(
            &root,
            &own_s,
            &[
                "-m",
                "pip",
                "install",
                "--no-warn-script-location",
                "--disable-pip-version-check",
                "torch==2.8.0",
                "torchvision==0.23.0",
                "--index-url",
                "https://download.pytorch.org/whl/cu128",
            ],
            &[],
            cancel,
            emit,
        )?;
    }
    Ok(own)
}

/// Whether `python -c "import torch"` works there.
#[cfg(not(target_os = "macos"))]
fn python_has_torch(python: &Path) -> bool {
    let mut cmd = Command::new(python);
    cmd.args(["-c", "import torch"]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    crate::pixal3d::hide_window(&mut cmd);
    cmd.status().is_ok_and(|s| s.success())
}

/// Delete `dir` and everything in it; fine when it isn't there.
fn remove_dir_if_there(dir: &Path) -> Result<(), String> {
    match std::fs::remove_dir_all(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("remove {}: {e}", dir.display())),
    }
}

/// The one folder inside `dir`, when there is exactly one.
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn only_subdir(dir: &Path) -> Option<PathBuf> {
    let mut dirs = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.is_dir());
    let first = dirs.next()?;
    dirs.next().is_none().then_some(first)
}

/// Format a `musubi-tuner` dataset `.toml` for Krea 2 multi-resolution aspect bucketing.
pub fn build_dataset_toml(image_dir: &Path, cache_dir: &Path, cfg: &Krea2JobConfig) -> String {
    let img_s = toml_escape_path(image_dir);
    let cache_s = toml_escape_path(cache_dir);
    let res = cfg.resolution.clamp(512, 1280);
    let batch = cfg.batch_size.clamp(1, 8);
    let repeats = cfg.repeats.clamp(1, 20);
    format!(
        "[general]\n\
         resolution = [{res}, {res}]\n\
         caption_extension = \".txt\"\n\
         batch_size = {batch}\n\
         enable_bucket = true\n\
         bucket_no_upscale = false\n\
         \n\
         [[datasets]]\n\
         image_directory = \"{img_s}\"\n\
         cache_directory = \"{cache_s}\"\n\
         num_repeats = {repeats}\n"
    )
}

/// Build the `sample_prompts.txt` file for fixed-seed live preview generation.
pub fn build_sample_prompts(cfg: &Krea2JobConfig, preview_mode: SamplePreviewMode) -> String {
    let [p0, p1, p2] = cfg.resolved_prompts();
    let res = cfg.resolution.clamp(512, 1024);
    let flags = match cfg.base {
        // Turbo (the model itself, or its LoRA on RAW): 8 steps, no CFG.
        BaseModel::Krea2 if preview_mode.is_turbo() => format!("--w {res} --h {res} --s 8 --l 1"),
        BaseModel::Krea2 => {
            format!("--w {res} --h {res} --s 24 --l 5.5 --n \"blurry, deformed, low quality, artifacts\"")
        }
        // The base model needs CFG (the trainer's own Z-Image example).
        BaseModel::ZImage => {
            format!("--w {res} --h {res} --fs 3 --s 20 --l 4 --n \"blurry, deformed, low quality, artifacts\"")
        }
    };
    format!(
        "# Fixed-seed live previews (Subject / New Scene / No-Trigger Control)\n\
         {p0} {flags} --d 42\n\
         {p1} {flags} --d 1337\n\
         {p2} {flags} --d 777\n"
    )
}

fn toml_escape_path(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// Output of a finished (or stopped-with-checkpoints) Krea 2 training run.
#[derive(Clone, Debug)]
pub struct RunResult {
    /// The LoRA as the trainer saved it: the finished one, or the latest
    /// checkpoint of a run that was stopped.
    pub final_lora: Option<PathBuf>,
    /// The step `final_lora` was saved at, counted from the first run's
    /// first step.
    pub final_step: u32,
    /// `final_lora` in the form ComfyUI loads: the same file for Krea 2, a
    /// converted copy for Z-Image.
    pub comfy_lora: Option<PathBuf>,
    pub output_dir: PathBuf,
    /// The run's own folder (holds `output_dir`); see [`discard_run`].
    pub run_dir: PathBuf,
    pub installed_to_comfy: Option<PathBuf>,
}

/// What a run trains on, beyond the job's numbers.
#[derive(Clone, Debug, Default)]
pub struct RunSource {
    pub dataset: DatasetSource,
    /// A LoRA to start from: a checkpoint of the run this one continues.
    pub init_weights: Option<PathBuf>,
    /// The folder of the run this one continues (its name), for the history.
    pub continued_from: String,
}

#[cfg(all(test, target_os = "linux"))]
impl RunSource {
    /// A fresh run on the images in `dir`.
    pub fn folder(dir: &Path) -> RunSource {
        RunSource { dataset: DatasetSource::flat(dir), ..Default::default() }
    }
}

/// Who a run is for, which decides where its files go and what stays on disk.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunFor {
    /// This PC's own user: the LoRA is installed into ComfyUI's LoRAs folder
    /// and the run's output (checkpoints, previews) is kept under
    /// `training/runs/`, the newest [`KEEP_RUNS`] of them.
    ThisPc,
    /// Another PC, over Link: nothing is installed on this one, and the
    /// caller removes the whole run with [`discard_run`] once the LoRA is
    /// sent — the other person's images and LoRA don't stay behind here.
    LinkPeer,
}

/// How many of this PC's own past runs keep their output folder. A run is a
/// few GB of checkpoints; the finished LoRA itself lives in ComfyUI's LoRAs
/// folder and is never touched by this.
pub const KEEP_RUNS: usize = 5;

fn runs_parent(run_for: RunFor) -> PathBuf {
    training_root().join(match run_for {
        RunFor::ThisPc => "runs",
        RunFor::LinkPeer => "link_runs",
    })
}

/// Set while a training run is using this PC's GPU, whoever started it (the
/// user here, or a Link peer): a second one at the same time would only run
/// both out of VRAM.
static TRAINING: AtomicBool = AtomicBool::new(false);

/// Holds [`TRAINING`]; released on drop, so every way out of a run frees it.
/// Also holds a lock file, so a second copy of the app on this PC can't start
/// a run on the same GPU either.
struct TrainingGuard {
    _across_apps: Option<std::fs::File>,
}

impl TrainingGuard {
    fn acquire() -> Option<TrainingGuard> {
        if TRAINING.swap(true, Ordering::SeqCst) {
            return None;
        }
        match Self::lock_across_apps() {
            Ok(file) => Some(TrainingGuard { _across_apps: file }),
            Err(()) => {
                TRAINING.store(false, Ordering::SeqCst);
                None
            }
        }
    }

    /// `Err` only when another app holds the lock; a lock file that can't be
    /// made at all doesn't stop a run.
    fn lock_across_apps() -> Result<Option<std::fs::File>, ()> {
        if cfg!(test) {
            return Ok(None);
        }
        let root = training_root();
        let _ = std::fs::create_dir_all(&root);
        let Ok(file) = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(root.join("training.lock")) else {
            return Ok(None);
        };
        match file.try_lock() {
            Ok(()) => Ok(Some(file)),
            Err(std::fs::TryLockError::WouldBlock) => Err(()),
            Err(std::fs::TryLockError::Error(_)) => Ok(None),
        }
    }
}

impl Drop for TrainingGuard {
    fn drop(&mut self) {
        TRAINING.store(false, Ordering::SeqCst);
    }
}

/// Whether a training run is using this PC's GPU right now.
pub fn training_in_progress() -> bool {
    TRAINING.load(Ordering::SeqCst)
}

/// Delete all but the `keep` most recently changed run folders in `parent`.
/// Never one an app is still training in, and never `protect` (the run a new
/// one is about to continue from).
pub(crate) fn prune_runs(parent: &Path, keep: usize, protect: Option<&Path>, emit: &mut dyn FnMut(EngineEvent)) {
    let mut runs: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(parent)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| (e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), e.path()))
        .collect();
    runs.sort_by_key(|run| std::cmp::Reverse(run.0));
    for (_, old) in runs.into_iter().skip(keep) {
        if protect == Some(old.as_path()) || runs::in_use(&old) {
            continue;
        }
        if std::fs::remove_dir_all(&old).is_ok() {
            let name = old.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            emit(EngineEvent::Log(format!("Removed old training run folder {name}")));
        }
    }
}

/// Remove a [`RunFor::LinkPeer`] run's folder (dataset, caches, checkpoints,
/// previews, LoRA). Does nothing for any other path.
pub fn discard_run(run_dir: &Path) {
    if run_dir.parent() == Some(runs_parent(RunFor::LinkPeer).as_path()) {
        let _ = std::fs::remove_dir_all(run_dir);
    }
}

/// Execute a full LoRA training run on this machine's GPU:
/// 1. Stage dataset + TOML + fixed-seed sample prompts
/// 2. Pre-cache latents (the model's VAE)
/// 3. Pre-cache text encoder outputs
/// 4. Train the LoRA with live progress, live previews, and checkpoint saving
/// 5. For [`RunFor::ThisPc`], copy the resulting LoRA into ComfyUI's `models/loras/` folder
///
/// `cfg` is run through [`Krea2JobConfig::sanitized`] first. One run at a
/// time: a second call while one is going answers with an error. The PC is
/// kept awake for as long as the run takes, and the chat model and an idle
/// ComfyUI are unloaded first: training is planned for the whole card.
pub fn run_training(
    source: &RunSource,
    cfg: &Krea2JobConfig,
    gpu: &LocalGpu,
    run_for: RunFor,
    cancel: &Arc<AtomicBool>,
    emit: &mut dyn FnMut(EngineEvent),
) -> Result<RunResult, String> {
    let _busy = TrainingGuard::acquire()
        .ok_or("Another training run is already using this PC's GPU. Try again when it finishes.")?;
    let cfg = cfg.sanitized();
    let install = inspect_install_for(cfg.base);
    if !install.ready() {
        return Err(format!(
            "The {} trainer isn't set up on this PC (missing: {}).",
            cfg.base.label(),
            install.missing_summary().join(", ")
        ));
    }

    let parent = runs_parent(run_for);
    // The run being continued must outlive the pruning below.
    let continued = source.init_weights.as_deref().and_then(|w| w.ancestors().find(|a| a.parent() == Some(parent.as_path())));
    match run_for {
        // Room for this run among the kept ones.
        RunFor::ThisPc => prune_runs(&parent, KEEP_RUNS.saturating_sub(1), continued, emit),
        // Only one run at a time, so anything here is left over from a run
        // that never got to clean up (the app was closed mid-training).
        RunFor::LinkPeer => prune_runs(&parent, 0, continued, emit),
    }
    // Checkpoints are the bulk of a run: about 14 MB per rank each.
    let checkpoints = u64::from(cfg.steps / cfg.save_every().max(1)) + 2;
    let need = checkpoints * u64::from(cfg.rank) * 15_000_000 + 2 * GB;
    runs::check_free_space(&parent, need, "this run's checkpoints")?;

    let stamp = chrono::Local::now();
    let run_dir = parent.join(format!("{}_{}", cfg.lora_name, stamp.format("%Y%m%d_%H%M%S")));

    // The LoRA a stopped run left in ComfyUI's LoRAs folder, which the run
    // that carries it on is to replace.
    let partial = match (continued, lora_destination(run_for)) {
        (Some(dir), Some(loras)) => partial_lora_of(dir, &loras),
        _ => None,
    };

    let _awake = runs::KeepAwake::new();
    free_the_gpu(emit);
    let mut log = runs::RunLog::start(
        &run_dir,
        runs::RunManifest {
            job: cfg.clone(),
            dataset_folder: source.dataset.dir.to_string_lossy().into_owned(),
            include_subfolders: source.dataset.include_subfolders,
            started: stamp.format("%Y-%m-%d %H:%M").to_string(),
            ran_on: gpu.label(),
            continued_from: source.continued_from.clone(),
            ..Default::default()
        },
    );
    let res = train_in(&run_dir, source, &cfg, gpu, install, lora_destination(run_for).as_deref(), cancel, &mut |ev| {
        if let EngineEvent::Progress { step, loss, .. } = &ev {
            log.progress(*step, *loss);
        }
        emit(ev)
    });
    // The folder may be removed next, and Windows won't with files open in it.
    log.release();
    let res = res.map(|mut run| {
        if let (Some(new), Some(old)) = (&run.installed_to_comfy, &partial)
            && replace_partial_lora(new, old)
        {
            emit(EngineEvent::Log(format!(
                "Replaced the stopped run's LoRA: {}",
                old.file_name().unwrap_or_default().to_string_lossy()
            )));
            run.installed_to_comfy = Some(old.clone());
        }
        run
    });
    let res = tidy_run(&run_dir, res, run_for, &cfg.lora_name);
    match &res {
        Ok(run) => {
            let status = if cancel.load(Ordering::SeqCst) { runs::RunStatus::Stopped } else { runs::RunStatus::Finished };
            log.manifest.last_step = log.manifest.last_step.max(run.final_step);
            log.finish(status, "", run.installed_to_comfy.as_deref());
        }
        Err(e) if e == STOPPED => log.finish(runs::RunStatus::Stopped, "", None),
        Err(e) => log.finish(runs::RunStatus::Failed, e, None),
    }
    res
}

/// The LoRA the run in `run_dir` put into `loras` when it was stopped (or
/// broke off) before its end: what a run that carries it on replaces, rather
/// than leaving a half-trained `name` beside the finished `name_2`. `None`
/// for a run that finished — its LoRA is a finished one, and stays — and
/// when the file isn't there any more.
pub(crate) fn partial_lora_of(run_dir: &Path, loras: &Path) -> Option<PathBuf> {
    let manifest = runs::RunManifest::load(run_dir).filter(|m| m.status != runs::RunStatus::Finished)?;
    let name = manifest.installed.last()?;
    // (A file name out of a file on disk: only ever a LoRA in that folder.)
    let plain = Path::new(name).file_name().is_some_and(|n| n == name.as_str()) && name.ends_with(".safetensors");
    let path = loras.join(name);
    (plain && path.is_file()).then_some(path)
}

/// Put the LoRA just installed (`new`) in the place of the one it carries on
/// (`old`). `false`, with both left as they are, when `old` can't be replaced
/// — ComfyUI has it open while it draws with it.
pub(crate) fn replace_partial_lora(new: &Path, old: &Path) -> bool {
    new != old && new.is_file() && old.is_file() && std::fs::rename(new, old).is_ok()
}

/// How long a training step takes, measured here from when the steps are
/// reported. The trainer's own figure (tqdm's) averages in the minutes a set
/// of previews takes: after every one the time left read two or three times
/// too long, and at the first step — after the Step 0 previews — as hours.
#[derive(Default)]
struct StepClock {
    last: Option<(u32, Instant)>,
    pace: Option<f32>,
    /// Previews were drawn since the last step: the wait for the next one
    /// isn't a step's.
    previews_since: bool,
}

impl StepClock {
    fn previews_drawn(&mut self) {
        self.previews_since = true;
    }

    /// `step` was reported at `now`: the seconds a step takes, once one has
    /// been timed.
    fn step(&mut self, step: u32, now: Instant) -> Option<f32> {
        match self.last {
            Some((prev, at)) if step > prev => {
                if !self.previews_since {
                    let per = now.saturating_duration_since(at).as_secs_f32() / (step - prev) as f32;
                    self.pace = Some(self.pace.map_or(per, |pace| pace * 0.7 + per * 0.3));
                }
                self.last = Some((step, now));
                self.previews_since = false;
            }
            // (The wait for the first step isn't a step's either: the model
            // is still settling onto the card — 45 s before 4.8 s steps.)
            None => {
                self.last = Some((step, now));
                self.previews_since = true;
            }
            Some(_) => {}
        }
        self.pace
    }
}

/// Give the whole graphics card to training: unload the chat model and stop
/// the ComfyUI this app started, unless it is in the middle of an image. Both
/// come back by themselves the next time they are used.
fn free_the_gpu(emit: &mut dyn FnMut(EngineEvent)) {
    if cfg!(test) {
        return;
    }
    if crate::llm::worker_loaded() {
        emit(EngineEvent::Log("Unloading the chat model to free the graphics card…".into()));
        crate::llm::release_shared_worker();
        crate::llm::wait_for_retired(Duration::from_secs(60));
    }
    #[cfg(not(target_os = "macos"))]
    crate::generate::stop_server_if_ours();
}

/// The training plan for `base` on a `backend` card with `vram_gb`.
pub fn plan_for(base: BaseModel, vram_gb: f32, backend: GpuBackend, turbo: TurboAssets) -> VramPlan {
    match base {
        BaseModel::Krea2 => super::gpu::plan_for_vram(vram_gb, backend, turbo),
        BaseModel::ZImage => super::gpu::plan_for_zimage_vram(vram_gb),
    }
}

/// Where a finished run's LoRA is installed: ComfyUI's LoRAs folder for this
/// PC's own run, nowhere for one trained for a Link peer (it is sent back, and
/// this PC's Generate list is none of that person's business).
fn lora_destination(run_for: RunFor) -> Option<PathBuf> {
    match run_for {
        RunFor::ThisPc => Some(comfy_loras_dir()),
        RunFor::LinkPeer => None,
    }
}

/// What stays in `run_dir` once the run has ended with `res`.
///
/// Never the staged copy of the images or the latent / caption caches: those
/// were only inputs. A failed run keeps its folder only when it is this PC's
/// own and it had saved checkpoints before failing (the error then says
/// where); otherwise the whole folder goes.
fn tidy_run(run_dir: &Path, res: Result<RunResult, String>, run_for: RunFor, name: &str) -> Result<RunResult, String> {
    let _ = std::fs::remove_dir_all(run_dir.join("dataset"));
    let _ = std::fs::remove_dir_all(run_dir.join("cache"));
    res.map_err(|e| {
        let output = run_dir.join("output");
        if run_for == RunFor::ThisPc && !collect_checkpoints(&output, name).is_empty() {
            format!("{e} Checkpoints saved before that are in {}.", output.display())
        } else {
            let _ = std::fs::remove_dir_all(run_dir);
            e
        }
    })
}

/// [`run_training`]'s steps, inside `run_dir`, with the trainer described by
/// `install`. The LoRA is copied into `loras_dir` when there is one.
#[allow(clippy::too_many_arguments)]
fn train_in(
    run_dir: &Path,
    source: &RunSource,
    cfg: &Krea2JobConfig,
    gpu: &LocalGpu,
    install: InstallStatus,
    loras_dir: Option<&Path>,
    cancel: &Arc<AtomicBool>,
    emit: &mut dyn FnMut(EngineEvent),
) -> Result<RunResult, String> {
    let (Some(py), Some(musubi), Some(raw_dit), Some(te), Some(vae)) =
        (install.python, install.musubi_dir, install.raw_dit, install.text_encoder, install.vae)
    else {
        return Err("The trainer isn't set up on this PC.".into());
    };
    let (turbo_dit, turbo_lora) = (install.turbo_dit, install.turbo_lora);
    let turbo = if cfg.turbo_previews && cfg.live_previews {
        TurboAssets { dit: turbo_dit.is_some(), lora: turbo_lora.is_some() }
    } else {
        TurboAssets::NONE
    };
    // A LoRA to start from is loaded by the trainer: only a `.safetensors`
    // (any other extension is unpickled), and only one in its own format.
    if let Some(init) = &source.init_weights {
        let safetensors = init.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
        if !safetensors || !lora_has_trainer_keys(init) {
            return Err("The checkpoint to continue from isn't a LoRA this trainer saved.".into());
        }
    }

    let plan = plan_for(cfg.base, gpu.vram_total_gb.max(12.0), gpu.backend, turbo);
    let [cache_latents_script, cache_te_script, train_script] = cfg.base.scripts();
    let name = cfg.lora_name.as_str();
    let staged_dir = run_dir.join("dataset");
    let cache_dir = run_dir.join("cache");
    let output_dir = run_dir.join("output");
    std::fs::create_dir_all(&cache_dir).map_err(|e| format!("create cache dir: {e}"))?;
    std::fs::create_dir_all(&output_dir).map_err(|e| format!("create output dir: {e}"))?;

    emit(EngineEvent::Stage("Preparing dataset & captions…".into()));
    let img_count = dataset::stage(&source.dataset, &staged_dir, &cfg.trigger_word, &mut |line| emit(EngineEvent::Log(line)))?;
    emit(EngineEvent::Log(format!(
        "Staged {img_count} images · {} · {} · {}",
        gpu.label(),
        plan.tier_label,
        if cfg.live_previews { plan.preview_mode.label() } else { "no previews" }
    )));
    if cfg.step_offset > 0 {
        emit(EngineEvent::Log(format!(
            "Continuing from step {}: {} more steps at a learning rate of {:.2e}",
            cfg.step_offset, cfg.steps, cfg.learning_rate
        )));
    }

    let toml_path = run_dir.join("dataset.toml");
    std::fs::write(&toml_path, build_dataset_toml(&staged_dir, &cache_dir, cfg))
        .map_err(|e| format!("write dataset.toml: {e}"))?;

    let prompts_path = run_dir.join("sample_prompts.txt");
    std::fs::write(&prompts_path, build_sample_prompts(cfg, plan.preview_mode))
        .map_err(|e| format!("write sample_prompts.txt: {e}"))?;

    let py_s = py.to_string_lossy().to_string();
    let toml_s = toml_path.to_string_lossy().to_string();
    let vae_s = vae.to_string_lossy().to_string();
    let te_s = te.to_string_lossy().to_string();
    let dit_s = raw_dit.to_string_lossy().to_string();
    let out_s = output_dir.to_string_lossy().to_string();
    let prompts_s = prompts_path.to_string_lossy().to_string();

    let src_dir = musubi.join("src").to_string_lossy().to_string();
    let env_vars: Vec<(&str, String)> = vec![
        // Python finds `musubi_tuner` even if the editable install is ever lost.
        ("PYTHONPATH", src_dir),
        ("PYTHONUNBUFFERED", "1".into()),
        ("PYTHONIOENCODING", "utf-8".into()),
        // What `accelerate launch --num_cpu_threads_per_process 1` sets.
        ("OMP_NUM_THREADS", "1".into()),
    ];

    let stopped = || cancel.load(Ordering::SeqCst);
    if stopped() {
        return Err(STOPPED.into());
    }

    // --- Stage 1: Cache latents (the model's VAE) ---
    let cache_latents_py = musubi_script(&musubi, cache_latents_script)
        .ok_or_else(|| format!("{cache_latents_script} missing from musubi-tuner"))?;
    emit(EngineEvent::Stage("Caching image latents…".into()));
    run_cmd_logged(
        &musubi,
        &py_s,
        &[
            &cache_latents_py.to_string_lossy(),
            "--dataset_config",
            &toml_s,
            "--vae",
            &vae_s,
        ],
        &env_vars,
        cancel,
        emit,
    )
    .map_err(stopped_or)?;

    // --- Stage 2: Cache text encoder outputs ---
    let cache_te_py = musubi_script(&musubi, cache_te_script)
        .ok_or_else(|| format!("{cache_te_script} missing from musubi-tuner"))?;
    let te_bs = plan.te_cache_batch_size.to_string();
    let cache_te_s = cache_te_py.to_string_lossy().to_string();
    let mut te_args = vec![cache_te_s.as_str(), "--dataset_config", &toml_s, "--text_encoder", &te_s, "--batch_size", &te_bs];
    if cfg.base == BaseModel::ZImage && plan.precision == PrecisionMode::Fp8Scaled {
        te_args.push("--fp8_llm");
    }
    emit(EngineEvent::Stage("Caching captions (text encoder)…".into()));
    run_cmd_logged(&musubi, &py_s, &te_args, &env_vars, cancel, emit).map_err(stopped_or)?;

    // --- Stage 3: Train the LoRA with live previews ---
    let train_py = musubi_script(&musubi, train_script).ok_or_else(|| format!("{train_script} missing from musubi-tuner"))?;
    let args = build_train_args(
        cfg,
        &plan,
        gpu.backend,
        &TrainPaths {
            train_py: &train_py,
            dit: &dit_s,
            turbo_dit: turbo_dit.as_deref(),
            turbo_lora: turbo_lora.as_deref(),
            vae: &vae_s,
            text_encoder: &te_s,
            dataset_toml: &toml_s,
            output_dir: &out_s,
            sample_prompts: &prompts_s,
            init_weights: source.init_weights.as_deref(),
        },
    );

    emit(EngineEvent::Stage(format!("Training {} LoRA…", cfg.base.label())));
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    // The checkpoint the trainer saves at the last step is the finished LoRA
    // a second time — for Krea 2. Z-Image's is kept: over Link the finished
    // LoRA goes back converted for ComfyUI, and only the checkpoint is a file
    // the trainer can start from again.
    let end_is_the_lora = cfg.base == BaseModel::Krea2;
    let train_res = run_training_process(
        &musubi,
        &py_s,
        &arg_refs,
        &env_vars,
        &output_dir,
        cfg.steps,
        cfg.step_offset,
        end_is_the_lora,
        cancel,
        emit,
    );

    // The finished LoRA, or — when the user clicked Stop early — the latest
    // checkpoint saved before that.
    if end_is_the_lora {
        drop_end_checkpoint(&output_dir, name, cfg.steps);
    }
    let mut checkpoints = collect_checkpoints(&output_dir, name);
    checkpoints.sort_by_key(|(s, _)| *s);
    let finished = output_dir.join(format!("{name}.safetensors"));
    let (final_lora, final_step) = if finished.is_file() {
        (Some(finished), cfg.end_step())
    } else {
        match checkpoints.last() {
            Some((step, path)) => (Some(path.clone()), cfg.step_offset + step),
            None => (None, cfg.step_offset),
        }
    };

    match train_res {
        Ok(()) => {}
        Err(_) if stopped() && final_lora.is_some() => {
            emit(EngineEvent::Stage("Stopped — latest checkpoint saved".into()));
        }
        Err(e) => return Err(e),
    }
    // What ComfyUI loads: the trainer's own file for Krea 2, a converted
    // copy for Z-Image.
    let comfy_lora = match (&final_lora, cfg.base) {
        (Some(src), BaseModel::ZImage) => {
            emit(EngineEvent::Stage("Converting the LoRA for ComfyUI…".into()));
            let dst = run_dir.join("comfy").join(format!("{name}.safetensors"));
            convert_for_comfy(&musubi, &py, src, &dst, emit)
                .map_err(|e| format!("Trained the Z-Image LoRA, but couldn't convert it for ComfyUI: {e}"))?;
            Some(dst)
        }
        (lora, _) => lora.clone(),
    };
    // Only a run that ended the way the user asked puts a LoRA in Generate's
    // list, and only on the PC of the person who asked for it.
    let installed_to_comfy = match (&comfy_lora, loras_dir) {
        (Some(src), Some(dir)) => match install_lora_into(dir, src, name, &lora_metadata(cfg)) {
            Ok(dst) => Some(dst),
            Err(e) => {
                emit(EngineEvent::Log(format!("Couldn't copy the LoRA into ComfyUI's LoRAs folder: {e}")));
                None
            }
        },
        _ => None,
    };
    Ok(RunResult { final_lora, final_step, comfy_lora, output_dir, run_dir: run_dir.to_path_buf(), installed_to_comfy })
}

/// Convert a LoRA the trainer saved into the key names ComfyUI reads, with
/// the trainer's own `convert_lora.py` (needed for Z-Image; Krea 2 LoRAs load
/// as they are).
fn convert_for_comfy(musubi: &Path, python: &Path, src: &Path, dst: &Path, emit: &mut dyn FnMut(EngineEvent)) -> Result<(), String> {
    let script = musubi_script(musubi, "convert_lora.py").ok_or("convert_lora.py missing from musubi-tuner")?;
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create folder: {e}"))?;
    }
    let tmp = crate::net::part_path(dst);
    let never = AtomicBool::new(false);
    let res = run_cmd_logged(
        musubi,
        &python.to_string_lossy(),
        &[&script.to_string_lossy(), "--input", &src.to_string_lossy(), "--output", &tmp.to_string_lossy(), "--target", "other"],
        &[("PYTHONPATH", musubi.join("src").to_string_lossy().to_string()), ("PYTHONIOENCODING", "utf-8".into())],
        &never,
        emit,
    )
    .and_then(|()| std::fs::rename(&tmp, dst).map_err(|e| format!("keep the converted LoRA: {e}")));
    let _ = std::fs::remove_file(&tmp);
    res
}

/// What is written into an installed LoRA's header on top of what the
/// trainer put there: the trigger word, where Generate (and every other
/// tool that follows the ModelSpec convention) looks for it.
fn lora_metadata(cfg: &Krea2JobConfig) -> Vec<(&'static str, String)> {
    let mut meta = vec![("clarity.preset", cfg.preset.label().to_string())];
    let trigger = cfg.trigger_word.trim();
    if !trigger.is_empty() {
        meta.push(("modelspec.trigger_phrase", trigger.to_string()));
    }
    meta
}

/// The files a training command is given.
pub struct TrainPaths<'a> {
    pub train_py: &'a Path,
    pub dit: &'a str,
    pub turbo_dit: Option<&'a Path>,
    pub turbo_lora: Option<&'a Path>,
    pub vae: &'a str,
    pub text_encoder: &'a str,
    pub dataset_toml: &'a str,
    pub output_dir: &'a str,
    pub sample_prompts: &'a str,
    /// A LoRA to start from (a run being continued).
    pub init_weights: Option<&'a Path>,
}

/// What a run answers when the user stops it before there is anything to keep.
pub(crate) const STOPPED: &str = "Training stopped";

/// A helper step's error, or [`STOPPED`] when it only ended because of Stop.
fn stopped_or(e: String) -> String {
    if e == CANCELLED { STOPPED.into() } else { e }
}

/// Assemble the exact `python <model>_train_network.py …` arguments for a given
/// config & VRAM plan (`cfg` already [`Krea2JobConfig::sanitized`]).
///
/// The script is run directly rather than through `accelerate launch`: the
/// launcher only sets a couple of environment variables and then starts the
/// script as a *second* process, and stopping the launcher left that one
/// training on the GPU. `--mixed_precision` goes to the script itself, and
/// [`train_in`] sets the launcher's `OMP_NUM_THREADS=1`.
pub fn build_train_args(cfg: &Krea2JobConfig, plan: &VramPlan, backend: GpuBackend, paths: &TrainPaths) -> Vec<String> {
    let steps = cfg.steps.max(MIN_STEPS);
    let name = cfg.lora_name.as_str();
    let continuing = paths.init_weights.is_some();
    // A run that carries on starts where the schedule already was: only a
    // few steps for the fresh optimizer to settle, not a second warm-up.
    let warmup = if continuing {
        (steps / 10).min(20)
    } else {
        ((steps as f32) * 0.08).round().clamp(10.0, 200.0) as u32
    };
    let preview_every = cfg.preview_every.clamp(50, steps);

    let mut args: Vec<String> = vec![
        paths.train_py.to_string_lossy().to_string(),
        "--dit".into(),
        paths.dit.into(),
        "--vae".into(),
        paths.vae.into(),
        "--dataset_config".into(),
        paths.dataset_toml.into(),
        "--sdpa".into(),
        "--mixed_precision".into(),
        "bf16".into(),
        "--weighting_scheme".into(),
        "none".into(),
        "--optimizer_type".into(),
        cfg.optimizer.arg(backend).into(),
        "--learning_rate".into(),
        format!("{:.2e}", cfg.learning_rate),
        "--lr_scheduler".into(),
        "cosine".into(),
        "--lr_warmup_steps".into(),
        warmup.to_string(),
        "--max_grad_norm".into(),
        "1.0".into(),
        "--network_dim".into(),
        cfg.rank.clamp(4, 128).to_string(),
        "--network_alpha".into(),
        cfg.alpha.clamp(1, 128).to_string(),
        "--max_train_steps".into(),
        steps.to_string(),
        "--save_every_n_steps".into(),
        cfg.save_every().to_string(),
        "--seed".into(),
        cfg.seed.to_string(),
        "--max_data_loader_n_workers".into(),
        "2".into(),
        "--persistent_data_loader_workers".into(),
        "--output_dir".into(),
        paths.output_dir.into(),
        "--output_name".into(),
        name.into(),
        // Written into every file the run saves.
        "--metadata_title".into(),
        name.into(),
        "--training_comment".into(),
        match cfg.trigger_word.trim() {
            "" => "Trained with Clarity TagFlow".to_string(),
            trigger => format!("Trained with Clarity TagFlow; trigger word: {trigger}"),
        },
    ];

    match cfg.base {
        BaseModel::Krea2 => {
            args.extend(["--timestep_sampling", "krea2_shift", "--network_module", "networks.lora_krea2"].map(String::from));
            // (With a LoRA to start from, the modules come from its file and
            // the trainer ignores these.)
            if cfg.preset == TrainPreset::MaxDetail {
                args.push("--network_args".into());
                args.push(ATTENTION_ONLY_EXCLUDE.into());
            } else if cfg.anti_crunch {
                args.push("--network_args".into());
                args.push(ANTI_CRUNCH_EXCLUDE.into());
            }
        }
        // The trainer's documented starting point for Z-Image.
        BaseModel::ZImage => args.extend(
            ["--timestep_sampling", "shift", "--discrete_flow_shift", "2.0", "--network_module", "networks.lora_zimage"]
                .map(String::from),
        ),
    }

    if cfg.optimizer == Optimizer::Adafactor {
        // Use the learning rate and schedule given here, not Adafactor's own.
        args.push("--optimizer_args".into());
        args.extend(["relative_step=False", "scale_parameter=False", "warmup_init=False"].map(String::from));
    }
    if cfg.grad_accum > 1 {
        args.push("--gradient_accumulation_steps".into());
        args.push(cfg.grad_accum.to_string());
    }
    if cfg.network_dropout > 0.0 {
        args.push("--network_dropout".into());
        args.push(format!("{:.3}", cfg.network_dropout));
    }
    if let Some(init) = paths.init_weights {
        args.push("--network_weights".into());
        args.push(init.to_string_lossy().to_string());
        // Rank and alpha as the file has them, whatever the fields say now.
        args.push("--dim_from_weights".into());
    }

    // No caption dropout: this trainer has no such option (the captions are
    // encoded once, ahead of the run), and `--caption_dropout_rate` made it
    // refuse every run before the first step.

    if plan.precision == PrecisionMode::Fp8Scaled {
        args.push("--fp8_base".into());
        args.push("--fp8_scaled".into());
    }
    if plan.blocks_to_swap > 0 {
        args.push("--blocks_to_swap".into());
        args.push(plan.blocks_to_swap.min(cfg.base.max_blocks_to_swap()).to_string());
        if plan.stream_swap {
            args.push("--block_swap_h2d_only".into());
        }
    }
    if plan.gradient_checkpointing {
        args.push("--gradient_checkpointing".into());
    }
    if plan.cpu_offload_checkpointing {
        args.push("--gradient_checkpointing_cpu_offload".into());
    }

    // Z-Image's trainer wants its text encoder named even without previews.
    if cfg.live_previews || cfg.base == BaseModel::ZImage {
        args.push("--text_encoder".into());
        args.push(paths.text_encoder.into());
        if cfg.base == BaseModel::ZImage && plan.precision == PrecisionMode::Fp8Scaled {
            args.push("--fp8_llm".into());
        }
    }
    if cfg.live_previews {
        args.push("--sample_prompts".into());
        args.push(paths.sample_prompts.into());
        args.push("--sample_every_n_steps".into());
        args.push(preview_every.to_string());
        // The untrained baseline — which a run that carries on already has.
        if !continuing {
            args.push("--sample_at_first".into());
        }

        if cfg.base == BaseModel::Krea2 {
            match (plan.preview_mode, paths.turbo_dit, paths.turbo_lora) {
                // The Turbo model itself can't be swapped in block by block.
                (SamplePreviewMode::TurboCached, Some(turbo), _) if plan.blocks_to_swap == 0 => {
                    args.push("--turbo_dit".into());
                    args.push(turbo.to_string_lossy().to_string());
                    args.push("--turbo_dit_cache".into());
                }
                (SamplePreviewMode::TurboStreaming, Some(turbo), _) if plan.blocks_to_swap == 0 => {
                    args.push("--turbo_dit".into());
                    args.push(turbo.to_string_lossy().to_string());
                }
                (SamplePreviewMode::TurboLora, _, Some(lora)) => {
                    args.push("--turbo_lora".into());
                    args.push(lora.to_string_lossy().to_string());
                }
                _ => {}
            }
        }
    }

    args
}

/// Copy a trained `.safetensors` LoRA into ComfyUI's `models/loras/` folder so
/// it immediately appears in Clarity TagFlow's LoRA picker, with the job's
/// trigger word written into its header. Never replaces a LoRA that is
/// already there: a second `mira` becomes `mira_2`. Returns where it went.
///
/// `src` must already be in the form ComfyUI loads ([`RunResult::comfy_lora`]).
pub fn install_lora_to_comfy(src: &Path, cfg: &Krea2JobConfig) -> Result<PathBuf, String> {
    install_lora_into(&comfy_loras_dir(), src, &cfg.clean_name(), &lora_metadata(cfg))
}

/// Install a checkpoint a run saved at `step` as a LoRA of its own
/// (`<name>_step250`): the way to keep an earlier, less overtrained state. A
/// Z-Image checkpoint is converted for ComfyUI first, which needs the trainer
/// on this PC.
pub fn install_checkpoint(src: &Path, cfg: &Krea2JobConfig, step: u32) -> Result<PathBuf, String> {
    let name = format!("{}_step{step}", cfg.clean_name());
    let meta = lora_metadata(cfg);
    match cfg.base {
        BaseModel::Krea2 => install_lora_into(&comfy_loras_dir(), src, &name, &meta),
        BaseModel::ZImage => {
            let install = inspect_install_for(cfg.base);
            let (Some(py), Some(musubi)) = (install.python, install.musubi_dir) else {
                return Err("A Z-Image checkpoint has to be converted for ComfyUI, which needs the trainer set up on this PC.".into());
            };
            let converted = training_root().join("convert").join(format!("{name}.safetensors"));
            let res = convert_for_comfy(&musubi, &py, src, &converted, &mut |_| {})
                .and_then(|()| install_lora_into(&comfy_loras_dir(), &converted, &name, &meta));
            let _ = std::fs::remove_file(&converted);
            res
        }
    }
}

fn install_lora_into(dir: &Path, src: &Path, clean_name: &str, meta: &[(&str, String)]) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create loras dir: {e}"))?;
    let mut dst = dir.join(format!("{clean_name}.safetensors"));
    let mut n = 2u32;
    while dst.exists() {
        dst = dir.join(format!("{clean_name}_{n}.safetensors"));
        n += 1;
    }
    // Through a `.part` file, so a half-copied LoRA never shows in the picker.
    let tmp = crate::net::part_path(&dst);
    let copied = copy_with_metadata(src, &tmp, meta).and_then(|()| std::fs::rename(&tmp, &dst));
    if let Err(e) = copied {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("copy LoRA to ComfyUI: {e}"));
    }
    Ok(dst)
}

/// Copy the `.safetensors` file `src` to `dst` with `meta` added to its
/// header's `__metadata__`. The tensors are copied as they are: their offsets
/// count from the end of the header, so a longer header moves nothing. A file
/// whose header can't be read is copied unchanged.
fn copy_with_metadata(src: &Path, dst: &Path, meta: &[(&str, String)]) -> std::io::Result<()> {
    let Some((mut header, old_len)) = read_safetensors_header(src).filter(|_| !meta.is_empty()) else {
        return std::fs::copy(src, dst).map(|_| ());
    };
    let entry = header.entry("__metadata__").or_insert_with(|| serde_json::Value::Object(Default::default()));
    let Some(fields) = entry.as_object_mut() else {
        return std::fs::copy(src, dst).map(|_| ());
    };
    for (key, value) in meta {
        fields.insert((*key).to_string(), serde_json::Value::String(value.clone()));
    }
    let mut json = serde_json::to_vec(&header).map_err(std::io::Error::other)?;
    // Padded with spaces to a multiple of 8, as the format's own writers do.
    json.resize(json.len().next_multiple_of(8), b' ');

    let mut input = std::fs::File::open(src)?;
    std::io::Seek::seek(&mut input, std::io::SeekFrom::Start(8 + old_len))?;
    let mut output = std::io::BufWriter::new(std::fs::File::create(dst)?);
    output.write_all(&(json.len() as u64).to_le_bytes())?;
    output.write_all(&json)?;
    std::io::copy(&mut input, &mut output)?;
    output.flush()
}

/// Parse musubi-tuner's training progress line for `(step, total, loss, secs_per_step)`.
///
/// Only the training bar counts — the one tqdm labels `steps:` (the trainer's
/// `tqdm(..., desc="steps")`). Every other bar in the same output (model
/// loading, caching, and the 8 or 24 denoising steps of each live preview)
/// has its own `a/b` counter; reading those as progress made the step number
/// jump to 24/24 whenever a preview was drawn.
///
/// The loss is the trainer's `avr_loss`: the average over the last pass
/// through the images, not this step's own (which it doesn't print).
///
/// Examples:
/// - `steps:  17%|█▋        | 250/1500 [12:14<1:01:10, 2.94s/it, avr_loss=0.312]`
/// - `steps: 100%|██████████| 500/500 [04:10<00:00, 1.98it/s, loss=0.241]`
pub fn parse_progress_line(line: &str) -> Option<(u32, u32, Option<f32>, Option<f32>)> {
    if !line.trim_start().starts_with("steps:") {
        return None;
    }
    // Look for `<digits>/<digits>` inside or after `|` (tqdm step counter).
    let search = line.split('|').nth(2).unwrap_or(line);
    let mut step_pair: Option<(u32, u32)> = None;
    for tok in search.split(|c: char| c.is_whitespace() || c == '[' || c == ']' || c == ',') {
        if let Some((a, b)) = tok.split_once('/')
            && !a.is_empty()
            && !b.is_empty()
            && a.chars().all(|c| c.is_ascii_digit())
            && b.chars().all(|c| c.is_ascii_digit())
            && let (Ok(s), Ok(t)) = (a.parse::<u32>(), b.parse::<u32>())
            && t > 0
            && s <= t
        {
            step_pair = Some((s, t));
            break;
        }
    }
    let (step, total) = step_pair?;

    let loss = extract_kv_f32(line, "avr_loss=").or_else(|| extract_kv_f32(line, "loss="));

    let secs_per_step = extract_speed_secs(line);
    Some((step, total, loss, secs_per_step))
}

fn extract_kv_f32(line: &str, key: &str) -> Option<f32> {
    let rest = line.split(key).nth(1)?;
    let num: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E' | 'n' | 'a' | 'N' | 'i' | 'f'))
        .collect();
    num.parse::<f32>().ok()
}

fn extract_speed_secs(line: &str) -> Option<f32> {
    for tok in line.split(|c: char| c.is_whitespace() || c == '[' || c == ']' || c == ',') {
        if let Some(v) = tok.strip_suffix("s/it")
            && let Ok(n) = v.parse::<f32>()
            && n > 0.0
        {
            return Some(n);
        }
        if let Some(v) = tok.strip_suffix("it/s")
            && let Ok(n) = v.parse::<f32>()
            && n > 0.0
        {
            return Some(1.0 / n);
        }
    }
    None
}

/// Infer `(step, PromptRole)` from a musubi-tuner sample filename:
/// `<name>_<6-digit step>_<2-digit prompt>_<14-digit time>[_<seed>].png`, e.g.
/// `my_lora_000250_00_20261205120000_42.png`. Read from the right, so digits
/// in the LoRA's own name (`mira_202612_000250_…`) are never taken for the step.
///
/// An epoch sample has `e<6-digit epoch>` where the step would be. Epoch 0 is
/// the `--sample_at_first` pass — the Step 0 baseline, whatever the trainer
/// has reported since; any other epoch takes `fallback_step`.
pub fn parse_sample_filename(path: &Path, fallback_step: u32) -> (u32, PromptRole) {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let parts: Vec<&str> = stem.split('_').collect();
    let digits = |p: &str, len: usize| p.len() == len && p.chars().all(|c| c.is_ascii_digit());
    for i in (0..parts.len().saturating_sub(2)).rev() {
        if !(digits(parts[i + 1], 2) && digits(parts[i + 2], 14)) {
            continue;
        }
        let role = PromptRole::from_index(parts[i + 1].parse::<usize>().unwrap_or(0));
        if digits(parts[i], 6) {
            return (parts[i].parse::<u32>().unwrap_or(fallback_step), role);
        }
        if let Some(epoch) = parts[i].strip_prefix('e')
            && digits(epoch, 6)
        {
            let at_first = epoch.bytes().all(|b| b == b'0');
            return (if at_first { 0 } else { fallback_step }, role);
        }
    }
    (fallback_step, PromptRole::Subject)
}

/// The step in a checkpoint's file name (`<name>-step00000250.safetensors`);
/// `None` for the finished `<name>.safetensors`.
fn checkpoint_step(path: &Path) -> Option<u32> {
    let stem = path.file_stem()?.to_str()?;
    let (_, tail) = stem.rsplit_once("-step")?;
    (!tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit())).then(|| tail.parse::<u32>().ok()).flatten()
}

/// Remove the checkpoint the trainer saved at the run's last step
/// (`steps`), once the finished LoRA is beside it: the same weights a second
/// time — 460 MB of a rank-32 run — and a second "step 1200" in the list.
fn drop_end_checkpoint(output_dir: &Path, name: &str, steps: u32) {
    if output_dir.join(format!("{name}.safetensors")).is_file() {
        let _ = std::fs::remove_file(output_dir.join(format!("{name}-step{steps:08}.safetensors")));
    }
}

/// `(step, path)` of every LoRA file this run saved in `output_dir`; the
/// finished `<name>.safetensors` counts as step 0.
fn collect_checkpoints(output_dir: &Path, name: &str) -> Vec<(u32, PathBuf)> {
    let finished = format!("{name}.safetensors");
    let step_prefix = format!("{name}-step");
    std::fs::read_dir(output_dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                n == finished || (n.starts_with(&step_prefix) && n.ends_with(".safetensors"))
            })
        })
        .map(|p| (checkpoint_step(&p).unwrap_or(0), p))
        .collect()
}

/// Spawn `krea2_train_network.py`, stream stdout/stderr (handling tqdm `\r`),
/// and watch `output_dir/sample/` & checkpoints concurrently so live previews
/// appear the moment they finish saving!
#[allow(clippy::too_many_arguments)]
fn run_training_process(
    cwd: &Path,
    program: &str,
    args: &[&str],
    env_vars: &[(&str, String)],
    output_dir: &Path,
    total_steps: u32,
    step_offset: u32,
    end_is_the_lora: bool,
    cancel: &Arc<AtomicBool>,
    emit: &mut dyn FnMut(EngineEvent),
) -> Result<(), String> {
    // The step whose checkpoint isn't one to report (see `scan_new_outputs`).
    let end_step = end_is_the_lora.then_some(total_steps);
    let mut cmd = Command::new(program);
    cmd.current_dir(cwd)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env_vars {
        cmd.env(k, v);
    }

    let mut child = spawn_tree(&mut cmd).map_err(|e| format!("Failed to start trainer: {e}"))?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let (line_tx, line_rx) = std::sync::mpsc::channel::<String>();
    if let Some(out) = stdout {
        let tx = line_tx.clone();
        std::thread::spawn(move || pump_chunks(out, tx));
    }
    if let Some(err) = stderr {
        let tx = line_tx.clone();
        std::thread::spawn(move || pump_chunks(err, tx));
    }
    drop(line_tx);

    let sample_dir = output_dir.join("sample");
    let mut seen_previews: HashSet<PathBuf> = HashSet::new();
    let mut seen_ckpts: HashSet<PathBuf> = HashSet::new();
    let mut last_scan = Instant::now();
    let mut last_step = 0u32;
    let mut clock = StepClock::default();
    let mut tail_lines: Vec<String> = Vec::new();
    // A progress line, as the event it is. (The bar is redrawn out of order
    // now and then — "1/100" and then "0/100" as it starts: a step behind
    // the last one isn't reported.)
    let progress = |line: &str, last_step: &mut u32, clock: &mut StepClock| -> Option<Option<EngineEvent>> {
        let (step, total, loss, _trainers_speed) = parse_progress_line(line)?;
        if step < *last_step {
            return Some(None);
        }
        *last_step = step;
        Some(Some(EngineEvent::Progress {
            step: step_offset + step,
            total_steps: step_offset + total.max(total_steps),
            loss,
            secs_per_step: clock.step(step, Instant::now()),
        }))
    };

    loop {
        while let Ok(line) = line_rx.try_recv() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(event) = progress(trimmed, &mut last_step, &mut clock) {
                if let Some(event) = event {
                    emit(event);
                }
            } else {
                if trimmed.to_ascii_lowercase().contains("generating sample") {
                    clock.previews_drawn();
                    emit(EngineEvent::Stage(format!("Generating live preview (step {})…", step_offset + last_step)));
                }
                tail_lines.push(trimmed.to_string());
                if tail_lines.len() > 40 {
                    tail_lines.remove(0);
                }
                emit(EngineEvent::Log(trimmed.to_string()));
            }
        }

        if last_scan.elapsed() >= Duration::from_millis(800) {
            last_scan = Instant::now();
            scan_new_outputs(&sample_dir, output_dir, last_step, total_steps, end_step, step_offset, &mut seen_previews, &mut seen_ckpts, emit);
        }

        if cancel.load(Ordering::SeqCst) {
            kill_tree(&mut child);
            scan_new_outputs(&sample_dir, output_dir, last_step, total_steps, end_step, step_offset, &mut seen_previews, &mut seen_ckpts, emit);
            return Err(STOPPED.into());
        }

        match child.try_wait() {
            Ok(Some(status)) => {
                // Drain any remaining lines + outputs.
                while let Ok(line) = line_rx.try_recv() {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        if let Some(event) = progress(trimmed, &mut last_step, &mut clock) {
                            if let Some(event) = event {
                                emit(event);
                            }
                        } else {
                            tail_lines.push(trimmed.to_string());
                            emit(EngineEvent::Log(trimmed.to_string()));
                        }
                    }
                }
                scan_new_outputs(&sample_dir, output_dir, last_step, total_steps, end_step, step_offset, &mut seen_previews, &mut seen_ckpts, emit);
                if status.success() {
                    return Ok(());
                }
                let hint = tail_lines.last().cloned().unwrap_or_else(|| format!("exit code {:?}", status.code()));
                return Err(format!("Krea 2 trainer exited with an error: {hint}"));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(120)),
            Err(e) => return Err(format!("wait trainer: {e}")),
        }
    }
}

/// Whether a `.safetensors` file has finished being written: its header parses,
/// it lists at least one tensor, every `data_offsets` range is valid, and the
/// file length equals the full end of its tensor data.
fn safetensors_complete(path: &Path) -> bool {
    let Ok(len) = std::fs::metadata(path).map(|m| m.len()) else { return false };
    let Some((header, header_len)) = read_safetensors_header(path) else { return false };
    let mut tensor_count = 0usize;
    let Some(end) = header.iter().filter(|(k, _)| *k != "__metadata__").try_fold(0u64, |max_end, (_, v)| {
        tensor_count += 1;
        let offsets = v.get("data_offsets")?.as_array()?;
        let start = offsets.first()?.as_u64()?;
        let stop = offsets.get(1)?.as_u64()?;
        (stop >= start).then_some(max_end.max(stop))
    }) else {
        return false;
    };
    tensor_count > 0 && header_len.checked_add(8).and_then(|n| n.checked_add(end)) == Some(len)
}

#[allow(clippy::too_many_arguments)]
fn scan_new_outputs(
    sample_dir: &Path,
    output_dir: &Path,
    last_step: u32,
    finished_step: u32,
    end_step: Option<u32>,
    step_offset: u32,
    seen_previews: &mut HashSet<PathBuf>,
    seen_ckpts: &mut HashSet<PathBuf>,
    emit: &mut dyn FnMut(EngineEvent),
) {
    let mut pngs: Vec<PathBuf> = std::fs::read_dir(sample_dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("png"))
                && !seen_previews.contains(p)
        })
        .collect();
    pngs.sort();
    for p in pngs {
        // Ensure file is non-empty and decodable (not mid-write).
        if std::fs::metadata(&p).is_ok_and(|m| m.len() > 256) && image::image_dimensions(&p).is_ok() {
            seen_previews.insert(p.clone());
            let (step, role) = parse_sample_filename(&p, last_step);
            emit(EngineEvent::Preview { step: step_offset + step, role, path: p });
        }
    }

    let mut ckpts: Vec<PathBuf> = std::fs::read_dir(output_dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|e| e.to_str()) == Some("safetensors") && !seen_ckpts.contains(p)
        })
        .collect();
    ckpts.sort();
    for p in ckpts {
        // Wait until the full safetensors payload is on disk (the trainer writes
        // checkpoints non-atomically, and Link streams each one as soon as it is seen).
        if safetensors_complete(&p) {
            seen_ckpts.insert(p.clone());
            // The step is in the file's name; the finished LoRA has none.
            let numbered = checkpoint_step(&p);
            // (The trainer saves a checkpoint at the run's last step and
            // then the finished LoRA, the same weights twice: the checkpoint
            // isn't one to show — or to send over Link — and goes once the
            // LoRA is there, see `drop_end_checkpoint`.)
            if numbered.is_some() && numbered == end_step {
                continue;
            }
            let step = numbered.unwrap_or_else(|| finished_step.max(last_step));
            emit(EngineEvent::Checkpoint { step: step_offset + step, path: p });
        }
    }
}

/// Split pipe output on both `\n` and `\r` so tqdm progress updates arrive live.
fn pump_chunks(mut reader: impl Read, tx: std::sync::mpsc::Sender<String>) {
    let mut buf = [0u8; 2048];
    let mut acc: Vec<u8> = Vec::new();
    while let Ok(n) = reader.read(&mut buf) {
        if n == 0 {
            break;
        }
        for &b in &buf[..n] {
            if b == b'\n' || b == b'\r' {
                if !acc.is_empty() {
                    let s = String::from_utf8_lossy(&acc).into_owned();
                    let _ = tx.send(s);
                    acc.clear();
                }
            } else {
                acc.push(b);
            }
        }
    }
    if !acc.is_empty() {
        let _ = tx.send(String::from_utf8_lossy(&acc).into_owned());
    }
}

/// Start `cmd` so that [`kill_tree`] can stop it together with everything it
/// starts, and so that none of it outlives the app.
///
/// One Python process is never the whole job here: the trainer starts
/// data-loader workers, pip starts build back-ends, and on Windows a virtual
/// environment's `python.exe` is itself only a small launcher that starts the
/// real interpreter as a child. Killing just the process that was spawned
/// leaves the rest running — for training, that is the part holding the GPU.
fn spawn_tree(cmd: &mut Command) -> std::io::Result<std::process::Child> {
    #[cfg(not(target_os = "macos"))]
    {
        crate::pixal3d::hide_window(cmd);
        // Windows: everything the app starts dies with it (a Job Object).
        #[cfg(windows)]
        crate::pixal3d::ensure_kill_on_exit_job();
        // Linux: the child is killed when the thread waiting on it goes away.
        crate::pixal3d::kill_on_parent_exit(cmd);
    }
    #[cfg(unix)]
    {
        // Its own process group, so the whole group can be signalled at once.
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.spawn()
}

/// Stop `child` and every process under it, and wait for `child` to be gone.
fn kill_tree(child: &mut std::process::Child) {
    #[cfg(windows)]
    {
        let mut kill = Command::new("taskkill");
        kill.args(["/PID", &child.id().to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        crate::pixal3d::hide_window(&mut kill);
        let _ = kill.status();
    }
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        const SIGKILL: i32 = 9;
        // A pid this process could never have been given can't be a group.
        if let Ok(pid) = i32::try_from(child.id())
            && pid > 1
        {
            // SAFETY: plain kill(2). A negative pid addresses the process
            // group `spawn_tree` made the child the leader of; the child has
            // not been waited on yet, so its pid can't have been reused.
            unsafe {
                kill(-pid, SIGKILL);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn run_cmd_logged(
    cwd: &Path,
    program: &str,
    args: &[&str],
    env_vars: &[(&str, String)],
    cancel: &AtomicBool,
    emit: &mut dyn FnMut(EngineEvent),
) -> Result<(), String> {
    let mut cmd = Command::new(program);
    cmd.current_dir(cwd)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env_vars {
        cmd.env(k, v);
    }

    let mut child = spawn_tree(&mut cmd).map_err(|e| format!("Failed to start {program}: {e}"))?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    if let Some(out) = stdout {
        let tx2 = tx.clone();
        std::thread::spawn(move || {
            for l in BufReader::new(out).lines().map_while(Result::ok) {
                let _ = tx2.send(l);
            }
        });
    }
    if let Some(err) = stderr {
        let tx2 = tx.clone();
        std::thread::spawn(move || {
            for l in BufReader::new(err).lines().map_while(Result::ok) {
                let _ = tx2.send(l);
            }
        });
    }
    drop(tx);

    let mut last_line = String::new();
    loop {
        while let Ok(l) = rx.try_recv() {
            if !l.trim().is_empty() {
                last_line = l.trim().to_string();
                emit(EngineEvent::Log(last_line.clone()));
            }
        }
        if cancel.load(Ordering::SeqCst) {
            kill_tree(&mut child);
            return Err(CANCELLED.into());
        }
        match child.try_wait() {
            Ok(Some(st)) => {
                while let Ok(l) = rx.try_recv() {
                    if !l.trim().is_empty() {
                        last_line = l.trim().to_string();
                        emit(EngineEvent::Log(last_line.clone()));
                    }
                }
                if st.success() {
                    return Ok(());
                }
                return Err(format!("{program} failed: {last_line}"));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(100)),
            Err(e) => return Err(format!("wait {program}: {e}")),
        }
    }
}

/// Attempts per file before a download gives up (first try + retries).
#[cfg_attr(target_os = "macos", allow(dead_code))]
const DOWNLOAD_ATTEMPTS: u32 = 5;

/// How one download attempt ended, when not with the whole file.
#[cfg_attr(target_os = "macos", allow(dead_code))]
enum FetchStop {
    Cancelled,
    Failed(String),
}

/// Download `url` to `dest`, stopping within moments of `cancel` being set.
///
/// The same resumable download as [`crate::net::download`] — a `<dest>.part`
/// temp renamed on success, retries with backoff, each one continuing the
/// `.part` with a `Range` request — which this would simply call if it could
/// be told to stop: that one runs to the end, and the Krea 2 RAW model is
/// 26 GB. A cancelled download keeps its `.part`, so the next Setup resumes it.
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn download_file(
    url: &str,
    dest: &Path,
    label: &str,
    cancel: &AtomicBool,
    emit: &mut dyn FnMut(EngineEvent),
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create dir: {e}"))?;
    }
    let agent = crate::net::agent();
    let tmp = crate::net::part_path(dest);
    let mut last_err = String::new();
    for attempt in 1..=DOWNLOAD_ATTEMPTS {
        if attempt > 1 {
            emit(EngineEvent::Log(format!("Retrying {label} ({attempt}/{DOWNLOAD_ATTEMPTS}): {last_err}")));
            let resume_at = Instant::now() + Duration::from_secs((1u64 << (attempt - 1)).min(10));
            while Instant::now() < resume_at {
                if cancel.load(Ordering::SeqCst) {
                    return Err(CANCELLED.into());
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        match fetch_part(&agent, url, &tmp, label, cancel, emit) {
            Ok(()) => return std::fs::rename(&tmp, dest).map_err(|e| format!("save {label}: {e}")),
            Err(FetchStop::Cancelled) => return Err(CANCELLED.into()),
            Err(FetchStop::Failed(e)) => last_err = e,
        }
    }
    Err(format!("Couldn't download {label}: {last_err}"))
}

/// One streaming GET of `url` into `tmp`, resuming what `tmp` already holds.
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn fetch_part(
    agent: &ureq::Agent,
    url: &str,
    tmp: &Path,
    label: &str,
    cancel: &AtomicBool,
    emit: &mut dyn FnMut(EngineEvent),
) -> Result<(), FetchStop> {
    let failed = |e: String| FetchStop::Failed(e);
    let mut have = std::fs::metadata(tmp).map(|m| m.len()).unwrap_or(0);
    let resp = loop {
        if cancel.load(Ordering::SeqCst) {
            return Err(FetchStop::Cancelled);
        }
        // Error statuses come back as responses, so a 416 can be told apart.
        let mut req = agent.get(url).config().http_status_as_error(false).build();
        if have > 0 {
            req = req.header("Range", &format!("bytes={have}-"));
        }
        let resp = req.call().map_err(|e| failed(e.to_string()))?;
        let status = resp.status().as_u16();
        if status == 416 && have > 0 {
            // The range starts at or past the end: the `.part` is the whole
            // file only if it is exactly as long as the server's copy.
            let whole = resp
                .headers()
                .get("Content-Range")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.trim().to_ascii_lowercase().strip_prefix("bytes */").and_then(|n| n.trim().parse::<u64>().ok()));
            if whole == Some(have) {
                return Ok(());
            }
            // Stale: start over from zero (no Range next time round).
            std::fs::remove_file(tmp).map_err(|e| failed(e.to_string()))?;
            have = 0;
            continue;
        }
        if status >= 400 {
            return Err(failed(format!("the server answered {status}")));
        }
        break resp;
    };

    let resumed = resp.status().as_u16() == 206;
    let body_len: u64 = resp
        .headers()
        .get("Content-Length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let total = if resumed { have + body_len } else { body_len };
    let mut out = if resumed {
        std::fs::OpenOptions::new().append(true).open(tmp)
    } else {
        std::fs::File::create(tmp) // also empties a `.part` the server wouldn't resume
    }
    .map_err(|e| failed(e.to_string()))?;
    let mut got: u64 = if resumed { have } else { 0 };

    let mut reader = resp.into_body().into_reader();
    let mut buf = vec![0u8; 1 << 16];
    let mut last_emit = Instant::now() - Duration::from_secs(10);
    loop {
        if cancel.load(Ordering::SeqCst) {
            let _ = out.flush();
            return Err(FetchStop::Cancelled);
        }
        let read = reader.read(&mut buf).map_err(|e| failed(e.to_string()))?;
        if read == 0 {
            break;
        }
        out.write_all(&buf[..read]).map_err(|e| failed(e.to_string()))?;
        got += read as u64;
        if last_emit.elapsed() >= Duration::from_millis(500) {
            last_emit = Instant::now();
            emit(EngineEvent::Stage(if total > 0 {
                let pct = (got as f64 / total as f64 * 100.0).min(100.0);
                format!("Downloading {label} — {:.1} / {:.1} GB ({pct:.0}%)", got as f64 / 1e9, total as f64 / 1e9)
            } else {
                format!("Downloading {label} — {:.0} MB", got as f64 / 1e6)
            }));
        }
    }
    out.flush().map_err(|e| failed(e.to_string()))?;
    // A body that ended early must fail the attempt so the retry resumes it.
    if total > 0 && got < total {
        return Err(failed(format!("connection lost at {got} of {total} bytes")));
    }
    Ok(())
}

/// Unpack every entry of `zip_path` under `dest` (entries that would land
/// outside it are skipped).
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn extract_zip(zip_path: &Path, dest: &Path) -> Result<(), String> {
    let file = std::fs::File::open(zip_path).map_err(|e| format!("open zip: {e}"))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("read zip: {e}"))?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| format!("zip entry: {e}"))?;
        let Some(rel) = entry.enclosed_name() else { continue };
        let out_path = dest.join(rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path).map_err(|e| format!("mkdir: {e}"))?;
        } else {
            if let Some(p) = out_path.parent() {
                std::fs::create_dir_all(p).map_err(|e| format!("mkdir: {e}"))?;
            }
            let mut out = std::fs::File::create(&out_path).map_err(|e| format!("create file: {e}"))?;
            std::io::copy(&mut entry, &mut out).map_err(|e| format!("extract file: {e}"))?;
        }
    }
    Ok(())
}

/// Most files a dataset archive sent over Link may hold (images + captions).
pub const DATASET_MAX_FILES: usize = 4000;
/// Most bytes a dataset sent over Link may unpack to: what Link lets through
/// as the archive itself (2 GiB), which is stored uncompressed.
pub const DATASET_MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Unpack a dataset archive received over Link into `dest`: images and `.txt`
/// captions only, every entry flattened to its file name (no folders, nothing
/// outside `dest`), and never more than `max_files` files or `max_bytes` in
/// all — an archive is a few bytes that can claim to be terabytes.
pub fn extract_dataset_zip(zip_path: &Path, dest: &Path, max_files: usize, max_bytes: u64) -> Result<usize, String> {
    std::fs::create_dir_all(dest).map_err(|e| format!("create dataset dir: {e}"))?;
    let file = std::fs::File::open(zip_path).map_err(|e| format!("open dataset.zip: {e}"))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("read dataset.zip: {e}"))?;
    let mut files = 0usize;
    let mut room = max_bytes;
    for i in 0..archive.len() {
        let entry = archive.by_index(i).map_err(|e| format!("dataset.zip entry: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let Some(name) = entry.enclosed_name().and_then(|rel| rel.file_name().map(PathBuf::from)) else { continue };
        if !dataset::is_dataset_file_name(&name) {
            continue;
        }
        files += 1;
        if files > max_files {
            return Err(format!("That dataset has too many files (at most {max_files})."));
        }
        let mut out = std::fs::File::create(dest.join(&name)).map_err(|e| format!("unpack dataset: {e}"))?;
        // One byte past the room left is enough to know it didn't fit.
        let copied = std::io::copy(&mut entry.take(room + 1), &mut out).map_err(|e| format!("unpack dataset: {e}"))?;
        if copied > room {
            return Err("That dataset is too large to train from over Link (2 GB of images at most).".into());
        }
        room -= copied;
    }
    Ok(files)
}

#[cfg(test)]
mod real_run;

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh, empty folder for one test.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("clarity_train_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A step's time is measured from when the steps are reported, and the
    /// wait across a set of previews isn't a step's. (On a real run tqdm's
    /// own figure read 438 s/step at step 1, after the Step 0 previews, and
    /// 15.6 after the next set, for steps of 6.6 s.)
    #[test]
    fn a_steps_time_leaves_the_previews_out() {
        let start = Instant::now();
        let at = |secs: f32| start + Duration::from_secs_f32(secs);
        let mut clock = StepClock::default();
        assert_eq!(clock.step(0, at(0.0)), None);
        // The Step 0 previews: seven minutes before step 1.
        clock.previews_drawn();
        assert_eq!(clock.step(1, at(430.0)), None, "nothing has been timed yet");
        assert_eq!(clock.step(2, at(436.0)), Some(6.0));
        // The bar redrawn for the same step, or one behind: nothing changes.
        assert_eq!(clock.step(2, at(437.0)), Some(6.0));
        assert_eq!(clock.step(1, at(438.0)), Some(6.0));
        // A slower step moves it a little, not all the way.
        let pace = clock.step(3, at(446.0)).unwrap();
        assert!((pace - 7.2).abs() < 0.01, "{pace}");
        // Previews again: the next step keeps the time it had.
        clock.previews_drawn();
        assert_eq!(clock.step(4, at(900.0)), Some(pace));
        // Several steps reported at once share the wait.
        let pace = clock.step(6, at(912.0)).unwrap();
        assert!((pace - (7.2 * 0.7 + 6.0 * 0.3)).abs() < 0.01, "{pace}");

        // A run with no Step 0 previews (one that carries another on): its
        // first step, slow while the model settles, isn't timed either.
        let mut clock = StepClock::default();
        assert_eq!(clock.step(50, at(0.0)), None);
        assert_eq!(clock.step(51, at(45.0)), None);
        assert_eq!(clock.step(52, at(50.0)), Some(5.0));
    }

    /// The trainer saves a checkpoint at the run's last step and then the
    /// finished LoRA — the same weights twice. The checkpoint isn't reported
    /// (to the tab, or over Link) and goes once the LoRA is there.
    #[test]
    fn the_last_steps_checkpoint_is_the_finished_lora() {
        let dir = scratch("end_checkpoint");
        let out = dir.join("output");
        std::fs::create_dir_all(&out).unwrap();
        let file = |name: &str| {
            let p = out.join(name);
            safetensors_file(&p, &["k"], None, &[0u8; 4]);
            p
        };
        let (mid, end) = (file("mira-step00000050.safetensors"), file("mira-step00000100.safetensors"));
        let mut reported = Vec::new();
        let scan = |end_step: Option<u32>, reported: &mut Vec<(u32, PathBuf)>, seen: &mut HashSet<PathBuf>| {
            scan_new_outputs(&out.join("sample"), &out, 100, 100, end_step, 500, &mut HashSet::new(), seen, &mut |ev| {
                if let EngineEvent::Checkpoint { step, path } = ev {
                    reported.push((step, path));
                }
            });
        };
        let mut seen = HashSet::new();
        scan(Some(100), &mut reported, &mut seen);
        assert_eq!(reported, [(550, mid.clone())]);
        // (Z-Image's is reported like any other: over Link it is the only
        // file of that step the trainer can start from again.)
        let mut all = Vec::new();
        scan(None, &mut all, &mut HashSet::new());
        assert_eq!(all, [(550, mid.clone()), (600, end.clone())]);
        // Stopped before the LoRA was written: the checkpoint is what there is.
        drop_end_checkpoint(&out, "mira", 100);
        assert!(end.is_file());
        // The LoRA: reported at the last step, and the checkpoint goes.
        let finished = file("mira.safetensors");
        scan(Some(100), &mut reported, &mut seen);
        assert_eq!(reported, [(550, mid.clone()), (600, finished.clone())]);
        drop_end_checkpoint(&out, "mira", 100);
        assert!(!end.exists() && mid.is_file() && finished.is_file());
        // (Another LoRA's files are left alone.)
        let other = file("mira_v2-step00000100.safetensors");
        drop_end_checkpoint(&out, "mira", 100);
        assert!(other.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_half_written_checkpoint_is_waited_for_and_final_lora_gets_finished_step() {
        let dir = scratch("partial_ckpt");
        let out = dir.join("output");
        std::fs::create_dir_all(&out).unwrap();
        let ckpt = out.join("mira-step00000050.safetensors");
        let finished = out.join("mira.safetensors");
        safetensors_file(&finished, &["k"], None, &[0u8; 4]);
        let full = std::fs::read(&finished).unwrap();
        let _ = std::fs::remove_file(&finished);

        // Truncated file (mid-write): ignored and not added to seen_ckpts.
        std::fs::write(&ckpt, &full[..full.len() - 2]).unwrap();
        assert!(!safetensors_complete(&ckpt));
        let mut seen = HashSet::new();
        let mut reported = Vec::new();
        scan_new_outputs(&out.join("sample"), &out, 50, 100, Some(100), 200, &mut HashSet::new(), &mut seen, &mut |ev| {
            if let EngineEvent::Checkpoint { step, path } = ev {
                reported.push((step, path));
            }
        });
        assert!(reported.is_empty() && seen.is_empty());

        // Once the remaining bytes land, it is picked up normally.
        std::fs::write(&ckpt, &full).unwrap();
        assert!(safetensors_complete(&ckpt));
        // Finished LoRA appearing before the final tqdm line (last_step = 99) still reports step 200 + 100 = 300.
        std::fs::write(&finished, &full).unwrap();
        scan_new_outputs(&out.join("sample"), &out, 99, 100, Some(100), 200, &mut HashSet::new(), &mut seen, &mut |ev| {
            if let EngineEvent::Checkpoint { step, path } = ev {
                reported.push((step, path));
            }
        });
        assert_eq!(reported, [(250, ckpt), (300, finished)]);

        // A file with no tensors (only __metadata__) or invalid offsets is rejected.
        let empty = out.join("empty.safetensors");
        safetensors_file(&empty, &[], Some(&[("a", "b")]), &[]);
        assert!(!safetensors_complete(&empty));
        let _ = std::fs::remove_dir_all(&dir);
    }
    /// run's went, rather than a `name_2` beside a half-trained `name`. A
    /// finished run's LoRA is never replaced.
    #[test]
    fn a_continued_run_replaces_the_stopped_runs_lora() {
        let dir = scratch("replace_partial");
        let (loras, runs_dir) = (dir.join("loras"), dir.join("runs"));
        std::fs::create_dir_all(&loras).unwrap();
        let run = |name: &str, status: runs::RunStatus, installed: &[&str]| {
            let run_dir = runs_dir.join(name);
            std::fs::create_dir_all(&run_dir).unwrap();
            let manifest = runs::RunManifest { status, installed: installed.iter().map(|s| s.to_string()).collect(), ..Default::default() };
            manifest.save(&run_dir).unwrap();
            run_dir
        };
        std::fs::write(loras.join("mira.safetensors"), b"half").unwrap();
        let stopped = run("mira_1", runs::RunStatus::Stopped, &["mira.safetensors"]);
        assert_eq!(partial_lora_of(&stopped, &loras), Some(loras.join("mira.safetensors")));
        for status in [runs::RunStatus::Interrupted, runs::RunStatus::Failed] {
            assert!(partial_lora_of(&run("mira_2", status, &["mira.safetensors"]), &loras).is_some());
        }
        // Not a finished run's, not one that installed nothing, not a file
        // that has gone, and never a path out of the folder.
        assert_eq!(partial_lora_of(&run("mira_3", runs::RunStatus::Finished, &["mira.safetensors"]), &loras), None);
        assert_eq!(partial_lora_of(&run("mira_4", runs::RunStatus::Stopped, &[]), &loras), None);
        assert_eq!(partial_lora_of(&run("mira_5", runs::RunStatus::Stopped, &["gone.safetensors"]), &loras), None);
        std::fs::write(dir.join("outside.safetensors"), b"x").unwrap();
        std::fs::write(loras.join("notes.txt"), b"x").unwrap();
        for name in ["../outside.safetensors", "notes.txt"] {
            assert_eq!(partial_lora_of(&run("mira_6", runs::RunStatus::Stopped, &[name]), &loras), None, "{name}");
        }
        assert_eq!(partial_lora_of(&runs_dir.join("no_such_run"), &loras), None);

        // The continued run's LoRA was installed beside it, as `mira_2`.
        let new = install_lora_into(&loras, &{
            let src = dir.join("finished.safetensors");
            std::fs::write(&src, b"finished").unwrap();
            src
        }, "mira", &[])
        .unwrap();
        assert_eq!(new, loras.join("mira_2.safetensors"));
        let old = loras.join("mira.safetensors");
        assert!(replace_partial_lora(&new, &old));
        assert_eq!(std::fs::read(&old).unwrap(), b"finished");
        assert!(!new.exists());
        // Nothing to do when it went to the same place, or either is missing.
        assert!(!replace_partial_lora(&old, &old));
        assert!(!replace_partial_lora(&new, &old));
        assert_eq!(std::fs::read(&old).unwrap(), b"finished");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// However many times a LoRA is trained on, each time starts from the
    /// rate its first run started at — not from wherever the run before had
    /// got down to, which left a third run at a twelfth of it.
    #[test]
    fn training_on_keeps_to_the_first_runs_learning_rate() {
        let first = Krea2JobConfig { steps: 1000, learning_rate: 8e-5, ..Default::default() };
        assert_eq!(first.starting_rate(), 8e-5);
        // Stopped half way and carried on: down the schedule, and it says
        // where the schedule started.
        let second = first.continued(500).unwrap();
        assert!((second.learning_rate - 4e-5).abs() < 1e-9, "{}", second.learning_rate);
        assert_eq!((second.first_learning_rate, second.starting_rate()), (8e-5, 8e-5));
        // Finished, and trained further: three tenths of the first rate…
        let third = second.extended(1000, 500);
        assert_eq!((third.steps, third.step_offset, third.end_step()), (500, 1000, 1500));
        assert!((third.learning_rate - 2.4e-5).abs() < 1e-9, "{}", third.learning_rate);
        // …and the same again the next time, and the time after.
        let fourth = third.extended(1500, 500).extended(2000, 500);
        assert_eq!((fourth.learning_rate, fourth.starting_rate(), fourth.end_step()), (third.learning_rate, 8e-5, 2500));
        // It survives the checks every job goes through, and a broken one
        // doesn't.
        assert_eq!(third.sanitized().first_learning_rate, 8e-5);
        assert_eq!(Krea2JobConfig { first_learning_rate: f32::NAN, ..first.clone() }.sanitized().first_learning_rate, 0.0);
        assert_eq!(Krea2JobConfig { first_learning_rate: 5.0, ..first.clone() }.sanitized().first_learning_rate, 1e-3);
        // A continued run from before this was kept: the preset's rate.
        let old: Krea2JobConfig = serde_json::from_str(r#"{"preset":"Style","steps":500,"learning_rate":0.00004,"step_offset":500}"#).unwrap();
        assert_eq!((old.first_learning_rate, old.starting_rate()), (0.0, TrainPreset::Style.default_lr()));
        assert!((old.extended(1000, 500).learning_rate - 2.4e-5).abs() < 1e-9);
    }

    /// The command for `cfg` on an NVIDIA card with `vram_gb`, with the given
    /// Turbo files installed and, perhaps, a checkpoint to carry on from.
    fn args_with(cfg: &Krea2JobConfig, vram_gb: f32, turbo: TurboAssets, init: Option<&Path>) -> Vec<String> {
        let cfg = Krea2JobConfig { lora_name: "demo".into(), ..cfg.clone() };
        build_train_args(
            &cfg,
            &plan_for(cfg.base, vram_gb, GpuBackend::Cuda, turbo),
            GpuBackend::Cuda,
            &TrainPaths {
                train_py: Path::new("krea2_train_network.py"),
                dit: "raw.safetensors",
                turbo_dit: turbo.dit.then_some(Path::new("turbo.safetensors")),
                turbo_lora: turbo.lora.then_some(Path::new("turbo_lora.safetensors")),
                vae: "vae.safetensors",
                text_encoder: "te.safetensors",
                dataset_toml: "ds.toml",
                output_dir: "out",
                sample_prompts: "prompts.txt",
                init_weights: init,
            },
        )
    }

    fn default_args(cfg: &Krea2JobConfig, vram_gb: f32) -> Vec<String> {
        args_with(cfg, vram_gb, TurboAssets { dit: true, lora: false }, None)
    }

    /// The value given after `flag`.
    fn value_of<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        args.iter().position(|a| a == flag).and_then(|at| args.get(at + 1)).map(String::as_str)
    }

    /// A small file in the safetensors layout: a header naming `keys` (and
    /// `metadata`, when given), then `data`.
    fn safetensors_file(path: &Path, keys: &[&str], metadata: Option<&[(&str, &str)]>, data: &[u8]) {
        let mut header = serde_json::Map::new();
        if let Some(metadata) = metadata {
            let fields: serde_json::Map<String, serde_json::Value> =
                metadata.iter().map(|(k, v)| (k.to_string(), serde_json::Value::String(v.to_string()))).collect();
            header.insert("__metadata__".into(), serde_json::Value::Object(fields));
        }
        for key in keys {
            header.insert(key.to_string(), serde_json::json!({ "dtype": "F32", "shape": [1], "data_offsets": [0, 4] }));
        }
        let json = serde_json::to_vec(&header).unwrap();
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&json);
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn progress_line_parses_tqdm_loss_and_speed() {
        let line = "steps:  17%|█▋        | 250/1500 [12:14<1:01:10, 2.94s/it, avr_loss=0.312]";
        let (step, total, loss, spd) = parse_progress_line(line).unwrap();
        assert_eq!((step, total), (250, 1500));
        assert!((loss.unwrap() - 0.312).abs() < 1e-4);
        assert!((spd.unwrap() - 2.94).abs() < 1e-3);

        let fast = "steps: 100%|██████████| 500/500 [04:10<00:00, 2.00it/s, loss=0.215]";
        let (s2, t2, l2, spd2) = parse_progress_line(fast).unwrap();
        assert_eq!((s2, t2), (500, 500));
        assert!((l2.unwrap() - 0.215).abs() < 1e-4);
        assert!((spd2.unwrap() - 0.5).abs() < 1e-3);
    }

    #[test]
    fn only_the_training_bar_counts_as_progress() {
        // The bars a live preview draws while training is paused (musubi-tuner
        // v0.3.6: `desc="Denoising steps"`), and the ones caching and loading print.
        for other in [
            "Denoising steps: 100%|██████████| 24/24 [00:41<00:00,  1.72s/it]",
            "Denoising steps:  50%|█████     | 4/8 [00:03<00:03,  1.21it/s]",
            "sampling: 100%|██████████| 28/28 [00:30<00:00,  1.08s/it]",
            "100%|██████████| 37/37 [00:12<00:00,  2.95it/s]",
            "Loading checkpoint shards: 100%|██████████| 12/12 [00:02<00:00,  5.1it/s]",
            "saving checkpoint: out/demo-step00000250.safetensors",
        ] {
            assert_eq!(parse_progress_line(other), None, "{other}");
        }
        // A short run's own bar still does.
        assert_eq!(parse_progress_line("steps:  50%|█████     | 4/8 [00:03<00:03,  1.21it/s, avr_loss=0.2]").map(|p| (p.0, p.1)), Some((4, 8)));
    }

    #[test]
    fn sample_filename_extracts_step_and_prompt_role() {
        // What musubi-tuner v0.3.6 writes: `<name>_<step>_<prompt>_<time>_<seed>.png`.
        let (s1, r1) = parse_sample_filename(Path::new("mira_000500_01_20261205123000_1337.png"), 99);
        assert_eq!((s1, r1), (500, PromptRole::NewScene));
        let (s2, r2) = parse_sample_filename(Path::new("mira_000500_02_20261205123001_777.png"), 99);
        assert_eq!((s2, r2), (500, PromptRole::Control));
        // Without a seed.
        let (s3, r3) = parse_sample_filename(Path::new("mira_000250_00_20261205120000.png"), 99);
        assert_eq!((s3, r3), (250, PromptRole::Subject));
    }

    #[test]
    fn the_step_0_previews_keep_their_own_prompt_roles() {
        // `--sample_at_first` samples as "epoch 0", so the name carries
        // `e000000` where the step would be. All three used to come out as
        // Subject, which left New scene and Control with no baseline.
        for (file, role) in [
            ("mira_e000000_00_20261205120000_42.png", PromptRole::Subject),
            ("mira_e000000_01_20261205120009_1337.png", PromptRole::NewScene),
            ("mira_e000000_02_20261205120018_777.png", PromptRole::Control),
        ] {
            // Step 0 whatever the trainer has reported by the time the file is seen.
            assert_eq!(parse_sample_filename(Path::new(file), 0), (0, role), "{file}");
            assert_eq!(parse_sample_filename(Path::new(file), 50), (0, role), "{file}");
        }
        // A name this app doesn't know keeps the reported step.
        assert_eq!(parse_sample_filename(Path::new("something_else.png"), 75), (75, PromptRole::Subject));
        // An epoch-end sample mid-run takes the step the trainer last reported.
        assert_eq!(
            parse_sample_filename(Path::new("mira_e000025_01_20261205130000_1337.png"), 500),
            (500, PromptRole::NewScene)
        );
    }

    #[test]
    fn digits_in_the_lora_name_are_not_the_step() {
        let (step, role) = parse_sample_filename(Path::new("mira_202612_v2_000750_02_20261205123001_777.png"), 3);
        assert_eq!((step, role), (750, PromptRole::Control));
        let (step, role) = parse_sample_filename(Path::new("set_123456_000250_00_20261205123001_42.png"), 3);
        assert_eq!((step, role), (250, PromptRole::Subject));
    }

    #[test]
    fn checkpoints_are_found_by_name_and_step() {
        assert_eq!(checkpoint_step(Path::new("out/mira-step00000250.safetensors")), Some(250));
        assert_eq!(checkpoint_step(Path::new("out/my-lora-step00001500.safetensors")), Some(1500));
        assert_eq!(checkpoint_step(Path::new("out/mira.safetensors")), None);
        assert_eq!(checkpoint_step(Path::new("out/mira-stepping.safetensors")), None);

        let dir = scratch("ckpts");
        for f in ["mira.safetensors", "mira-step00000250.safetensors", "mira-step00000500.safetensors", "mira_other.safetensors", "mira-step00000250.txt"] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let mut found = collect_checkpoints(&dir, "mira");
        found.sort_by_key(|(s, _)| *s);
        let steps: Vec<u32> = found.iter().map(|(s, _)| *s).collect();
        assert_eq!(steps, vec![0, 250, 500]);
        assert!(found.iter().all(|(_, p)| !p.ends_with("mira_other.safetensors")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn train_args_apply_anti_crunch_krea2_shift_and_turbo_rules() {
        let cfg = Krea2JobConfig::default();
        let args24 = default_args(&cfg, 24.0);
        assert!(args24.contains(&"krea2_shift".to_string()));
        assert!(args24.contains(&ANTI_CRUNCH_EXCLUDE.to_string()));
        assert!(args24.contains(&"--turbo_dit".to_string()));
        assert!(args24.contains(&"--fp8_scaled".to_string()));
        assert!(!args24.contains(&"--blocks_to_swap".to_string()));

        // On 16 GB, blocks_to_swap > 0 => MUST NOT pass --turbo_dit.
        let args16 = default_args(&cfg, 16.0);
        assert!(args16.contains(&"--blocks_to_swap".to_string()));
        assert!(!args16.contains(&"--turbo_dit".to_string()));
        // The swapped blocks are streamed — where there are any.
        assert!(args16.contains(&"--block_swap_h2d_only".to_string()));
        assert!(!args24.contains(&"--block_swap_h2d_only".to_string()));

        // Not an option of the pinned trainer: it refused the whole run.
        assert!(!args16.contains(&"--caption_dropout_rate".to_string()));
    }

    #[test]
    fn the_turbo_lora_draws_turbo_previews_where_the_turbo_model_cant() {
        let cfg = Krea2JobConfig::default();
        let lora = TurboAssets { dit: false, lora: true };
        // 16 GB trains with block swap: the LoRA, never the full model.
        let args16 = args_with(&cfg, 16.0, TurboAssets { dit: true, lora: true }, None);
        assert!(args16.contains(&"--blocks_to_swap".to_string()));
        assert_eq!(value_of(&args16, "--turbo_lora"), Some("turbo_lora.safetensors"));
        assert!(!args16.contains(&"--turbo_dit".to_string()));
        // Without block swap the full model wins when it is there…
        let args24 = args_with(&cfg, 24.0, TurboAssets { dit: true, lora: true }, None);
        assert!(args24.contains(&"--turbo_dit".to_string()) && !args24.contains(&"--turbo_lora".to_string()));
        // …and the LoRA serves when it isn't.
        assert_eq!(value_of(&args_with(&cfg, 24.0, lora, None), "--turbo_lora"), Some("turbo_lora.safetensors"));
        // The trainer refuses both at once, on every tier.
        for vram in [12.0, 16.0, 24.0, 48.0] {
            let args = args_with(&cfg, vram, TurboAssets { dit: true, lora: true }, None);
            assert!(!(args.contains(&"--turbo_dit".to_string()) && args.contains(&"--turbo_lora".to_string())), "{vram}");
        }
        // Neither file, or previews off: neither option.
        for args in [
            args_with(&cfg, 16.0, TurboAssets::NONE, None),
            args_with(&Krea2JobConfig { live_previews: false, ..cfg.clone() }, 16.0, lora, None),
        ] {
            assert!(!args.iter().any(|a| a.starts_with("--turbo")), "{args:?}");
        }

        // The prompts are drawn the way the model they run on needs.
        let turbo = build_sample_prompts(&cfg, SamplePreviewMode::TurboLora);
        assert!(turbo.contains("--s 8 --l 1") && !turbo.contains("--n "), "{turbo}");
        let raw = build_sample_prompts(&cfg, SamplePreviewMode::RawCfg);
        assert!(raw.contains("--s 24 --l 5.5") && raw.contains("--n "), "{raw}");
    }

    #[test]
    fn a_run_that_carries_on_loads_the_checkpoint_and_skips_the_baseline() {
        let first = Krea2JobConfig { steps: 1500, learning_rate: 1e-4, ..Default::default() };
        // Half way: half the cosine, the other half of the steps.
        let next = first.continued(750).unwrap();
        assert_eq!((next.steps, next.step_offset, next.end_step()), (750, 750, 1500));
        assert!((next.learning_rate - 5e-5).abs() < 1e-7, "{}", next.learning_rate);
        // Near the end the rate has a floor, and too few steps left is no run.
        let late = first.continued(1400).unwrap();
        assert_eq!(late.steps, 100);
        assert!((late.learning_rate - 1.5e-5).abs() < 1e-7, "{}", late.learning_rate);
        assert!(first.continued(1451).is_none());
        assert!(first.continued(1500).is_none() && first.continued(9000).is_none());
        // A raised total gives more steps; a run that already carried on counts from its own start.
        let longer = Krea2JobConfig { steps: 2000, ..first.clone() }.continued(1500).unwrap();
        assert_eq!((longer.steps, longer.step_offset), (500, 1500));
        let again = next.continued(1000).unwrap();
        assert_eq!((again.steps, again.step_offset, again.end_step()), (500, 1000, 1500));
        assert!(again.learning_rate < next.learning_rate);
        // What it carries on with survives the checks every job goes through.
        assert_eq!(next.sanitized().step_offset, 750);

        let init = Path::new("runs/demo_1/output/demo-step00000750.safetensors");
        let args = args_with(&next, 16.0, TurboAssets::NONE, Some(init));
        assert_eq!(value_of(&args, "--network_weights"), Some(init.to_string_lossy().as_ref()));
        assert!(args.contains(&"--dim_from_weights".to_string()));
        assert_eq!(value_of(&args, "--max_train_steps"), Some("750"));
        assert_eq!(value_of(&args, "--lr_warmup_steps"), Some("20"));
        // The untrained baseline was drawn by the first run.
        assert!(!args.contains(&"--sample_at_first".to_string()));
        assert!(args.contains(&"--sample_prompts".to_string()));
        // The trainer's own resume starts its count and schedule from zero.
        assert!(!args.contains(&"--resume".to_string()));

        // A fresh run: none of that.
        let fresh = args_with(&first, 16.0, TurboAssets::NONE, None);
        assert!(!fresh.contains(&"--network_weights".to_string()) && !fresh.contains(&"--dim_from_weights".to_string()));
        assert!(fresh.contains(&"--sample_at_first".to_string()));
        assert_eq!(value_of(&fresh, "--lr_warmup_steps"), Some("120"));
    }

    #[test]
    fn the_advanced_settings_reach_the_trainer() {
        let plain = default_args(&Krea2JobConfig::default(), 24.0);
        assert_eq!(value_of(&plain, "--seed"), Some("42"));
        assert_eq!(value_of(&plain, "--optimizer_type"), Some("adamw8bit"));
        assert_eq!(value_of(&plain, "--save_every_n_steps"), Some("250"));
        for absent in ["--gradient_accumulation_steps", "--network_dropout", "--optimizer_args"] {
            assert!(!plain.contains(&absent.to_string()), "{absent}");
        }
        assert_eq!(value_of(&plain, "--metadata_title"), Some("demo"));
        assert_eq!(value_of(&plain, "--training_comment"), Some("Trained with Clarity TagFlow; trigger word: sks"));

        let cfg = Krea2JobConfig {
            seed: 7,
            grad_accum: 4,
            network_dropout: 0.1,
            optimizer: Optimizer::Adafactor,
            checkpoint_every: 100,
            batch_size: 2,
            repeats: 3,
            trigger_word: String::new(),
            ..Default::default()
        };
        let args = default_args(&cfg, 24.0);
        assert_eq!(value_of(&args, "--seed"), Some("7"));
        assert_eq!(value_of(&args, "--gradient_accumulation_steps"), Some("4"));
        assert_eq!(value_of(&args, "--network_dropout"), Some("0.100"));
        assert_eq!(value_of(&args, "--optimizer_type"), Some("adafactor"));
        assert_eq!(value_of(&args, "--optimizer_args"), Some("relative_step=False"));
        // Checkpoints on their own interval; previews keep theirs.
        assert_eq!(value_of(&args, "--save_every_n_steps"), Some("100"));
        assert_eq!(value_of(&args, "--sample_every_n_steps"), Some("250"));
        assert_eq!(value_of(&args, "--training_comment"), Some("Trained with Clarity TagFlow"));
        let toml = build_dataset_toml(Path::new("C:\\run\\dataset"), Path::new("/run/cache"), &cfg);
        assert!(toml.contains("batch_size = 2\n") && toml.contains("num_repeats = 3\n"), "{toml}");
        assert!(toml.contains("image_directory = \"C:/run/dataset\""), "{toml}");

        // 8-bit AdamW is NVIDIA's: asked for on AMD, the run still starts.
        assert_eq!(Optimizer::AdamW8bit.arg(GpuBackend::Rocm), "adamw");
        assert_eq!(Optimizer::Auto.arg(GpuBackend::Rocm), "adamw");
        assert_eq!(Optimizer::AdamW.arg(GpuBackend::Cuda), "adamw");
    }

    #[test]
    fn a_z_image_run_uses_its_own_scripts_and_options() {
        let cfg = Krea2JobConfig { base: BaseModel::ZImage, ..Default::default() };
        let args = args_with(&cfg, 16.0, TurboAssets { dit: true, lora: true }, None);
        assert_eq!(value_of(&args, "--network_module"), Some("networks.lora_zimage"));
        assert_eq!(value_of(&args, "--timestep_sampling"), Some("shift"));
        assert_eq!(value_of(&args, "--discrete_flow_shift"), Some("2.0"));
        // Nothing of Krea 2's: its shift, its module names, its Turbo files.
        for krea in ["krea2_shift", "networks.lora_krea2", "--network_args", "--turbo_dit", "--turbo_lora"] {
            assert!(!args.contains(&krea.to_string()), "{krea}");
        }
        assert!(args.contains(&"--fp8_llm".to_string()));
        // Its trainer wants the text encoder even when nothing is drawn.
        let quiet = args_with(&Krea2JobConfig { live_previews: false, ..cfg.clone() }, 24.0, TurboAssets::NONE, None);
        assert_eq!(value_of(&quiet, "--text_encoder"), Some("te.safetensors"));
        assert!(!quiet.contains(&"--sample_prompts".to_string()) && !quiet.contains(&"--fp8_base".to_string()));
        // Block swap stays within what each model has.
        for (base, most) in [(BaseModel::Krea2, 26), (BaseModel::ZImage, 28)] {
            for vram in [12.0, 16.0, 24.0, 48.0] {
                assert!(plan_for(base, vram, GpuBackend::Cuda, TurboAssets::NONE).blocks_to_swap <= most);
            }
        }
        // The base model is drawn with CFG.
        let prompts = build_sample_prompts(&cfg, SamplePreviewMode::RawCfg);
        assert!(prompts.contains("--s 20 --l 4") && prompts.contains("--n "), "{prompts}");
        assert_eq!(BaseModel::ZImage.scripts()[2], "zimage_train_network.py");
        // A job saved before there was a choice is a Krea 2 job.
        let old: Krea2JobConfig = serde_json::from_str(r#"{"lora_name":"mira","steps":900}"#).unwrap();
        assert_eq!((old.base, old.steps, old.seed, old.repeats, old.turbo_previews), (BaseModel::Krea2, 900, 42, 1, true));
    }

    #[test]
    fn the_trainer_script_is_run_directly_not_through_a_launcher() {
        // `accelerate launch` starts the script as a second process, which Stop
        // then left running on the GPU.
        let args = default_args(&Krea2JobConfig::default(), 12.0);
        assert_eq!(args[0], "krea2_train_network.py");
        assert!(!args.iter().any(|a| a.contains("accelerate")), "{args:?}");
        assert!(!args.contains(&"-m".to_string()));
        assert!(!args.contains(&"--num_cpu_threads_per_process".to_string()));
        // The precision the launcher used to pass on still reaches the script, once.
        let at = args.iter().position(|a| a == "--mixed_precision").unwrap();
        assert_eq!(args[at + 1], "bf16");
        assert_eq!(args.iter().filter(|a| *a == "--mixed_precision").count(), 1);
        // fp8 only ever as the pair the Krea 2 trainer accepts.
        assert_eq!(args.contains(&"--fp8_base".to_string()), args.contains(&"--fp8_scaled".to_string()));
    }

    #[test]
    fn a_job_from_anywhere_is_brought_into_range() {
        let wild = Krea2JobConfig {
            lora_name: "../../evil name".into(),
            trigger_word: "sks\n--i /etc/passwd".into(),
            steps: 4_000_000,
            learning_rate: f32::NAN,
            rank: 9000,
            alpha: 0,
            resolution: 99_999,
            preview_every: 1,
            prompt_subject: "# a portrait --n nothing --i C:\\secret.png\r\nsecond line --w 99999".into(),
            prompt_scene: "x".repeat(5000),
            checkpoint_every: 3,
            repeats: 0,
            batch_size: 4000,
            grad_accum: 0,
            network_dropout: f32::NAN,
            step_offset: u32::MAX,
            ..Default::default()
        };
        let job = wild.sanitized();
        assert_eq!((job.checkpoint_every, job.repeats, job.batch_size, job.grad_accum), (50, 1, 8, 1));
        assert_eq!(job.network_dropout, 0.0);
        // Far enough to carry any run on, never enough to overflow a step count.
        assert!(job.step_offset.checked_add(job.steps).is_some());
        assert_eq!(Krea2JobConfig { network_dropout: 7.0, ..Default::default() }.sanitized().network_dropout, 0.5);
        assert_eq!(job.lora_name, "______evil_name");
        assert_eq!(job.steps, MAX_STEPS);
        assert_eq!(job.learning_rate, TrainPreset::Character.default_lr());
        assert_eq!((job.rank, job.alpha), (128, 1));
        assert_eq!(job.resolution, 1280);
        assert_eq!(job.preview_every, 50);
        assert_eq!(job.prompt_scene.chars().count(), 600);
        // Nothing that can start an option, a comment or a second line in the
        // trainer's prompt file.
        for text in [&job.trigger_word, &job.prompt_subject] {
            assert!(!text.contains("--"), "{text}");
            assert!(!text.contains('\n') && !text.contains('\r'), "{text}");
            assert!(!text.starts_with('#'), "{text}");
        }
        let prompts = build_sample_prompts(&job, SamplePreviewMode::RawCfg);
        // The comment line and one line per prompt, each with only this app's options.
        assert_eq!(prompts.lines().count(), 4);
        for line in prompts.lines().skip(1) {
            assert_eq!(line.matches(" --w ").count(), 1, "{line}");
            assert_eq!(line.matches(" --i ").count(), 0, "{line}");
            assert_eq!(line.matches(" --n ").count(), 1, "{line}");
        }

        // Infinite and too-small values too.
        let tiny = Krea2JobConfig { learning_rate: f32::INFINITY, steps: 0, ..Default::default() }.sanitized();
        assert_eq!(tiny.steps, MIN_STEPS);
        assert!(tiny.learning_rate.is_finite());
        assert_eq!(tiny.preview_every, MIN_STEPS);

        // A normal job is left exactly as it was set.
        let normal = Krea2JobConfig { prompt_subject: "sks, a well-lit close-up portrait".into(), ..Default::default() };
        let kept = normal.sanitized();
        assert_eq!(kept.prompt_subject, normal.prompt_subject);
        assert_eq!((kept.steps, kept.rank, kept.alpha, kept.resolution), (normal.steps, normal.rank, normal.alpha, normal.resolution));
        assert_eq!(kept.learning_rate, normal.learning_rate);
        assert_eq!(kept.lora_name, normal.lora_name);
    }

    #[test]
    fn lora_names_are_safe_file_names() {
        let named = |n: &str| Krea2JobConfig { lora_name: n.into(), ..Default::default() }.clean_name();
        assert_eq!(named("  my char v2 "), "my_char_v2");
        assert_eq!(named(""), "krea2_lora");
        assert_eq!(named("CON"), "lora_CON");
        assert_eq!(named("lpt1"), "lora_lpt1");
        assert_eq!(named("comet"), "comet");
        assert_eq!(named(&"a".repeat(300)).len(), 64);
    }

    #[test]
    fn installing_a_lora_never_replaces_one_that_is_there() {
        let dir = scratch("loras");
        let src = dir.join("trained.bin");
        std::fs::write(&src, b"first").unwrap();
        let loras = dir.join("loras");

        let a = install_lora_into(&loras, &src, "mira", &[]).unwrap();
        assert_eq!(a, loras.join("mira.safetensors"));
        std::fs::write(&src, b"second").unwrap();
        let b = install_lora_into(&loras, &src, "mira", &[]).unwrap();
        assert_eq!(b, loras.join("mira_2.safetensors"));
        std::fs::write(&src, b"third").unwrap();
        // Not a safetensors file at all: copied as it is, whatever is to be added.
        let c = install_lora_into(&loras, &src, "mira", &[("modelspec.trigger_phrase", "mira".into())]).unwrap();
        assert_eq!(c, loras.join("mira_3.safetensors"));

        assert_eq!(std::fs::read(&a).unwrap(), b"first");
        assert_eq!(std::fs::read(&b).unwrap(), b"second");
        assert_eq!(std::fs::read(&c).unwrap(), b"third");
        // No temp file left beside them.
        assert_eq!(std::fs::read_dir(&loras).unwrap().count(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_installed_lora_carries_its_trigger_word() {
        let dir = scratch("metadata");
        let src = dir.join("demo.safetensors");
        let data: Vec<u8> = (0..=255u8).cycle().take(5000).collect();
        let keys = ["lora_unet_blocks_0_attn_wq.lora_down.weight", "lora_unet_blocks_0_attn_wq.alpha"];
        safetensors_file(&src, &keys, Some(&[("modelspec.title", "demo"), ("ss_steps", "1500")]), &data);
        assert!(lora_has_trainer_keys(&src));

        let cfg = Krea2JobConfig { lora_name: "demo".into(), trigger_word: " mira ".into(), preset: TrainPreset::Style, ..Default::default() };
        let installed = install_lora_into(&dir.join("loras"), &src, "demo", &lora_metadata(&cfg)).unwrap();
        let (header, len) = read_safetensors_header(&installed).unwrap();
        let meta = header["__metadata__"].as_object().unwrap();
        // Where Generate looks for it, beside what the trainer wrote.
        assert_eq!(meta["modelspec.trigger_phrase"], "mira");
        assert_eq!(meta["clarity.preset"], "Style");
        assert_eq!((meta["modelspec.title"].as_str(), meta["ss_steps"].as_str()), (Some("demo"), Some("1500")));
        // Every tensor entry as it was, and the tensors themselves untouched.
        for key in keys {
            assert_eq!(header[key]["data_offsets"], serde_json::json!([0, 4]), "{key}");
        }
        assert_eq!(len % 8, 0);
        let bytes = std::fs::read(&installed).unwrap();
        assert_eq!(&bytes[8 + len as usize..], &data[..]);
        // The run's own file wasn't changed.
        assert!(!read_safetensors_header(&src).unwrap().0["__metadata__"].as_object().unwrap().contains_key("modelspec.trigger_phrase"));

        // No trigger word: none written. No metadata block yet: one is made.
        assert!(!lora_metadata(&Krea2JobConfig { trigger_word: "  ".into(), ..Default::default() }).iter().any(|(k, _)| *k == "modelspec.trigger_phrase"));
        let bare = dir.join("bare.safetensors");
        safetensors_file(&bare, &["diffusion_model.blocks.0.attn.wq.lora_A.weight"], None, &data);
        // (ComfyUI's key names: not what the trainer can start from.)
        assert!(!lora_has_trainer_keys(&bare));
        let installed = install_lora_into(&dir.join("loras"), &bare, "bare", &lora_metadata(&cfg)).unwrap();
        assert_eq!(read_safetensors_header(&installed).unwrap().0["__metadata__"]["modelspec.trigger_phrase"], "mira");

        // Files that only look the part.
        let cut_short = dir.join("short.safetensors");
        std::fs::write(&cut_short, 4000u64.to_le_bytes()).unwrap();
        assert!(read_safetensors_header(&cut_short).is_none() && !lora_has_trainer_keys(&cut_short));
        assert!(read_safetensors_header(&dir.join("missing.safetensors")).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn zip_of(path: &Path, files: &[(&str, &[u8])]) {
        let mut zw = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
        let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        for (name, bytes) in files {
            zw.start_file(*name, opts).unwrap();
            zw.write_all(bytes).unwrap();
        }
        zw.finish().unwrap();
    }

    #[test]
    fn a_dataset_archive_is_unpacked_flat_and_within_limits() {
        let dir = scratch("unzip");
        let zip = dir.join("dataset.zip");
        zip_of(
            &zip,
            &[
                ("img_0000.png", b"png-bytes"),
                ("img_0000.txt", b"a caption"),
                ("nested/deeper/img_0001.JPG", b"jpg-bytes"),
                ("run_me.py", b"import os"),
                ("readme.md", b"hello"),
            ],
        );
        let out = dir.join("out");
        assert_eq!(extract_dataset_zip(&zip, &out, 100, 1 << 20), Ok(3));
        let mut names: Vec<String> =
            std::fs::read_dir(&out).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names, ["img_0000.png", "img_0000.txt", "img_0001.JPG"]);
        assert_eq!(std::fs::read(out.join("img_0001.JPG")).unwrap(), b"jpg-bytes");

        // Too many files.
        let many = dir.join("many.zip");
        let files: Vec<(String, &[u8])> = (0..6).map(|i| (format!("img_{i}.png"), &b"x"[..])).collect();
        let refs: Vec<(&str, &[u8])> = files.iter().map(|(n, b)| (n.as_str(), *b)).collect();
        zip_of(&many, &refs);
        assert!(extract_dataset_zip(&many, &dir.join("out_many"), 5, 1 << 20).unwrap_err().contains("too many files"));

        // A small archive that unpacks to far more than allowed (it compresses
        // to almost nothing) is cut off at the limit, not written out in full.
        let bomb = dir.join("bomb.zip");
        let big = vec![0u8; 4 << 20];
        zip_of(&bomb, &[("img_0000.png", &big)]);
        assert!(std::fs::metadata(&bomb).unwrap().len() < 64 * 1024);
        let out_bomb = dir.join("out_bomb");
        assert!(extract_dataset_zip(&bomb, &out_bomb, 100, 1 << 20).unwrap_err().contains("too large"));
        assert!(std::fs::metadata(out_bomb.join("img_0000.png")).unwrap().len() <= (1 << 20) + 1);
        // Exactly at the limit is fine.
        assert_eq!(extract_dataset_zip(&bomb, &dir.join("out_fit"), 100, 4 << 20), Ok(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn old_run_folders_are_pruned_newest_kept() {
        let dir = scratch("prune");
        for (i, name) in ["oldest", "older", "newer", "newest"].iter().enumerate() {
            let run = dir.join(name);
            std::fs::create_dir_all(run.join("output")).unwrap();
            std::fs::write(run.join("output").join("x.safetensors"), b"x").unwrap();
            let at = std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000 + i as u64 * 3600);
            // Windows only opens a folder with FILE_FLAG_BACKUP_SEMANTICS, and
            // needs FILE_WRITE_ATTRIBUTES to change its time.
            #[cfg(windows)]
            let folder = {
                use std::os::windows::fs::OpenOptionsExt;
                std::fs::OpenOptions::new().access_mode(0x0100).custom_flags(0x0200_0000).open(&run).unwrap()
            };
            #[cfg(not(windows))]
            let folder = std::fs::File::open(&run).unwrap();
            folder.set_modified(at).unwrap();
        }
        std::fs::write(dir.join("a_file.txt"), b"not a run").unwrap();

        let mut logged = Vec::new();
        // The run a new one carries on from stays, however old it is.
        let oldest = dir.join("oldest");
        prune_runs(&dir, 2, Some(&oldest), &mut |ev| {
            if let EngineEvent::Log(l) = ev {
                logged.push(l);
            }
        });
        assert!(dir.join("newest").is_dir() && dir.join("newer").is_dir());
        assert!(!dir.join("older").exists() && oldest.is_dir());
        assert!(dir.join("a_file.txt").is_file());
        assert_eq!(logged.len(), 1);

        // Nor is a run an app is still training in ever removed.
        let live = runs::RunLog::start(&dir.join("newer"), runs::RunManifest::default());
        prune_runs(&dir, 0, None, &mut |_| {});
        assert!(!dir.join("newest").exists() && !oldest.exists());
        assert!(dir.join("newer").is_dir());
        drop(live);
        prune_runs(&dir, 0, None, &mut |_| {});
        assert!(!dir.join("newer").exists());
        // A folder that isn't there is nothing to do.
        prune_runs(&dir.join("missing"), 0, None, &mut |_| {});
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_a_link_run_folder_can_be_discarded() {
        // Never a path outside `training/link_runs/`.
        let dir = scratch("discard");
        let keep = dir.join("output");
        std::fs::create_dir_all(&keep).unwrap();
        discard_run(&keep);
        discard_run(&dir);
        discard_run(&runs_parent(RunFor::ThisPc).join("some_run"));
        assert!(keep.is_dir());
        assert_ne!(runs_parent(RunFor::ThisPc), runs_parent(RunFor::LinkPeer));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_training_run_at_a_time() {
        let first = TrainingGuard::acquire();
        // Another test may hold it at this moment; when this one got it, a
        // second claim is refused until the first is dropped.
        if first.is_some() {
            assert!(training_in_progress());
            assert!(TrainingGuard::acquire().is_none());
            drop(first);
            let again = TrainingGuard::acquire();
            assert!(again.is_some());
        }
    }

    #[test]
    fn the_environment_counts_only_when_complete_and_for_this_trainer() {
        let dir = scratch("env");
        let env = dir.join("venv");
        let base = dir.join("base_python");
        std::fs::create_dir_all(&base).unwrap();
        let py = env_python(&env);
        std::fs::create_dir_all(py.parent().unwrap()).unwrap();
        std::fs::write(&py, b"").unwrap();
        // Python alone isn't an environment.
        assert!(!env_ready(&env));
        std::fs::write(env.join("pyvenv.cfg"), format!("home = {}\ninclude-system-site-packages = true\n", base.display())).unwrap();
        assert_eq!(env_home(&env).as_deref(), Some(base.as_path()));
        // Packages not (or not completely) installed yet.
        assert!(!env_ready(&env));
        // Installed for another trainer commit.
        std::fs::write(env.join(ENV_OK_FILE), "0123456789abcdef").unwrap();
        assert!(!env_ready(&env));
        std::fs::write(env.join(ENV_OK_FILE), format!("{MUSUBI_REF}\n")).unwrap();
        assert!(env_ready(&env));
        // The Python it was built on is gone (ComfyUI's folder was deleted).
        std::fs::remove_dir_all(&base).unwrap();
        assert!(!env_ready(&env));

        // The trainer: the pinned commit, with its scripts.
        let musubi = dir.join("musubi-tuner");
        let scripts = musubi.join("src").join("musubi_tuner");
        std::fs::create_dir_all(&scripts).unwrap();
        for f in [BaseModel::Krea2, BaseModel::ZImage].iter().flat_map(|base| base.scripts()) {
            std::fs::write(scripts.join(f), b"").unwrap();
        }
        // A copy from before the download was pinned has no mark: fetched again.
        assert!(!musubi_ready(&musubi));
        std::fs::write(musubi.join(MUSUBI_REF_FILE), MUSUBI_REF).unwrap();
        assert!(musubi_ready(&musubi));
        std::fs::remove_file(scripts.join("krea2_cache_latents.py")).unwrap();
        assert!(!musubi_ready(&musubi));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_full_precision_weights_count_as_installed() {
        let models = scratch("weights");
        let put = |sub: &str, name: &str| {
            std::fs::create_dir_all(models.join(sub)).unwrap();
            std::fs::write(models.join(sub).join(name), b"w").unwrap();
        };
        // What Generate's own Krea 2 setup downloads: ComfyUI's ready-made fp8
        // files, which musubi-tuner's Krea 2 loader doesn't read.
        put("diffusion_models", "krea2_turbo_fp8_scaled.safetensors");
        put("diffusion_models", "krea2_raw_fp8_scaled.safetensors");
        put("text_encoders", "qwen3vl_4b_fp8_scaled.safetensors");
        put("vae", "qwen_image_vae.safetensors");
        let found = weights_in(&models, BaseModel::Krea2);
        assert_eq!((found.raw_dit, found.turbo_dit, found.text_encoder), (None, None, None));
        assert!(found.vae.is_some());
        // So setup still fetches the bf16 ones training needs.
        let missing = InstallStatus { python: Some("py".into()), musubi_dir: Some("m".into()), ..weights_in(&models, BaseModel::Krea2) };
        assert!(missing.missing_summary().iter().any(|m| m.contains("RAW")));
        // And knows how much that is, with and without the Turbo files.
        let plain = SetupPlan { base: BaseModel::Krea2, turbo_lora: false, turbo_dit: false };
        assert_eq!(missing.bytes_to_download(plain), SIZE_KREA2_RAW + SIZE_KREA2_TE);
        assert_eq!(missing.bytes_to_download(SetupPlan::for_base(BaseModel::Krea2)), SIZE_KREA2_RAW + SIZE_KREA2_TE + SIZE_KREA2_TURBO_LORA);
        assert_eq!(
            missing.bytes_to_download(SetupPlan { turbo_dit: true, ..plain }),
            SIZE_KREA2_RAW + SIZE_KREA2_TE + SIZE_KREA2_TURBO
        );

        put("diffusion_models", "krea2_raw_bf16.safetensors");
        put("text_encoders", "qwen3vl_4b_bf16.safetensors");
        let found = weights_in(&models, BaseModel::Krea2);
        assert!(found.raw_dit.as_ref().is_some_and(|p| p.ends_with("krea2_raw_bf16.safetensors")));
        assert!(found.text_encoder.as_ref().is_some_and(|p| p.ends_with("qwen3vl_4b_bf16.safetensors")));
        assert_eq!(found.turbo_dit, None);
        let ready = InstallStatus { python: Some("py".into()), musubi_dir: Some("m".into()), ..found };
        assert!(ready.ready());
        assert_eq!(ready.bytes_to_download(plain), 0);
        // Turbo previews are an extra, never part of being ready.
        assert_eq!(ready.turbo(), TurboAssets::NONE);

        // Z-Image is its own set of files: Krea 2's don't count for it, nor
        // the Turbo model Generate draws with.
        put("diffusion_models", "z_image_turbo_bf16.safetensors");
        let z = weights_in(&models, BaseModel::ZImage);
        assert_eq!((z.raw_dit.clone(), z.text_encoder.clone(), z.vae.clone()), (None, None, None));
        assert!(z.missing_summary().iter().any(|m| m.contains("Z-Image base model")));
        assert_eq!(z.bytes_to_download(SetupPlan::for_base(BaseModel::ZImage)), SIZE_TRAINER_ENV + SIZE_ZIMAGE_DIT + SIZE_ZIMAGE_TE + SIZE_ZIMAGE_VAE);
        put("diffusion_models", "z_image_bf16.safetensors");
        put("text_encoders", "qwen_3_4b.safetensors");
        put("vae", "ae.safetensors");
        let z = weights_in(&models, BaseModel::ZImage);
        assert!(InstallStatus { python: Some("py".into()), musubi_dir: Some("m".into()), ..z }.ready());
        let _ = std::fs::remove_dir_all(&models);
    }

    #[test]
    fn the_trainer_download_is_pinned_to_one_commit() {
        assert_eq!(MUSUBI_REF.len(), 40);
        assert!(MUSUBI_REF.chars().all(|c| c.is_ascii_hexdigit()));
        let url = musubi_zip_url();
        assert!(url.ends_with(&format!("/archive/{MUSUBI_REF}.zip")), "{url}");
        assert!(!url.contains("refs/heads") && !url.contains("main"), "{url}");
    }

    #[test]
    fn only_subdir_wants_exactly_one_folder() {
        let dir = scratch("only");
        assert_eq!(only_subdir(&dir), None);
        std::fs::create_dir_all(dir.join("musubi-tuner-abc")).unwrap();
        std::fs::write(dir.join("stray.txt"), b"").unwrap();
        assert_eq!(only_subdir(&dir), Some(dir.join("musubi-tuner-abc")));
        std::fs::create_dir_all(dir.join("second")).unwrap();
        assert_eq!(only_subdir(&dir), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Stop must end the trainer's children too, not just the process spawned.
    #[cfg(target_os = "linux")]
    #[test]
    fn stopping_kills_the_whole_process_tree() {
        // A shell that starts a long-lived child of its own (as a launcher or
        // a trainer with data-loader workers does), says its pid, and waits.
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "sleep 300 & echo $!; wait"]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child = spawn_tree(&mut cmd).unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).unwrap();
        let grandchild: u32 = line.trim().parse().unwrap();
        let alive = |pid: u32| {
            // Gone, or a zombie waiting to be collected, is not alive.
            std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .ok()
                .and_then(|s| s.rsplit_once(')').map(|(_, rest)| rest.trim_start().starts_with('Z')))
                .is_some_and(|zombie| !zombie)
        };
        assert!(alive(grandchild));
        assert!(alive(child.id()));

        let pid = child.id();
        kill_tree(&mut child);
        let gone_by = Instant::now() + Duration::from_secs(5);
        while alive(grandchild) && Instant::now() < gone_by {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!alive(grandchild), "the child's own child kept running");
        assert!(!alive(pid));
    }

    /// A whole run — staging, both caching steps, training, picking the LoRA,
    /// installing it, tidying up — with a stand-in for Python that records how
    /// it was called and writes the files musubi-tuner would.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_whole_run_end_to_end_with_a_stand_in_trainer() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("whole_run");
        // A dataset: two images, one captioned without the trigger word.
        let dataset = dir.join("my photos");
        std::fs::create_dir_all(&dataset).unwrap();
        // (Real pictures: a file that isn't one is left out of a run.)
        image::RgbImage::from_pixel(8, 8, image::Rgb([10, 200, 10])).save(dataset.join("b.png")).unwrap();
        image::RgbImage::from_pixel(8, 8, image::Rgb([200, 10, 10]))
            .save_with_format(dataset.join("a.JPG"), image::ImageFormat::Jpeg)
            .unwrap();
        std::fs::write(dataset.join("a.txt"), "a woman smiling\n").unwrap();
        std::fs::write(dataset.join("notes.md"), "not part of it").unwrap();
        // An "installed" trainer.
        let musubi = dir.join("musubi-tuner");
        let scripts = musubi.join("src").join("musubi_tuner");
        std::fs::create_dir_all(&scripts).unwrap();
        for f in [BaseModel::Krea2, BaseModel::ZImage].iter().flat_map(|base| base.scripts()) {
            std::fs::write(scripts.join(f), b"").unwrap();
        }
        let weight = |name: &str| {
            let p = dir.join(name);
            std::fs::write(&p, b"w").unwrap();
            p
        };
        let python = dir.join("python");
        std::fs::write(
            &python,
            r#"#!/bin/sh
echo "$*" >> "$0.log"
case "$1" in
*krea2_train_network.py)
  shift
  while [ $# -gt 0 ]; do
    case "$1" in
      --output_dir) out="$2"; shift ;;
      --output_name) name="$2"; shift ;;
    esac
    shift
  done
  printf 'steps: 100%%|##########| 50/50 [00:25<00:00,  2.00it/s, avr_loss=0.1]\r'
  head -c 4096 /dev/zero > "$out/$name-step00000050.safetensors"
  head -c 8192 /dev/zero > "$out/$name.safetensors"
  ;;
esac
exit 0
"#,
        )
        .unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
        let install = || InstallStatus {
            base: BaseModel::Krea2,
            python: Some(python.clone()),
            musubi_dir: Some(musubi.clone()),
            raw_dit: Some(weight("raw.safetensors")),
            turbo_dit: None,
            turbo_lora: None,
            text_encoder: Some(weight("te.safetensors")),
            vae: Some(weight("vae.safetensors")),
        };
        let source = RunSource::folder(&dataset);
        let gpu = LocalGpu { name: Some("Test GPU".into()), vram_total_gb: 11.99, vram_free_gb: 11.0, backend: GpuBackend::Cuda };
        let cfg = Krea2JobConfig { lora_name: "demo".into(), trigger_word: "mira".into(), steps: 50, ..Default::default() }.sanitized();
        let cancel = Arc::new(AtomicBool::new(false));
        let loras = dir.join("loras");

        // This PC's own run.
        let run_dir = dir.join("runs").join("demo_1");
        let mut progress = Vec::new();
        let res = train_in(&run_dir, &source, &cfg, &gpu, install(), Some(&loras), &cancel, &mut |ev| {
            if let EngineEvent::Progress { step, total_steps, .. } = ev {
                progress.push((step, total_steps));
            }
        });
        // The images were staged under plain names, each with a caption that
        // carries the trigger word; the user's own folder was left alone.
        let staged = run_dir.join("dataset");
        assert_eq!(std::fs::read(staged.join("img_0000.jpg")).unwrap(), std::fs::read(dataset.join("a.JPG")).unwrap());
        assert_eq!(std::fs::read_to_string(staged.join("img_0000.txt")).unwrap(), "mira, a woman smiling");
        assert_eq!(std::fs::read_to_string(staged.join("img_0001.txt")).unwrap(), "mira");
        assert_eq!(std::fs::read_to_string(dataset.join("a.txt")).unwrap(), "a woman smiling\n");
        assert!(!dataset.join("b.txt").exists());

        let run = tidy_run(&run_dir, res, RunFor::ThisPc, &cfg.lora_name).unwrap();
        assert_eq!(progress, vec![(50, 50)]);
        // The finished file is the LoRA (not the step checkpoint), installed once.
        assert_eq!(run.final_lora.as_deref(), Some(run_dir.join("output").join("demo.safetensors").as_path()));
        // For Krea 2 that same file is what ComfyUI loads; it ended at the run's last step.
        assert_eq!((run.comfy_lora.clone(), run.final_step), (run.final_lora.clone(), 50));
        assert_eq!(run.installed_to_comfy.as_deref(), Some(loras.join("demo.safetensors").as_path()));
        assert_eq!(std::fs::metadata(loras.join("demo.safetensors")).unwrap().len(), 8192);
        // Tidied: the copy of the images and the caches are gone, the output
        // stays — without the checkpoint of the last step, which is the
        // finished LoRA a second time.
        assert!(!run_dir.join("dataset").exists() && !run_dir.join("cache").exists());
        assert!(run_dir.join("output").join("demo.safetensors").is_file());
        assert!(!run_dir.join("output").join("demo-step00000050.safetensors").exists());

        // How the stand-in was called: latents, captions, then the trainer —
        // the script itself as the first argument each time.
        let log = std::fs::read_to_string(dir.join("python.log")).unwrap();
        let calls: Vec<&str> = log.lines().collect();
        assert_eq!(calls.len(), 3, "{log}");
        assert!(calls[0].contains("krea2_cache_latents.py --dataset_config") && calls[0].contains("--vae"), "{}", calls[0]);
        assert!(calls[1].contains("krea2_cache_text_encoder_outputs.py --dataset_config") && calls[1].contains("--batch_size 1"), "{}", calls[1]);
        assert!(calls[2].starts_with(&scripts.join("krea2_train_network.py").to_string_lossy().to_string()), "{}", calls[2]);
        for flag in ["--network_module networks.lora_krea2", "--timestep_sampling krea2_shift", "--fp8_base --fp8_scaled", "--blocks_to_swap 22", "--max_train_steps 50", "--output_name demo", "--sample_at_first"] {
            assert!(calls[2].contains(flag), "missing {flag}: {}", calls[2]);
        }
        assert!(!log.contains("accelerate"), "{log}");

        // The same job for a Link peer: trained, but nothing added to this PC's LoRAs.
        let peer_dir = dir.join("link_runs").join("demo_2");
        let res = train_in(&peer_dir, &source, &cfg, &gpu, install(), lora_destination(RunFor::LinkPeer).as_deref(), &cancel, &mut |_| {});
        let run = tidy_run(&peer_dir, res, RunFor::LinkPeer, &cfg.lora_name).unwrap();
        assert!(run.final_lora.is_some());
        assert_eq!(run.installed_to_comfy, None);
        assert_eq!(std::fs::read_dir(&loras).unwrap().count(), 1);
        assert_eq!(lora_destination(RunFor::ThisPc), Some(comfy_loras_dir()));

        // Carrying a run on: only from a LoRA the trainer itself saved, and
        // every step counted from where the first run stopped.
        let next = cfg.continued(0).map(|job| Krea2JobConfig { step_offset: 500, ..job }).unwrap();
        let not_a_lora = RunSource { init_weights: Some(run_dir.join("output").join("demo.safetensors")), ..source.clone() };
        let err = train_in(&dir.join("runs").join("demo_3"), &not_a_lora, &next, &gpu, install(), None, &cancel, &mut |_| {}).unwrap_err();
        assert!(err.contains("isn't a LoRA this trainer saved"), "{err}");
        let pickle = dir.join("weights.pt");
        std::fs::write(&pickle, b"not loaded").unwrap();
        let err = train_in(&dir.join("runs").join("demo_3"), &RunSource { init_weights: Some(pickle), ..source.clone() }, &next, &gpu, install(), None, &cancel, &mut |_| {})
            .unwrap_err();
        assert!(err.contains("isn't a LoRA this trainer saved"), "{err}");
        let checkpoint = dir.join("demo-step00000500.safetensors");
        safetensors_file(&checkpoint, &["lora_unet_blocks_0_attn_wq.lora_down.weight"], None, &[0; 16]);
        let carried = RunSource { init_weights: Some(checkpoint.clone()), ..source.clone() };
        let mut progress = Vec::new();
        let run = train_in(&dir.join("runs").join("demo_3"), &carried, &next, &gpu, install(), None, &cancel, &mut |ev| {
            if let EngineEvent::Progress { step, total_steps, .. } = ev {
                progress.push((step, total_steps));
            }
        })
        .unwrap();
        assert_eq!(progress, vec![(550, 550)]);
        assert_eq!(run.final_step, 550);
        let log = std::fs::read_to_string(dir.join("python.log")).unwrap();
        let last = log.lines().last().unwrap();
        assert!(last.contains(&format!("--network_weights {} --dim_from_weights", checkpoint.display())), "{last}");
        assert!(!last.contains("--sample_at_first"), "{last}");

        // A run that fails: a Link peer's leaves nothing at all; this PC's own
        // keeps the checkpoints it had saved and says where.
        for (run_for, kept) in [(RunFor::LinkPeer, false), (RunFor::ThisPc, true)] {
            let failed = dir.join(format!("failed_{kept}"));
            std::fs::create_dir_all(failed.join("dataset")).unwrap();
            std::fs::create_dir_all(failed.join("output")).unwrap();
            std::fs::write(failed.join("output").join("demo-step00000050.safetensors"), b"ckpt").unwrap();
            let err = tidy_run(&failed, Err("CUDA out of memory.".into()), run_for, "demo").unwrap_err();
            assert_eq!(failed.join("output").exists(), kept);
            assert!(!failed.join("dataset").exists());
            assert_eq!(err.contains("Checkpoints saved before that are in"), kept, "{err}");
        }
        // And one that failed before saving anything goes entirely.
        let empty = dir.join("failed_empty");
        std::fs::create_dir_all(empty.join("output")).unwrap();
        assert_eq!(tidy_run(&empty, Err("boom".into()), RunFor::ThisPc, "demo").unwrap_err(), "boom");
        assert!(!empty.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The whole watch loop against a stand-in trainer: a script that prints
    /// what musubi-tuner v0.3.6 prints and writes the files it writes (same
    /// names), then keeps "training" with a worker process until stopped.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_run_reports_progress_previews_and_checkpoints_then_stops_for_real() {
        let dir = scratch("watch");
        let out = dir.join("output");
        std::fs::create_dir_all(&out).unwrap();
        // A real (small) picture and safetensors file for the stand-in to "render".
        let png = dir.join("picture.png");
        image::RgbImage::from_fn(64, 64, |x, y| image::Rgb([(x * 4) as u8, (y * 4) as u8, 128])).save(&png).unwrap();
        assert!(std::fs::metadata(&png).unwrap().len() > 256);
        let ckpt = dir.join("ckpt.safetensors");
        safetensors_file(&ckpt, &["k"], None, &[0u8; 4]);

        let script = r#"
set -e
mkdir -p "$OUT/sample"
echo "INFO generating sample images at step / サンプル画像生成 ステップ: 0"
printf 'Denoising steps: 100%%|##########| 24/24 [00:01<00:00, 20.0it/s]\r'
cp "$PNG" "$OUT/sample/demo_e000000_00_20261205120000_42.png"
cp "$PNG" "$OUT/sample/demo_e000000_01_20261205120001_1337.png"
cp "$PNG" "$OUT/sample/demo_e000000_02_20261205120002_777.png"
printf 'steps:   0%%|          | 0/100 [00:00<?, ?it/s]\r'
printf 'steps:  50%%|#####     | 50/100 [00:25<00:25,  2.00it/s, avr_loss=0.125]\r'
cp "$CKPT" "$OUT/demo-step00000050.safetensors"
printf 'Denoising steps: 100%%|##########| 24/24 [00:01<00:00, 20.0it/s]\r'
cp "$PNG" "$OUT/sample/demo_000050_00_20261205120100_42.png"
sleep 300 &
echo "pid $!"
wait
"#;
        let env = [
            ("OUT", out.to_string_lossy().to_string()),
            ("PNG", png.to_string_lossy().to_string()),
            ("CKPT", ckpt.to_string_lossy().to_string()),
        ];
        let cancel = Arc::new(AtomicBool::new(false));
        let mut progress = Vec::new();
        let mut previews = Vec::new();
        let mut checkpoints = Vec::new();
        let mut worker: Option<u32> = None;
        let mut stages = Vec::new();
        let started = Instant::now();
        let res = run_training_process(&dir, "sh", &["-c", script], &env, &out, 100, 0, true, &cancel, &mut |ev| {
            match ev {
                EngineEvent::Progress { step, total_steps, loss, .. } => progress.push((step, total_steps, loss)),
                EngineEvent::Preview { step, role, .. } => previews.push((step, role)),
                EngineEvent::Checkpoint { step, .. } => checkpoints.push(step),
                EngineEvent::Log(l) => {
                    if let Some(pid) = l.strip_prefix("pid ") {
                        worker = pid.trim().parse().ok();
                    }
                }
                EngineEvent::Stage(s) => stages.push(s),
            }
            // Everything has been seen: the user clicks Stop.
            if worker.is_some() && previews.len() == 4 && checkpoints.len() == 1 {
                cancel.store(true, Ordering::SeqCst);
            }
            assert!(started.elapsed() < Duration::from_secs(60), "the stand-in trainer never got there");
        });

        assert_eq!(res, Err(STOPPED.to_string()));
        // Only the training bar moved the step: 0, then 50 — never the
        // preview's 24/24.
        assert_eq!(progress.iter().map(|p| (p.0, p.1)).collect::<Vec<_>>(), vec![(0, 100), (50, 100)]);
        assert_eq!(progress[1].2, Some(0.125));
        previews.sort_by_key(|(s, r)| {
            (*s, match r {
                PromptRole::Subject => 0,
                PromptRole::NewScene => 1,
                PromptRole::Control => 2,
            })
        });
        assert_eq!(
            previews,
            vec![
                (0, PromptRole::Subject),
                (0, PromptRole::NewScene),
                (0, PromptRole::Control),
                (50, PromptRole::Subject)
            ]
        );
        assert_eq!(checkpoints, vec![50]);
        assert!(stages.iter().any(|s| s.contains("Generating live preview")));
        // And Stop ended the trainer's worker too, not just the trainer.
        let worker = worker.unwrap();
        let alive = |pid: u32| {
            std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .ok()
                .and_then(|s| s.rsplit_once(')').map(|(_, rest)| rest.trim_start().starts_with('Z')))
                .is_some_and(|zombie| !zombie)
        };
        let gone_by = Instant::now() + Duration::from_secs(5);
        while alive(worker) && Instant::now() < gone_by {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!alive(worker), "the trainer's worker kept running after Stop");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A tiny HTTP server for the download tests: serves `body`, honouring
    /// `Range: bytes=N-`, and cuts the first `drop_first` connections off
    /// after `cut_at` bytes. Returns its URL and, per request it has seen,
    /// the byte the request asked to start from.
    fn serve(body: Vec<u8>, drop_first: usize, cut_at: usize) -> (String, Arc<std::sync::Mutex<Vec<usize>>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.bin", listener.local_addr().unwrap());
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_c = seen.clone();
        std::thread::spawn(move || {
            for (n, stream) in listener.incoming().enumerate() {
                let Ok(mut stream) = stream else { break };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut start = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        start = v.trim().trim_end_matches('-').parse().unwrap_or(0);
                    }
                }
                seen_c.lock().unwrap().push(start);
                if start >= body.len() {
                    let _ = write!(stream, "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", body.len());
                    continue;
                }
                let rest = &body[start..];
                let head = if start > 0 {
                    format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{}\r\n", body.len() - 1, body.len())
                } else {
                    "HTTP/1.1 200 OK\r\n".to_string()
                };
                let _ = write!(stream, "{head}Content-Length: {}\r\nConnection: close\r\n\r\n", rest.len());
                let send = if n < drop_first { &rest[..cut_at.min(rest.len())] } else { rest };
                let _ = stream.write_all(send);
                let _ = stream.flush();
            }
        });
        (url, seen)
    }

    fn test_body(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 31 % 251) as u8).collect()
    }

    #[test]
    fn a_broken_download_resumes_where_it_stopped() {
        let dir = scratch("dl_resume");
        let body = test_body(300_000);
        // The first connection dies after 100 000 bytes.
        let (url, seen) = serve(body.clone(), 1, 100_000);
        let dest = dir.join("model.bin");
        let cancel = AtomicBool::new(false);
        let mut retries = 0;
        download_file(&url, &dest, "Test model", &cancel, &mut |ev| {
            if matches!(&ev, EngineEvent::Log(l) if l.starts_with("Retrying")) {
                retries += 1;
            }
        })
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), body);
        assert!(!crate::net::part_path(&dest).exists());
        assert_eq!(retries, 1);
        // The second request asked only for the rest, not the whole file again.
        assert_eq!(*seen.lock().unwrap(), vec![0, 100_000]);

        // A `.part` that already holds the whole file (the app closed between
        // the last byte and the rename) is taken as it is.
        let dest2 = dir.join("whole.bin");
        std::fs::write(crate::net::part_path(&dest2), &body).unwrap();
        download_file(&url, &dest2, "Test model", &cancel, &mut |_| {}).unwrap();
        assert_eq!(std::fs::read(&dest2).unwrap(), body);

        // One that is longer than the file is stale: fetched again from zero.
        let dest3 = dir.join("stale.bin");
        std::fs::write(crate::net::part_path(&dest3), vec![7u8; body.len() + 10]).unwrap();
        download_file(&url, &dest3, "Test model", &cancel, &mut |_| {}).unwrap();
        assert_eq!(std::fs::read(&dest3).unwrap(), body);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancel_stops_a_download_and_keeps_what_it_has() {
        let dir = scratch("dl_cancel");
        let body = test_body(2_000_000);
        let (url, seen) = serve(body.clone(), 0, 0);
        let dest = dir.join("model.bin");
        let cancel = AtomicBool::new(false);

        // Cancelled before it starts: nothing is even asked for.
        cancel.store(true, Ordering::SeqCst);
        assert_eq!(download_file(&url, &dest, "Test model", &cancel, &mut |_| {}), Err(CANCELLED.to_string()));
        assert!(seen.lock().unwrap().is_empty());
        assert!(!dest.exists());

        // Cancelled part-way (from the first progress report): it stops there,
        // no retry, the file is not installed, and the `.part` stays for next time.
        cancel.store(false, Ordering::SeqCst);
        let res = download_file(&url, &dest, "Test model", &cancel, &mut |ev| {
            if matches!(ev, EngineEvent::Stage(_)) {
                cancel.store(true, Ordering::SeqCst);
            }
        });
        assert_eq!(res, Err(CANCELLED.to_string()));
        assert!(!dest.exists());
        assert_eq!(*seen.lock().unwrap(), vec![0]);
        let part = std::fs::metadata(crate::net::part_path(&dest)).unwrap().len();
        assert!(part > 0 && part < body.len() as u64, "{part}");

        // Setup run again picks it up from there and finishes the same file.
        cancel.store(false, Ordering::SeqCst);
        download_file(&url, &dest, "Test model", &cancel, &mut |_| {}).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), body);
        assert_eq!(*seen.lock().unwrap(), vec![0, part as usize]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
