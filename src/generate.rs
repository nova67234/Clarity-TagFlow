//! Flux text-to-image generation via a bundled ComfyUI backend — a sibling of the
//! Pixal3D view. "Setup Requirements" provisions a self-contained Python + CUDA
//! PyTorch + ComfyUI + ComfyUI-GGUF + the chosen Flux model under
//! `…/models/comfyui/`; the app then launches ComfyUI as a local server and
//! drives it over its HTTP API.
//!
//! STATUS: this turn ships the panel, the model picker, and the installer. The
//! ComfyUI server launch + the generation workflow/API are wired next.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use eframe::egui;
use egui::{Align, Color32, CornerRadius, Layout, Margin, RichText};

use crate::slider::PillSlider;
use crate::theme::*;

mod image_view;

const GREEN: Color32 = Color32::from_rgb(46, 160, 67);
const RED: Color32 = Color32::from_rgb(220, 70, 70);
/// Drag-and-drop import accent (the blue the prompt box turns when a file with
/// metadata is dragged over it).
const DROP_BLUE: Color32 = Color32::from_rgb(56, 132, 255);

/// The on-screen rect of the currently-visible generator prompt box, plus the
/// `ctx.input(time)` it was last published. The gallery's global drop handler
/// reads this to tell when a file was dropped onto the prompt (→ this view
/// imports it) rather than onto the gallery. Guarded by a freshness check so a
/// stale rect from a no-longer-visible Generate view is ignored.
static PROMPT_DROP_RECT: std::sync::Mutex<Option<(egui::Rect, f64)>> = std::sync::Mutex::new(None);

/// True when a *currently-visible* generator prompt box claims a file dropped at
/// `pos`, so the gallery shouldn't also add it as media. `pos` is `None` when the
/// platform didn't report the cursor position during the drag (common on
/// Windows, where winit emits no cursor-move events mid-drag) — then any fresh,
/// visible generator prompt claims the drop, since it was showing the highlight.
pub fn generator_claims_drop(ctx: &egui::Context, pos: Option<egui::Pos2>) -> bool {
    if let Ok(guard) = PROMPT_DROP_RECT.lock()
        && let Some((rect, t)) = *guard {
            // Only trust a rect published this frame or last (view is live).
            if (ctx.input(|i| i.time) - t).abs() < 0.5 {
                return pos.is_none_or(|p| rect.contains(p));
            }
        }
    false
}

/// ComfyUI download (master zip) and the GGUF custom-node.
const COMFYUI_ZIP: &str = "https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.zip";
const COMFYUI_GGUF_ZIP: &str = "https://github.com/city96/ComfyUI-GGUF/archive/refs/heads/main.zip";
const TORCH_INDEX: &str = "https://download.pytorch.org/whl/cu128";

/// LTX-Video 0.9.6 2B distilled checkpoint (Lightricks, ungated). Video output
/// uses ComfyUI's native SaveWEBM node, so no custom node is required.
const LTX_CKPT: &str =
    "https://huggingface.co/Lightricks/LTX-Video/resolve/main/ltxv-2b-0.9.6-distilled-04-25.safetensors?download=true";
/// LTX spatial latent upscaler — drives the two-stage (upscale + refine) pipeline
/// that makes the video sharp instead of soft/blurry. Loaded by
/// LatentUpscaleModelLoader from models/latent_upscale_models/.
const LTX_UPSCALER: &str =
    "https://huggingface.co/Lightricks/LTX-Video/resolve/main/ltxv-spatial-upscaler-0.9.7.safetensors?download=true";

/// LTX-2.3 22B distilled (quality option): the full fp8 checkpoint (bundles the
/// video+audio VAE), the Gemma-3 12B text encoder, and the 2.3 spatial upscaler.
/// All native ComfyUI — no custom nodes. ~40 GB total.
const LTX2_CKPT: &str =
    "https://huggingface.co/Lightricks/LTX-2.3-fp8/resolve/main/ltx-2.3-22b-distilled-fp8.safetensors?download=true";
const LTX2_GEMMA: &str =
    "https://huggingface.co/Comfy-Org/ltx-2/resolve/main/split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors?download=true";
const LTX2_UPSCALER: &str =
    "https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-spatial-upscaler-x2-1.1.safetensors?download=true";

/// MiniMax H3 (Hailuo 3, open weights; repackaged by Comfy-Org, ungated): a
/// 33B video model that writes its own stereo sound — voices, effects, music —
/// in the same pass. One model does text- and image-to-video
/// (`MiniMaxH3ImageToVideo` takes an optional first frame). The files are the
/// ones ComfyUI's own template uses: the pruned int8 transformer, the
/// Qwen3-VL 32B text encoder (nvfp4), the video and audio VAEs, and the
/// 8-step Lightning LoRA behind the Turbo variant. All native nodes — needs
/// ComfyUI 0.30+. ~43 GB together.
const H3_REPO: &str = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main";
const H3_UNET: &str = "minimax_h3_fl2va_pruned_int8_convrot.safetensors";
const H3_TE: &str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";
const H3_VAE: &str = "minimax_h3_video_vae_int8_convrot.safetensors";
const H3_AUDIO_VAE: &str = "minimax_h3_audio_vae_fp32.safetensors";
const H3_TURBO_LORA: &str = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors";
/// The first ComfyUI with MiniMax H3's nodes.
const H3_MIN_COMFY: (u32, u32) = (0, 30);
/// H3 always runs at 24 frames a second (its sound is made to that clock).
const H3_FPS: i32 = 24;
/// The largest picture the open weights were trained for: 1344×768.
const H3_MAX_PIXELS: i64 = 1344 * 768;

/// Wan 2.2 TI2V 5B (Alibaba, repackaged by Comfy-Org, ungated). A single model
/// that does BOTH text- and image-to-video — `Wan22ImageToVideoLatent` takes an
/// optional start image — so it slots straight into the t2v/i2v toggle. Ships its
/// own VAE; shares the umt5-xxl text encoder. All native ComfyUI nodes (~10 GB).
const WAN_TI2V_5B: &str =
    "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors?download=true";
const WAN_UMT5: &str =
    "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors?download=true";
const WAN_VAE: &str =
    "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors?download=true";
/// The Wan 2.1 VAE — used by custom installed Wan 2.2 *14B* models (the A14B
/// architecture shares Wan 2.1's 16-channel VAE, unlike the built-in 5B TI2V which
/// has its own higher-compression VAE). Fetched so 14B finetunes from the picker
/// can decode (~254 MB).
const WAN_VAE_21: &str =
    "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors?download=true";
/// Wan's recommended (Chinese) negative — the one shipped in the official
/// templates; it markedly improves motion stability and reduces artifacts. Shared
/// by both the 5B TI2V and 14B I2V workflows.
const WAN_NEG: &str = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";

/// Shared Flux text-encoders + VAE (all ungated).
const CLIP_L: &str =
    "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors?download=true";
const T5XXL_FP8: &str =
    "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors?download=true";
// The Flux VAE (ae.safetensors) — black-forest-labs' own repo is gated (401), so
// pull it from the public ComfyUI auto-installer asset mirror instead.
const FLUX_VAE: &str =
    "https://huggingface.co/UmeAiRT/ComfyUI-Auto-Installer-Assets/resolve/main/models/vae/ae.safetensors?download=true";

/// Z-Image Turbo files (Comfy-Org, ungated). The variant picks the text encoder.
const ZIMAGE_DIFFUSION: &str = "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/diffusion_models/z_image_turbo_bf16.safetensors?download=true";
const ZIMAGE_VAE: &str = "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors?download=true";

/// SDXL Base 1.0 checkpoint (stabilityai, ungated). One file bundles the UNet,
/// the dual CLIP text encoders, and the VAE — all native ComfyUI nodes (~6.9 GB).
const SDXL_CKPT: &str = "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors?download=true";

/// Anima Base v1.0 (CircleStone Labs / Comfy Org, built on NVIDIA Cosmos 2) — a
/// 2B anime text-to-image model. Three split files loaded with native ComfyUI
/// UNETLoader + CLIPLoader(stable_diffusion) + VAELoader nodes.
const ANIMA_UNET: &str = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors?download=true";
const ANIMA_TE: &str = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors?download=true";
const ANIMA_VAE: &str = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors?download=true";

/// Krea 2 Turbo (Krea / Comfy Org) — a 12B aesthetic-first dense DiT, 8-step
/// distilled. ComfyUI-optimised fp8 split files (UNet + Qwen3-VL 4B encoder +
/// the same Qwen-Image VAE Anima uses). Needs ComfyUI 0.26+ (CLIP type "krea2").
const KREA2_UNET: &str = "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/diffusion_models/krea2_turbo_fp8_scaled.safetensors?download=true";
const KREA2_TE: &str = "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors?download=true";
const KREA2_VAE: &str = "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/vae/qwen_image_vae.safetensors?download=true";

/// Which model family a Generate tab drives.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GenFamily {
    Flux,
    ZImage,
    /// LTX-Video: text/image-to-video generation (outputs an .mp4, not an image).
    Ltx,
    /// Wan 2.2: text/image-to-video generation (single 5B TI2V model; .webm out).
    Wan,
    /// MiniMax H3: text/image-to-video with its own sound (.mp4 out).
    MiniMax,
    /// SDXL: Stable Diffusion XL text-to-image (single checkpoint, native nodes).
    Sdxl,
    /// Anima: 2B anime text-to-image (Cosmos-2 DiT; UNet + Qwen3 encoder + VAE).
    Anima,
    /// Krea 2: 12B aesthetic-first text-to-image (dense DiT; UNet + Qwen3-VL
    /// encoder + Qwen-Image VAE). Turbo 8-step distilled checkpoint.
    Krea2,
}

impl GenFamily {
    fn title(self) -> &'static str {
        match self {
            GenFamily::Flux => "Flux",
            GenFamily::ZImage => "Z-Image",
            GenFamily::Ltx => "LTX Director",
            GenFamily::Wan => "Wan Director",
            GenFamily::MiniMax => "MiniMax Director",
            GenFamily::Sdxl => "SDXL",
            GenFamily::Anima => "Anima",
            GenFamily::Krea2 => "Krea 2",
        }
    }
    /// Per-family outputs sub-folder, so each tab keeps its own history.
    fn out_dir(self) -> &'static str {
        match self {
            GenFamily::Flux => "flux",
            GenFamily::ZImage => "zimage",
            GenFamily::Ltx => "ltx",
            GenFamily::Wan => "wan",
            GenFamily::MiniMax => "minimax",
            GenFamily::Sdxl => "sdxl",
            GenFamily::Anima => "anima",
            GenFamily::Krea2 => "krea2",
        }
    }
    fn default_model(self) -> GenModel {
        match self {
            GenFamily::Flux => GenModel::SchnellQ4,
            GenFamily::ZImage => GenModel::ZImageFast,
            GenFamily::Ltx => GenModel::LtxDistilled,
            GenFamily::Wan => GenModel::WanTi2v5bFast,
            GenFamily::MiniMax => GenModel::MiniMaxH3,
            GenFamily::Sdxl => GenModel::SdxlBase,
            GenFamily::Anima => GenModel::AnimaBase,
            GenFamily::Krea2 => GenModel::Krea2Turbo,
        }
    }
    /// This family produces video (an .mp4) rather than a still image — drives
    /// the video-only UI controls and the run loop's output handling.
    fn is_video(self) -> bool {
        matches!(self, GenFamily::Ltx | GenFamily::Wan | GenFamily::MiniMax)
    }
    /// The video families, in the order the header's dropdown lists them.
    const VIDEO: [GenFamily; 3] = [GenFamily::Ltx, GenFamily::Wan, GenFamily::MiniMax];
    /// The model samples without classifier-free guidance, so there's no
    /// Guidance slider to show (MiniMax H3's guider takes the prompt alone).
    fn has_guidance(self) -> bool {
        self != GenFamily::MiniMax
    }
    /// The model's frame rate is its own (MiniMax H3: 24, the clock its
    /// sound is made to), so there's no FPS slider.
    fn fixed_fps(self) -> Option<i32> {
        (self == GenFamily::MiniMax).then_some(H3_FPS)
    }
    /// This family loads a single swappable model file, so the picker can offer
    /// auto-detected installed models. SDXL swaps a full checkpoint (CheckpointLoaderSimple);
    /// Anima swaps the diffusion model (UNETLoader); LTX swaps the transformer
    /// checkpoint (CheckpointLoaderSimple) while keeping the shared t5xxl encoder +
    /// spatial upscaler — so a custom file is treated as an LTX-Video 0.9.x finetune
    /// and run through that pipeline. MiniMax H3 swaps the transformer (UNETLoader)
    /// for another build of it — the 16 GB w6a8, the fp8, a finetune — keeping the
    /// encoder and the VAEs. The other families use multi-file GGUF/UNet
    /// setups that can't be swapped wholesale.
    fn uses_checkpoint_picker(self) -> bool {
        matches!(
            self,
            GenFamily::Sdxl | GenFamily::Anima | GenFamily::Krea2 | GenFamily::Ltx | GenFamily::Wan | GenFamily::MiniMax
        )
    }
    /// The `models/` sub-dir holding this family's swappable model file — used to
    /// route the installed-model picker.
    fn model_subdir(self) -> &'static str {
        match self {
            GenFamily::Anima | GenFamily::Krea2 | GenFamily::Wan | GenFamily::MiniMax => "diffusion_models",
            _ => "checkpoints",
        }
    }
    /// The built-in (downloaded) checkpoint filenames for this family. They live in
    /// the scanned checkpoint dirs, so the installed-checkpoint picker skips them to
    /// avoid duplicating the named model entries listed above it. LTX has two (the
    /// 0.9.6 transformer and the LTX-2.3 fp8 bundle) — a custom file is anything else.
    fn builtin_ckpt_files(self) -> &'static [&'static str] {
        match self {
            GenFamily::Sdxl => &["sd_xl_base_1.0.safetensors"],
            GenFamily::Anima => &["anima-base-v1.0.safetensors"],
            GenFamily::Krea2 => &["krea2_turbo_fp8_scaled.safetensors"],
            GenFamily::Ltx => {
                &["ltxv-2b-0.9.6-distilled-04-25.safetensors", "ltx-2.3-22b-distilled-fp8.safetensors"]
            }
            GenFamily::Wan => &["wan2.2_ti2v_5B_fp16.safetensors"],
            GenFamily::MiniMax => &[H3_UNET],
            _ => &[],
        }
    }
}

/// A specific model variant offered in a family's picker.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum GenModel {
    // Flux (GGUF UNet)
    SchnellQ4,
    SchnellQ8,
    DevQ4,
    DevQ8,
    // Z-Image Turbo (bf16 diffusion; variant picks the text-encoder precision)
    ZImageFast,    // fp8 text encoder — lower VRAM
    ZImageQuality, // bf16 text encoder
    // LTX-Video 0.9.6 2B distilled (video; checkpoint + shared t5xxl encoder)
    LtxDistilled,
    // LTX-2.3 22B distilled fp8 (video+audio; Gemma-3 encoder, two-stage upscale)
    Ltx2Distilled,
    // Wan 2.2 TI2V 5B (video; one model does t2v+i2v). The two variants share the
    // same files and workflow — they differ only in the UNETLoader weight_dtype
    // (fp8 cast for lower VRAM vs. full fp16 for quality).
    WanTi2v5bFast,
    WanTi2v5bQuality,
    // MiniMax H3 (video + sound; one model does t2v+i2v). The two variants
    // share their files — Turbo adds the 8-step Lightning LoRA.
    MiniMaxH3,
    MiniMaxH3Turbo,
    // SDXL Base 1.0 (single checkpoint: UNet + dual CLIP + VAE).
    SdxlBase,
    // Anima Base v1.0 (UNet + Qwen3 0.6B encoder + Qwen-Image VAE).
    AnimaBase,
    // Krea 2 Turbo fp8 (UNet + Qwen3-VL 4B encoder + Qwen-Image VAE, 8-step).
    Krea2Turbo,
}

impl GenModel {
    fn family(self) -> GenFamily {
        match self {
            GenModel::ZImageFast | GenModel::ZImageQuality => GenFamily::ZImage,
            GenModel::LtxDistilled | GenModel::Ltx2Distilled => GenFamily::Ltx,
            GenModel::WanTi2v5bFast | GenModel::WanTi2v5bQuality => GenFamily::Wan,
            GenModel::MiniMaxH3 | GenModel::MiniMaxH3Turbo => GenFamily::MiniMax,
            GenModel::SdxlBase => GenFamily::Sdxl,
            GenModel::AnimaBase => GenFamily::Anima,
            GenModel::Krea2Turbo => GenFamily::Krea2,
            _ => GenFamily::Flux,
        }
    }

    fn all_for(family: GenFamily) -> &'static [GenModel] {
        match family {
            GenFamily::Flux => &[GenModel::SchnellQ4, GenModel::SchnellQ8, GenModel::DevQ4, GenModel::DevQ8],
            GenFamily::ZImage => &[GenModel::ZImageFast, GenModel::ZImageQuality],
            GenFamily::Ltx => &[GenModel::LtxDistilled, GenModel::Ltx2Distilled],
            GenFamily::Wan => &[GenModel::WanTi2v5bFast, GenModel::WanTi2v5bQuality],
            GenFamily::MiniMax => &[GenModel::MiniMaxH3, GenModel::MiniMaxH3Turbo],
            GenFamily::Sdxl => &[GenModel::SdxlBase],
            GenFamily::Anima => &[GenModel::AnimaBase],
            GenFamily::Krea2 => &[GenModel::Krea2Turbo],
        }
    }

    fn label(self) -> &'static str {
        match self {
            GenModel::SchnellQ4 => "Flux schnell · GGUF Q4 (8GB+, fast, free)",
            GenModel::SchnellQ8 => "Flux schnell · GGUF Q8 (12GB+, free)",
            GenModel::DevQ4 => "Flux dev · GGUF Q4 (8GB+, gated)",
            GenModel::DevQ8 => "Flux dev · GGUF Q8 (12GB+, gated)",
            GenModel::ZImageFast => "Z-Image Turbo · fp8 encoder (low VRAM)",
            GenModel::ZImageQuality => "Z-Image Turbo · bf16 encoder (quality)",
            GenModel::LtxDistilled => "LTX-Video 0.9.6 · 2B distilled (fast video)",
            GenModel::Ltx2Distilled => "LTX-2.3 · 22B distilled (quality video+audio, ~3min)",
            GenModel::WanTi2v5bFast => "Wan 2.2 · 5B TI2V · fp8 load (low VRAM)",
            GenModel::WanTi2v5bQuality => "Wan 2.2 · 5B TI2V · fp16 (quality)",
            GenModel::MiniMaxH3 => "MiniMax H3 · 33B (video+sound, quality, ~43 GB)",
            GenModel::MiniMaxH3Turbo => "MiniMax H3 · Turbo 8-step (video+sound, faster)",
            GenModel::SdxlBase => "SDXL Base 1.0 (~6.9 GB)",
            GenModel::AnimaBase => "Anima Base v1.0 (~5 GB)",
            GenModel::Krea2Turbo => "Krea 2 Turbo · 12B fp8 (16GB+, ~17 GB)",
        }
    }

    /// Wan: the UNETLoader `weight_dtype`. The "fast" variant casts the fp16
    /// checkpoint to fp8 at load time to fit smaller cards; "quality" keeps fp16.
    fn wan_weight_dtype(self) -> &'static str {
        match self {
            GenModel::WanTi2v5bFast => "fp8_e4m3fn",
            _ => "default",
        }
    }

    /// Flux: the UNet `.gguf` filename in `models/unet/`.
    fn unet_file(self) -> &'static str {
        match self {
            GenModel::SchnellQ4 => "flux1-schnell-Q4_K_S.gguf",
            GenModel::SchnellQ8 => "flux1-schnell-Q8_0.gguf",
            GenModel::DevQ4 => "flux1-dev-Q4_K_S.gguf",
            GenModel::DevQ8 => "flux1-dev-Q8_0.gguf",
            _ => "",
        }
    }

    fn unet_url(self) -> String {
        let (repo, file) = match self {
            GenModel::SchnellQ4 | GenModel::SchnellQ8 => ("city96/FLUX.1-schnell-gguf", self.unet_file()),
            _ => ("city96/FLUX.1-dev-gguf", self.unet_file()),
        };
        format!("https://huggingface.co/{repo}/resolve/main/{file}?download=true")
    }

    /// Z-Image: the Qwen text-encoder filename in `models/text_encoders/`.
    fn zimage_te_file(self) -> &'static str {
        match self {
            GenModel::ZImageFast => "qwen_3_4b_fp8_mixed.safetensors",
            GenModel::ZImageQuality => "qwen_3_4b.safetensors",
            _ => "",
        }
    }

    /// Flux dev variants are gated and need an HF token; everything else is public.
    fn gated(self) -> bool {
        matches!(self, GenModel::DevQ4 | GenModel::DevQ8)
    }

    fn default_steps(self) -> i32 {
        match self {
            GenModel::SchnellQ4 | GenModel::SchnellQ8 => 4,
            GenModel::DevQ4 | GenModel::DevQ8 => 20,
            GenModel::ZImageFast | GenModel::ZImageQuality => 8,
            // Distilled runs at 8, but ~20 steps with a little CFG + a negative
            // prompt gives noticeably more motion and detail (the 8-step path
            // tends toward near-static, low-contrast video).
            GenModel::LtxDistilled => 20,
            // LTX-2.3 uses a fixed two-stage manual-sigma schedule baked into its
            // workflow template; this value is unused by it.
            GenModel::Ltx2Distilled => 8,
            // Wan 2.2 5B: the official template runs 20 steps with uni_pc/simple.
            GenModel::WanTi2v5bFast | GenModel::WanTi2v5bQuality => 20,
            // MiniMax H3: the official template runs 20 steps (res_multistep /
            // simple), 8 with the Lightning LoRA.
            GenModel::MiniMaxH3 => 20,
            GenModel::MiniMaxH3Turbo => 8,
            // SDXL: 25-30 steps with a moderate CFG is the sweet spot.
            GenModel::SdxlBase => 28,
            // Anima: the official template runs 30 steps (er_sde / simple).
            GenModel::AnimaBase => 30,
            // Krea 2 Turbo is an 8-step distilled checkpoint (euler / simple).
            GenModel::Krea2Turbo => 8,
        }
    }

    /// Flux uses FluxGuidance (~3.5); Z-Image Turbo runs at low CFG (~1); LTX
    /// distilled looks best with a small amount of guidance (~2).
    fn default_cfg(self) -> f32 {
        match self.family() {
            GenFamily::Flux => 3.5,
            GenFamily::ZImage => 1.0,
            GenFamily::Ltx => 2.0,
            GenFamily::Wan => 5.0,
            // No classifier-free guidance (the value is unused).
            GenFamily::MiniMax => 1.0,
            GenFamily::Sdxl => 7.0,
            GenFamily::Anima => 4.0,
            // Distilled — runs without classifier-free guidance.
            GenFamily::Krea2 => 1.0,
        }
    }
}

enum RunnerMsg {
    Line(String),
    Status(String),
    Output(PathBuf),
    Done(bool),
    /// Update the "custom nodes added / being used" label beside the Prompt
    /// header (drag-and-drop import of a workflow's tools).
    Nodes(String),
}

/// A LoRA's or embedding's weight until it's moved (also its slider's notch).
const DEFAULT_STRENGTH: f32 = 1.0;
/// The Size slider's starting value and notch.
const DEFAULT_SIZE: i32 = 1024;
/// The FPS slider's starting value and notch.
const DEFAULT_FPS: i32 = 24;

/// One LoRA found in ComfyUI's `models/loras/` dir, with its selection + weight.
struct LoraEntry {
    file: String,
    selected: bool,
    strength: f32,
    /// Which model family this LoRA was trained for (sniffed from its header).
    base: LoraBase,
    /// The background sniff has resolved `base` (false = still pending, so the
    /// row shouldn't claim "base?" yet).
    sniffed: bool,
    /// The ℹ details block under this row is expanded.
    info_open: bool,
    /// Decoded metadata, read lazily the first time ℹ is clicked.
    info: Option<LoraInfo>,
    /// Civitai preview thumbnail (loaded from the on-disk cache when present).
    thumb: Option<egui::TextureHandle>,
    /// The cache says this file has no Civitai preview — stop checking.
    thumb_missing: bool,
    /// Animated preview frames (decoded from a cached GIF built out of a
    /// video-only Civitai preview) with per-frame delay in seconds; shown in
    /// place of `thumb` when present.
    anim: Option<AnimFrames>,
    /// The cached GIF failed to decode — stop asking [`ANIM_CACHE`].
    anim_missing: bool,
}

/// One full checkpoint found in ComfyUI's `models/checkpoints/` dir, with its
/// sniffed architecture so each tab only offers compatible files (like LoRAs).
struct CkptEntry {
    file: String,
    /// Architecture sniffed from the file header (reuses [`LoraBase`]'s families).
    base: LoraBase,
}

/// One textual-inversion embedding found in ComfyUI's `models/embeddings/` dir.
/// Like a LoRA it carries a multi-select state; the selected ones are injected as
/// `embedding:<name>` tokens into the workflow's positive or negative encoder at
/// generation time (never shown in the prompt box).
struct EmbeddingEntry {
    file: String,
    /// Architecture sniffed from the embedding's tensor shapes (reuses [`LoraBase`]).
    base: LoraBase,
    /// The background sniff has resolved `base` (false = still pending).
    sniffed: bool,
    /// Included in the next generation.
    selected: bool,
    /// Apply to the negative prompt instead of the positive one.
    negative: bool,
    /// Token weight — emitted as `(embedding:name:weight)` when not 1.0.
    strength: f32,
    /// Civitai preview thumbnail (loaded from the on-disk cache when present).
    thumb: Option<egui::TextureHandle>,
    /// The cache says this file has no Civitai preview — stop checking.
    thumb_missing: bool,
}

/// Human-readable metadata decoded from a LoRA's safetensors header.
#[derive(Clone, Default)]
struct LoraInfo {
    /// Most frequent training tags — the best stand-in for trigger words —
    /// plus any explicit trigger phrase the trainer stamped.
    triggers: Vec<String>,
    /// Labelled facts (base model, resolution, steps, trainer, notes, …).
    facts: Vec<(String, String)>,
}

/// Decode the `__metadata__` block of a LoRA into display-ready info.
fn read_lora_info(path: &Path) -> LoraInfo {
    let mut info = LoraInfo::default();
    let Some(meta) = read_safetensors_header(path)
        .and_then(|h| h.get("__metadata__").cloned())
        .and_then(|m| m.as_object().cloned())
    else {
        return info;
    };

    // Trigger words: an explicit trigger phrase first, then the training tags
    // aggregated across datasets, most-used first.
    for key in ["modelspec.trigger_phrase", "ss_trigger_phrase", "trigger_phrase", "trigger"] {
        if let Some(v) = meta.get(key).and_then(|v| v.as_str()) {
            let v = v.trim();
            if !v.is_empty() {
                info.triggers.push(v.to_string());
            }
        }
    }
    if let Some(tf) = meta.get("ss_tag_frequency").and_then(|v| v.as_str())
        && let Ok(j) = serde_json::from_str::<serde_json::Value>(tf) {
            let mut counts: Vec<(String, u64)> = Vec::new();
            for tags in j.as_object().map(|o| o.values()).into_iter().flatten() {
                for (tag, n) in tags.as_object().map(|o| o.iter()).into_iter().flatten() {
                    let tag = tag.trim();
                    if tag.is_empty() {
                        continue;
                    }
                    match counts.iter_mut().find(|(t, _)| t == tag) {
                        Some((_, c)) => *c += n.as_u64().unwrap_or(0),
                        None => counts.push((tag.to_string(), n.as_u64().unwrap_or(0))),
                    }
                }
            }
            counts.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
            for (t, _) in counts.into_iter().take(24) {
                if !info.triggers.contains(&t) {
                    info.triggers.push(t);
                }
            }
        }

    // Facts worth reading, in display order.
    let mut fact = |label: &str, key: &str| {
        if let Some(v) = meta.get(key).and_then(|v| v.as_str()) {
            let v = v.trim();
            if !v.is_empty() {
                info.facts.push((label.to_string(), v.to_string()));
            }
        }
    };
    fact("Name", "name");
    fact("Base model", "ss_base_model_version");
    fact("Architecture", "modelspec.architecture");
    fact("Resolution", "modelspec.resolution");
    fact("Network dim", "ss_network_dim");
    fact("Network alpha", "ss_network_alpha");
    fact("Steps", "ss_steps");
    fact("Epochs", "ss_num_epochs");
    fact("Training images", "ss_num_train_images");
    fact("Learning rate", "ss_learning_rate");
    fact("Trained", "modelspec.date");
    fact("Notes", "notes");
    // The trainer field is itself JSON: {"name": "ai-toolkit", "version": "…"}.
    if let Some(j) = meta
        .get("software")
        .and_then(|v| v.as_str())
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
    {
        let name = j.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if !name.is_empty() {
            let ver = j.get("version").and_then(|v| v.as_str()).unwrap_or("");
            info.facts.push(("Trained with".into(), format!("{name} {ver}").trim().to_string()));
        }
    }
    info
}

/// A LoRA's base model, sniffed from its safetensors header — so each tab's
/// picker only offers compatible files (a Z-Image LoRA on Flux produces noise).
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
enum LoraBase {
    Flux,
    ZImage,
    /// SDXL family (incl. Pony, Illustrious, NoobAI — all SDXL-based).
    Sdxl,
    /// Anima — a 2B anime model (CircleStone Labs / Comfy Org, built on NVIDIA
    /// Cosmos 2). Its own DiT architecture; not usable by the current tabs.
    Anima,
    /// Krea 2 (Krea / Comfy Org) — 12B dense DiT with w-prefixed joint-attention
    /// projections (blocks.N.attn.wq/wk/wv/wo); loaded via UNETLoader.
    Krea2,
    /// LTX-Video (Lightricks) — DiT video model loaded via CheckpointLoaderSimple.
    Ltx,
    /// Wan (Alibaba) — DiT video model (5B TI2V / 14B I2V), `model.diffusion_model.
    /// blocks.*` with cross/self-attention; loaded via UNETLoader.
    Wan,
    /// MiniMax H3 — told by its name ("minimax", "h3" in the file's metadata).
    MiniMax,
    /// Identified as some other architecture (SD 1.5, …).
    Other,
    /// No recognisable signals — offered in every tab, marked with a caveat.
    Unknown,
}

impl LoraBase {
    fn matches(self, family: GenFamily) -> bool {
        match self {
            LoraBase::Flux => family == GenFamily::Flux,
            LoraBase::ZImage => family == GenFamily::ZImage,
            LoraBase::Sdxl => family == GenFamily::Sdxl,
            LoraBase::Anima => family == GenFamily::Anima,
            LoraBase::Krea2 => family == GenFamily::Krea2,
            LoraBase::Ltx => family == GenFamily::Ltx,
            LoraBase::Wan => family == GenFamily::Wan,
            LoraBase::MiniMax => family == GenFamily::MiniMax,
            LoraBase::Other => false,
            LoraBase::Unknown => true,
        }
    }

    /// Short human label for the base-model family.
    fn label(self) -> &'static str {
        match self {
            LoraBase::Flux => "Flux",
            LoraBase::ZImage => "Z-Image",
            LoraBase::Sdxl => "SDXL",
            LoraBase::Anima => "Anima",
            LoraBase::Krea2 => "Krea 2",
            LoraBase::Ltx => "LTX",
            LoraBase::Wan => "Wan",
            LoraBase::MiniMax => "MiniMax",
            LoraBase::Other => "SD / other",
            LoraBase::Unknown => "Unknown",
        }
    }

    /// A status-dot colour identifying the base family at a glance (used to flag
    /// off-family LoRAs in the picker).
    fn dot_color(self) -> Color32 {
        match self {
            LoraBase::Flux => Color32::from_rgb(232, 160, 60),
            LoraBase::ZImage => Color32::from_rgb(70, 180, 160),
            LoraBase::Sdxl => Color32::from_rgb(90, 150, 230),
            LoraBase::Anima => Color32::from_rgb(220, 110, 180),
            LoraBase::Krea2 => Color32::from_rgb(235, 125, 95),
            LoraBase::Ltx => Color32::from_rgb(160, 200, 90),
            LoraBase::Wan => Color32::from_rgb(80, 190, 210),
            LoraBase::MiniMax => Color32::from_rgb(240, 95, 110),
            LoraBase::Other => Color32::from_rgb(150, 120, 220),
            LoraBase::Unknown => MUTED(),
        }
    }
}

/// Sniff a LoRA's base model from its safetensors JSON header. Civitai LoRAs
/// are trained with kohya / ai-toolkit, which stamp `ss_base_model_version`
/// (e.g. "zimage", "flux1", "sdxl_base_v1-0") and/or `modelspec.architecture`
/// (e.g. "zimageturbo/lora", "flux-1-dev/lora"); when both are missing, the
/// tensor names still fingerprint the architecture.
fn sniff_lora_base(path: &Path) -> LoraBase {
    let Some(header) = read_safetensors_header(path) else {
        return LoraBase::Unknown;
    };
    let Some(obj) = header.as_object() else {
        return LoraBase::Unknown;
    };
    classify_lora_header(obj)
}

/// The classification behind [`sniff_lora_base`], split out so tests can feed
/// it hand-built headers.
fn classify_lora_header(obj: &serde_json::Map<String, serde_json::Value>) -> LoraBase {
    // 1 — explicit training metadata.
    if let Some(meta) = obj.get("__metadata__").and_then(|m| m.as_object()) {
        // (`base_model`: what MiniMax H3's LoRAs are stamped with — "Comfy-Org/
        // MiniMax-H3 …", "MiniMaxAI/MiniMax-H3" — in place of kohya's keys.)
        for key in ["ss_base_model_version", "modelspec.architecture", "ss_sd_model_name", "base_model"] {
            if let Some(v) = meta.get(key).and_then(|v| v.as_str()) {
                let v = v.to_ascii_lowercase();
                if v.contains("zimage") || v.contains("z-image") || v.contains("z_image") {
                    return LoraBase::ZImage;
                }
                if v.contains("flux") {
                    return LoraBase::Flux;
                }
                if ["sdxl", "sd_xl", "pony", "illustrious", "noobai", "animagine"]
                    .iter()
                    .any(|s| v.contains(s))
                {
                    return LoraBase::Sdxl;
                }
                // Anima (CircleStone Labs / Comfy Org, built on NVIDIA Cosmos 2):
                // architecture "Anima/lora". Checked after the SDXL list so
                // "animagine" (SDXL) above isn't misread as Anima.
                if v.contains("anima") || v.contains("cosmos") {
                    return LoraBase::Anima;
                }
                // Krea 2 (Krea / Comfy Org): ai-toolkit stamps "krea2".
                if v.contains("krea") {
                    return LoraBase::Krea2;
                }
                // LTX-Video (Lightricks): "ltxv"/"ltx-video"/"ltx2".
                if v.contains("ltx") {
                    return LoraBase::Ltx;
                }
                // Wan (Alibaba): "wan2.1"/"wan2.2"/"wanvideo".
                if v.contains("wan2") || v.contains("wanvideo") || v.contains("wan-video") || v.contains("wan_video") {
                    return LoraBase::Wan;
                }
                // MiniMax H3 (Hailuo 3).
                if v.contains("minimax") || v.contains("hailuo") {
                    return LoraBase::MiniMax;
                }
                if ["stable-diffusion", "sd_v1", "sd_1", "sd15"]
                    .iter()
                    .any(|s| v.contains(s))
                {
                    return LoraBase::Other;
                }
            }
        }
    }

    // 2 — tensor-name fingerprints.
    let mut saw_flat_layers = false;
    // A plain "blocks" DiT stack with split self/cross attention is shared by
    // Wan and Anima (Cosmos 2); the feed-forward naming tells them apart (Wan:
    // ffn, Cosmos: mlp), and those keys may sort after the attention ones — so
    // collect flags and decide once the whole header has been seen.
    let (mut saw_blocks_attn, mut saw_blocks_ffn) = (false, false);
    for k in obj.keys() {
        if k == "__metadata__" {
            continue;
        }
        // Flux DiT block naming (kohya: lora_unet_double_blocks_…; diffusers:
        // transformer.single_transformer_blocks…; comfy: diffusion_model.double_blocks…).
        if k.contains("double_blocks") || k.contains("single_blocks") || k.contains("single_transformer_blocks") {
            return LoraBase::Flux;
        }
        // SD / SDXL UNet naming. Checked before the LTX pattern below — SDXL
        // UNet keys also contain "transformer_blocks" + "attn1".
        if k.contains("input_blocks") || k.contains("down_blocks") || k.contains("lora_te1") || k.contains("mid_block") {
            return LoraBase::Other;
        }
        // Krea 2, diffusers naming (the official krea/Krea-2-LoRA-* releases,
        // e.g. sunsetblur, ship metadata-free): a text_fusion module and gated
        // joint attention (attn.to_gate) — neither appears in any other family.
        if k.contains("text_fusion.") || (k.contains("transformer_blocks.") && k.contains(".attn.to_gate")) {
            return LoraBase::Krea2;
        }
        // LTX-Video: a top-level transformer_blocks stack with split self/cross
        // attention (attn1/attn2) — diffusers "transformer.", Comfy-converted
        // "diffusion_model.", kohya "lora_unet_" prefixes. SD3-style DiTs use
        // joint ".attn." and fall through.
        if (k.starts_with("transformer.transformer_blocks.")
            || k.starts_with("diffusion_model.transformer_blocks.")
            || k.starts_with("lora_unet_transformer_blocks_"))
            && (k.contains("attn1") || k.contains("attn2"))
        {
            return LoraBase::Ltx;
        }
        // Wan / Anima "blocks" stack, dotted (Comfy: diffusion_model.blocks.N.
        // cross_attn.k…) or underscored (kohya/musubi: lora_unet_blocks_0_
        // cross_attn_k…) — flagged, resolved after the loop.
        let dotted = k.starts_with("diffusion_model.blocks.") || k.starts_with("transformer.blocks.");
        let underscored = k.contains("lora_unet_blocks_");
        // Krea 2 (12B dense DiT): the same "blocks" stack but with joint attention
        // and w-prefixed projections (attn.wq/wk/wv/wo) — unique among the
        // families here (Wan/Anima use cross_attn/self_attn.q, others to_q).
        if (dotted || underscored)
            && [".attn.wq", ".attn.wk", ".attn.wv", ".attn.wo", "_attn_wq", "_attn_wk", "_attn_wv", "_attn_wo"]
                .iter()
                .any(|s| k.contains(s))
        {
            return LoraBase::Krea2;
        }
        // MiniMax H3: the "blocks" stack again, with joint attention through one
        // fused projection (blocks.N.attn.qkv_proj) — its alone among these
        // families. Keys as in the official Lightning LoRA.
        if (dotted || underscored) && (k.contains(".attn.qkv_proj") || k.contains("_attn_qkv_proj")) {
            return LoraBase::MiniMax;
        }
        if dotted || underscored {
            if k.contains("cross_attn") || k.contains("self_attn") {
                saw_blocks_attn = true;
            }
            if k.contains(".ffn.") || k.contains("_ffn_") {
                saw_blocks_ffn = true;
            }
        }
        // Z-Image (S3-DiT): a flat layer stack — diffusion_model.layers.N.attention…
        if k.starts_with("diffusion_model.layers.") || k.contains("lora_unet_layers_") {
            saw_flat_layers = true;
        }
    }
    if saw_blocks_attn {
        // Wan when the feed-forward is "ffn"; Anima (Cosmos 2, "mlp") otherwise.
        return if saw_blocks_ffn { LoraBase::Wan } else { LoraBase::Anima };
    }
    if saw_flat_layers {
        LoraBase::ZImage
    } else {
        LoraBase::Unknown
    }
}

/// Sniff a *full checkpoint's* architecture from its safetensors header — used to
/// filter the model picker to compatible files (an SD 1.5 checkpoint on the SDXL
/// tab produces garbage). The signals differ from LoRAs: full checkpoints carry
/// the whole UNet + text-encoder(s), so the text-encoder layout is the giveaway —
/// SDXL is the only family with a *dual* encoder (`conditioner.embedders.1`).
fn sniff_checkpoint_base(path: &Path) -> LoraBase {
    // Non-safetensors checkpoints (.ckpt pickles) can't be header-sniffed.
    let Some(header) = read_safetensors_header(path) else {
        return LoraBase::Unknown;
    };
    let Some(obj) = header.as_object() else {
        return LoraBase::Unknown;
    };
    let base = classify_checkpoint_header(obj);
    // MiniMax H3 comes as two transformers with the same tensors: FL2VA (text
    // and first/last frame, the one this app's graph drives) and Ref2VA
    // (reference pictures, another node). Only the file's name tells them
    // apart, so a Ref2VA build isn't offered as one that works here.
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    if base == LoraBase::MiniMax && name.contains("ref2v") {
        return LoraBase::Other;
    }
    base
}

/// The classification behind [`sniff_checkpoint_base`], from the header alone.
fn classify_checkpoint_header(obj: &serde_json::Map<String, serde_json::Value>) -> LoraBase {

    // 1 — explicit modelspec metadata, when the trainer stamped it.
    if let Some(meta) = obj.get("__metadata__").and_then(|m| m.as_object()) {
        for key in ["modelspec.architecture", "ss_base_model_version", "modelspec.title"] {
            if let Some(v) = meta.get(key).and_then(|v| v.as_str()) {
                let v = v.to_ascii_lowercase();
                if v.contains("flux") {
                    return LoraBase::Flux;
                }
                if v.contains("zimage") || v.contains("z-image") || v.contains("z_image") {
                    return LoraBase::ZImage;
                }
                if ["sdxl", "sd_xl", "stable-diffusion-xl", "pony", "illustrious", "noobai", "animagine"]
                    .iter()
                    .any(|s| v.contains(s))
                {
                    return LoraBase::Sdxl;
                }
                // Anima (Cosmos-2). After the SDXL list so "animagine" isn't caught.
                if v.contains("anima") || v.contains("cosmos") {
                    return LoraBase::Anima;
                }
                // Krea 2 (Krea / Comfy Org): "krea2".
                if v.contains("krea") {
                    return LoraBase::Krea2;
                }
                // LTX-Video (Lightricks). Stamped finetunes carry "ltxv"/"ltx-video".
                if v.contains("ltxv") || v.contains("ltx-video") || v.contains("ltx_video") {
                    return LoraBase::Ltx;
                }
                // Wan (Alibaba): "wan2.1"/"wan2.2"/"wanvideo".
                if v.contains("wan2") || v.contains("wanvideo") || v.contains("wan-video") || v.contains("wan_video") {
                    return LoraBase::Wan;
                }
                // MiniMax H3 (Hailuo 3).
                if v.contains("minimax") || v.contains("hailuo") {
                    return LoraBase::MiniMax;
                }
            }
        }
    }

    // 2 — tensor-name fingerprints.
    let mut saw_cond_stage = false; // SD 1.x / 2.x single encoder
    for k in obj.keys() {
        if k == "__metadata__" {
            continue;
        }
        // Flux full checkpoint: DiT double/single blocks in the diffusion model.
        if k.contains("double_blocks") || k.contains("single_blocks") {
            return LoraBase::Flux;
        }
        // Z-Image (S3-DiT): flat layer stack.
        if k.starts_with("model.diffusion_model.layers.") || k.starts_with("diffusion_model.layers.") {
            return LoraBase::ZImage;
        }
        // LTX-Video (PixArt-derived DiT): the patchify projection is unique to it
        // among the families offered here. Catches finetunes that lack metadata.
        if k.contains("patchify_proj") {
            return LoraBase::Ltx;
        }
        // Krea 2 (12B dense DiT): w-prefixed joint-attention projections
        // (blocks.N.attn.wq/wk/wv/wo), or the text_fusion module in diffusers
        // naming — unique to it among the families here.
        if k.contains(".attn.wq") || k.contains(".attn.wk") || k.contains("text_fusion.") {
            return LoraBase::Krea2;
        }
        // MiniMax H3: joint attention through one fused projection
        // (blocks.N.attn.qkv_proj) — in every build of it, quantized or not
        // (the official files carry no metadata).
        if k.contains(".attn.qkv_proj.") {
            return LoraBase::MiniMax;
        }
        // Wan (Alibaba) DiT: transformer blocks with cross-attention to the umt5
        // text embeddings, e.g. model.diffusion_model.blocks.0.cross_attn.k.weight.
        // (The built-in 5B base shares this shape but is filtered out of the picker
        // by builtin_ckpt_files, so classifying it as Wan is harmless.)
        if k.starts_with("model.diffusion_model.blocks.") && k.contains(".cross_attn.") {
            return LoraBase::Wan;
        }
        // SDXL: the second text encoder (OpenCLIP bigG) — unique to SDXL.
        if k.starts_with("conditioner.embedders.1") {
            return LoraBase::Sdxl;
        }
        // SD 1.x/2.x single encoder naming.
        if k.starts_with("cond_stage_model.") || k.starts_with("conditioner.embedders.0") {
            saw_cond_stage = true;
        }
    }
    if saw_cond_stage {
        // A UNet checkpoint with a single CLIP encoder — SD 1.5 / 2.x family.
        LoraBase::Other
    } else {
        LoraBase::Unknown
    }
}

/// The `models/` sub-dirs scanned for full checkpoints. Users (reasonably) drop
/// SDXL models into whichever folder they think of as "models", so we look in
/// all three — and register the same set with ComfyUI (see [`ensure_checkpoint_paths`])
/// so `CheckpointLoaderSimple` can actually load them wherever they landed.
const CKPT_DIRS: [&str; 3] = ["checkpoints", "diffusion_models", "unet"];

#[cfg(test)]
thread_local! {
    /// What [`scan_checkpoints`] finds, in a test.
    static CHECKPOINTS_FOR_TEST: std::cell::RefCell<Option<Vec<(String, PathBuf)>>> = const { std::cell::RefCell::new(None) };
}

/// Full `.safetensors` / `.ckpt` checkpoints across all [`CKPT_DIRS`], as
/// (filename, full path), de-duplicated by filename (first folder wins) and sorted.
fn scan_checkpoints() -> Vec<(String, PathBuf)> {
    #[cfg(test)]
    if let Some(found) = CHECKPOINTS_FOR_TEST.with_borrow(|found| found.clone()) {
        return found;
    }
    let models = comfy_base().join("ComfyUI").join("models");
    let mut seen = std::collections::HashSet::new();
    let mut v: Vec<(String, PathBuf)> = Vec::new();
    for sub in CKPT_DIRS {
        let entries = std::fs::read_dir(models.join(sub))
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("safetensors") || x.eq_ignore_ascii_case("ckpt"))
            });
        for p in entries {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()).map(String::from)
                && seen.insert(name.clone()) {
                    v.push((name, p));
                }
        }
    }
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

/// Re-scan the checkpoint dirs, sniffing the architecture of new files (cheap
/// header read) and keeping cached results for known ones. Drops the current
/// custom-checkpoint selection if that file has gone away.
fn refresh_checkpoints(state: &mut GenerateState) {
    if let Some(cat) = &state.remote_catalog {
        state.checkpoints = cat.checkpoints.iter().map(|(f, b)| CkptEntry { file: f.clone(), base: *b }).collect();
    } else {
        state.checkpoints = scan_checkpoints()
            .into_iter()
            .map(|(f, path)| {
                let prev = state.checkpoints.iter().find(|c| c.file == f);
                CkptEntry {
                    base: prev.map(|c| c.base).unwrap_or_else(|| sniff_checkpoint_base(&path)),
                    file: f,
                }
            })
            .collect();
    }
    if let Some(sel) = &state.checkpoint
        && !state.checkpoints.iter().any(|c| &c.file == sel) {
            state.checkpoint = None;
        }
}

/// Make both ComfyUI loaders find a model wherever it landed: cross-register all
/// [`CKPT_DIRS`] under BOTH the `checkpoints` key (SDXL's CheckpointLoaderSimple)
/// and the `diffusion_models` key (Anima's UNETLoader), via an `extra_model_paths
/// .yaml` next to `main.py`. Returns `true` if the file was created or changed —
/// the caller restarts the server so the new folders take effect (ComfyUI reads
/// paths only at startup).
fn ensure_checkpoint_paths(comfy: &Path) -> bool {
    let rel_dirs: String = CKPT_DIRS.iter().map(|d| format!("    models/{d}\n")).collect();
    let base = comfy.to_string_lossy().replace('\\', "/");
    let yaml = format!(
        "# Auto-written by Clarity TagFlow — lets the checkpoint (SDXL) and\n\
         # diffusion-model (Anima) loaders find models in any of these folders.\n\
         clarity_tagflow:\n  base_path: {base}\n  checkpoints: |\n{rel_dirs}  diffusion_models: |\n{rel_dirs}"
    );
    let path = comfy.join("extra_model_paths.yaml");
    if std::fs::read_to_string(&path).ok().as_deref() == Some(yaml.as_str()) {
        return false; // already current
    }
    std::fs::write(&path, &yaml).is_ok()
}

/// Sniff a textual-inversion embedding's architecture from its tensor shapes.
/// SDXL embeddings carry a 1280-dim vector (the OpenCLIP-bigG encoder) — often
/// alongside a 768-dim one; SD 1.5 embeddings are 768-dim only. `.pt`/`.bin`
/// pickles can't be header-read, so they come back Unknown (still offered).
fn sniff_embedding_base(path: &Path) -> LoraBase {
    let Some(header) = read_safetensors_header(path) else {
        return LoraBase::Unknown;
    };
    let Some(obj) = header.as_object() else {
        return LoraBase::Unknown;
    };
    let mut saw_768 = false;
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        if let Some(shape) = v.get("shape").and_then(|s| s.as_array()) {
            for dim in shape {
                match dim.as_i64() {
                    Some(1280) | Some(2560) => return LoraBase::Sdxl, // bigG (SDXL)
                    Some(4096) => return LoraBase::Flux,              // T5-XXL (Flux)
                    Some(768) | Some(1024) => saw_768 = true,        // CLIP-L / SD 2.x
                    _ => {}
                }
            }
        }
    }
    if saw_768 {
        LoraBase::Other
    } else {
        LoraBase::Unknown
    }
}

/// Textual-inversion embeddings in ComfyUI's `models/embeddings/` dir, as
/// (filename, full path), alphabetical. Accepts `.safetensors`, `.pt`, `.bin`.
fn scan_embeddings() -> Vec<(String, PathBuf)> {
    let dir = comfy_base().join("ComfyUI").join("models").join("embeddings");
    let mut v: Vec<(String, PathBuf)> = std::fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|x| {
                x.eq_ignore_ascii_case("safetensors")
                    || x.eq_ignore_ascii_case("pt")
                    || x.eq_ignore_ascii_case("bin")
            })
        })
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(|n| (n.to_string(), p.clone())))
        .collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

/// Re-scan the embeddings dir, keeping cached results (incl. selection/weight/
/// thumbnail) for known files. New files get their architecture sniffed on a
/// worker thread (like LoRAs) so opening the picker never blocks the UI. Kicks
/// off the background Civitai-thumbnail fetch for any file without a preview.
fn refresh_embeddings(state: &mut GenerateState, ctx: &egui::Context) {
    if let Some(cat) = state.remote_catalog.clone() {
        state.embeddings = cat
            .embeddings
            .iter()
            .map(|(f, base)| {
                let prev = state.embeddings.iter().find(|e| e.file == *f);
                EmbeddingEntry {
                    base: *base,
                    sniffed: true,
                    selected: prev.map(|e| e.selected).unwrap_or(false),
                    negative: prev.map(|e| e.negative).unwrap_or(false),
                    strength: prev.map(|e| e.strength).unwrap_or(DEFAULT_STRENGTH),
                    thumb: prev.and_then(|e| e.thumb.clone()),
                    thumb_missing: prev.map(|e| e.thumb_missing).unwrap_or(false),
                    file: f.clone(),
                }
            })
            .collect();
        spawn_remote_thumbs(true, state.embeddings.iter().map(|e| e.file.clone()).collect(), ctx.clone());
        return;
    }
    let mut to_sniff: Vec<PathBuf> = Vec::new();
    {
        let cache = SNIFF_CACHE.lock().unwrap();
        state.embeddings = scan_embeddings()
            .into_iter()
            .map(|(f, path)| {
                let prev = state.embeddings.iter().find(|e| e.file == f);
                let (base, sniffed) = match prev {
                    Some(p) if p.sniffed => (p.base, true),
                    _ => match cache.get(&path) {
                        Some(b) => (*b, true),
                        None => {
                            to_sniff.push(path);
                            (LoraBase::Unknown, false)
                        }
                    },
                };
                EmbeddingEntry {
                    base,
                    sniffed,
                    selected: prev.map(|e| e.selected).unwrap_or(false),
                    negative: prev.map(|e| e.negative).unwrap_or(false),
                    strength: prev.map(|e| e.strength).unwrap_or(DEFAULT_STRENGTH),
                    thumb: prev.and_then(|e| e.thumb.clone()),
                    thumb_missing: prev.map(|e| e.thumb_missing).unwrap_or(false),
                    file: f,
                }
            })
            .collect();
    }
    spawn_base_sniff(to_sniff, sniff_embedding_base, ctx.clone());
    spawn_embedding_thumb_fetch(state.embeddings.iter().map(|e| e.file.clone()).collect(), ctx.clone(), false);
}

/// The filename with any embedding extension stripped — the cache key + the name
/// shown in the picker.
fn embed_stem(file: &str) -> &str {
    file.trim_end_matches(".safetensors").trim_end_matches(".pt").trim_end_matches(".bin")
}

/// Where downloaded embedding preview thumbnails live: `<stem>.img` is the raw
/// JPEG; `<stem>.none` remembers "this hash isn't on Civitai".
fn embedding_thumbs_dir() -> PathBuf {
    match picker_host() {
        Some((_, cache)) => cache.join("embedding_thumbs"),
        None => local_embedding_thumbs_dir(),
    }
}

/// This PC's own embedding thumbnail cache.
fn local_embedding_thumbs_dir() -> PathBuf {
    comfy_base().join("embedding_thumbs")
}

/// Set when the embeddings picker closes; the thumb worker checks it between files.
static EMBED_THUMB_CANCEL: AtomicBool = AtomicBool::new(false);
/// True while the embedding thumbnail worker is running (drives the spinner).
static EMBED_THUMB_RUNNING: AtomicBool = AtomicBool::new(false);

/// Stop the background embedding-thumbnail fetch (called when the picker closes).
fn cancel_embedding_thumb_fetch() {
    EMBED_THUMB_CANCEL.store(true, Ordering::SeqCst);
}

/// Whether the embedding preview fetch is currently running.
fn embeddings_fetching() -> bool {
    EMBED_THUMB_RUNNING.load(Ordering::SeqCst)
}

/// A LoRA / embedding file, as `(path, size, modified)` — changes when the
/// file does.
type FileKey = (PathBuf, u64, Option<std::time::SystemTime>);

/// SHA-256s of LoRA / embedding files hashed this session, by [`FileKey`]: a
/// thumbnail pass that stopped (offline, the picker closed) or a lookup that
/// failed doesn't re-hash the file (100-300 MB for a LoRA) on the next open.
static SHA_CACHE: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<FileKey, String>>> =
    std::sync::LazyLock::new(Default::default);

/// `path`'s SHA-256, from [`SHA_CACHE`] when the file hasn't changed since.
/// `None` when it can't be read right now (locked, still being copied).
fn cached_sha256(path: &std::path::Path) -> Option<String> {
    cached_sha256_with(path, |_| {})
}

/// [`cached_sha256`], telling `read` how far through the file it is (0 to 1)
/// as it reads it. (Not at all when the hash was kept.)
fn cached_sha256_with(path: &std::path::Path, mut read: impl FnMut(f32)) -> Option<String> {
    let m = std::fs::metadata(path).ok()?;
    let key: FileKey = (path.to_path_buf(), m.len(), m.modified().ok());
    if let Some(sha) = SHA_CACHE.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Some(sha.clone());
    }
    let len = m.len().max(1) as f32;
    let sha = crate::scan::sha256_file_with(path, |done| read(done as f32 / len))?;
    SHA_CACHE.lock().unwrap_or_else(|e| e.into_inner()).insert(key, sha.clone());
    Some(sha)
}

/// After this many lookups in a row failed on their own (`PreviewFail::Item`),
/// a thumbnail pass stops: Civitai's image server is likely failing them all.
const MAX_ITEM_FAILURES_IN_A_ROW: u32 = 3;

/// Background pass fetching Civitai preview thumbnails for embeddings without one:
/// SHA-256 of the file → Civitai's by-hash endpoint → first still preview, saved
/// to the thumbs cache. Single-flight; repaints as each thumb lands. Embeddings
/// are tiny so hashing is near-instant. Runs only while the picker is open.
/// `force` re-attempts files previously marked "not on Civitai".
fn spawn_embedding_thumb_fetch(files: Vec<String>, ctx: egui::Context, force: bool) {
    EMBED_THUMB_CANCEL.store(false, Ordering::SeqCst);
    let tdir = embedding_thumbs_dir();
    let todo: Vec<String> = files
        .into_iter()
        .filter(|f| {
            let stem = embed_stem(f);
            let have_img = tdir.join(format!("{stem}.img")).exists();
            let have_none = tdir.join(format!("{stem}.none")).exists();
            !have_img && (force || !have_none)
        })
        .collect();
    if todo.is_empty() || EMBED_THUMB_RUNNING.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(move || {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                EMBED_THUMB_RUNNING.store(false, Ordering::SeqCst);
            }
        }
        let _reset = Reset;

        let dir = comfy_base().join("ComfyUI").join("models").join("embeddings");
        let _ = std::fs::create_dir_all(&tdir);
        let mut failed_in_a_row = 0;
        for f in todo {
            if EMBED_THUMB_CANCEL.load(Ordering::SeqCst) {
                break; // picker closed — finish later, when it reopens
            }
            let stem = embed_stem(&f);
            // Unreadable right now (locked, still being copied) — try next open.
            let Some(sha) = cached_sha256(&dir.join(&f)) else { continue };
            // Embeddings keep still thumbnails only (the still is a video's
            // poster frame when a model ships video-only previews).
            match crate::civitai::preview_media_by_hash(&sha) {
                Ok(Some((still, _))) => {
                    let _ = std::fs::write(tdir.join(format!("{stem}.img")), still);
                    failed_in_a_row = 0;
                }
                // Civitai's own answer: not there / no preview — remember it.
                Ok(None) => {
                    let _ = std::fs::write(tdir.join(format!("{stem}.none")), b"");
                    failed_in_a_row = 0;
                }
                // No verdict: cache nothing, so the next open retries (without
                // re-hashing). Civitai unavailable — stop, the rest would fail
                // the same way. Just this one failed — go on with the rest
                // (stopping here kept every file after it from ever getting a
                // thumbnail), unless several in a row did.
                Err(crate::civitai::PreviewFail::Offline) => break,
                Err(crate::civitai::PreviewFail::Item) => {
                    failed_in_a_row += 1;
                    if failed_in_a_row >= MAX_ITEM_FAILURES_IN_A_ROW {
                        break;
                    }
                }
            }
            ctx.request_repaint();
        }
    });
}

/// The prompt token for a textual inversion (extension stripped): bare
/// `embedding:<name>` at weight 1.0, or the weighted form `(embedding:<name>:w)`
/// otherwise — ComfyUI's emphasis syntax.
fn embedding_token(file: &str, strength: f32) -> String {
    let stem = file
        .trim_end_matches(".safetensors")
        .trim_end_matches(".pt")
        .trim_end_matches(".bin");
    if (strength - 1.0).abs() < 0.001 {
        format!("embedding:{stem}")
    } else {
        format!("(embedding:{stem}:{strength:.2})")
    }
}

/// The space-joined `embedding:<name>` tokens for the selected embeddings of the
/// requested polarity (`negative`) — what gets appended to that polarity's
/// encoder text at generation time. Not filtered by family: the family filter
/// only decides which rows the picker lists, and its "Show for other models"
/// rows exist so a known-mislabelled embedding can be picked and used.
fn embed_tokens(state: &GenerateState, negative: bool) -> String {
    state
        .embeddings
        .iter()
        .filter(|e| e.selected && e.negative == negative)
        .map(|e| embedding_token(&e.file, e.strength))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Append embedding tokens to a prompt-encode text (positive or negative), so the
/// embeddings affect generation without ever appearing in the user's prompt box.
fn with_embeds(base: &str, tokens: &str) -> String {
    match (base.is_empty(), tokens.is_empty()) {
        (_, true) => base.to_string(),
        (true, false) => tokens.to_string(),
        (false, false) => format!("{base} {tokens}"),
    }
}

/// Build a negative encoder's text: the user's negative prompt first (if any),
/// then the family's built-in quality negative `default_neg`, then any negative
/// embeddings. Mirrors how the positive prompt is built with [`with_embeds`].
fn neg_with(job: &GenJob, default_neg: &str) -> String {
    let user = job.negative.trim();
    let base = match (user.is_empty(), default_neg.is_empty()) {
        (true, _) => default_neg.to_string(),
        (false, true) => user.to_string(),
        (false, false) => format!("{user}, {default_neg}"),
    };
    with_embeds(&base, &job.neg_embeds)
}

/// Kill the running ComfyUI server (if any) and wait until it stops responding,
/// so a fresh start picks up changed config. Used after [`ensure_checkpoint_paths`].
fn stop_server() {
    if let Ok(mut lock) = SERVER.lock()
        && let Some(mut child) = lock.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    for _ in 0..30 {
        if !ping() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}

#[cfg(test)]
mod lora_sniff_tests {
    use super::*;

    /// Write a minimal fake .safetensors (header only) and return its path.
    pub(super) fn fake_safetensors(name: &str, header: serde_json::Value) -> PathBuf {
        let path = std::env::temp_dir().join(format!("ctf_lora_test_{name}.safetensors"));
        let json = serde_json::to_vec(&header).unwrap();
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&json);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn metadata_wins() {
        let p = fake_safetensors(
            "zit_meta",
            serde_json::json!({"__metadata__": {"ss_base_model_version": "zimage"}}),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::ZImage));
        let p = fake_safetensors(
            "flux_meta",
            serde_json::json!({"__metadata__": {"modelspec.architecture": "flux-1-dev/lora"}}),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Flux));
        let p = fake_safetensors(
            "sdxl_meta",
            serde_json::json!({"__metadata__": {"ss_base_model_version": "sdxl_base_v1-0"}}),
        );
        // SDXL LoRAs classify as their own family now that there's an SDXL tab to
        // offer them on (they predate it — this used to fall through to Other).
        assert!(matches!(sniff_lora_base(&p), LoraBase::Sdxl));
    }

    #[test]
    fn tensor_names_as_fallback() {
        let p = fake_safetensors(
            "flux_tensors",
            serde_json::json!({"lora_unet_double_blocks_0_img_attn_proj.lora_down.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}}),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Flux));
        let p = fake_safetensors(
            "zit_tensors",
            serde_json::json!({"diffusion_model.layers.0.attention.to_k.lora_A.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}}),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::ZImage));
        let p = fake_safetensors(
            "sd_tensors",
            serde_json::json!({"lora_unet_down_blocks_0_attentions_0.lora_down.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}}),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Other));
    }

    #[test]
    fn unreadable_or_signal_free_is_unknown() {
        let p = fake_safetensors("bare", serde_json::json!({"some.unrecognised.tensor": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}}));
        assert!(matches!(sniff_lora_base(&p), LoraBase::Unknown));
        assert!(matches!(sniff_lora_base(Path::new("Z:/does/not/exist.safetensors")), LoraBase::Unknown));
    }

    /// Krea 2 LoRAs — ai-toolkit stamps `ss_base_model_version: "krea2"`, and
    /// its LoKr files carry blocks.N.attn.wq-style keys (both taken verbatim
    /// from a real aesthetic_photo-v1_krea2.safetensors).
    #[test]
    fn fingerprints_krea2() {
        let p = fake_safetensors(
            "krea2_meta",
            serde_json::json!({"__metadata__": {"ss_base_model_version": "krea2"}}),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Krea2));
        let p = fake_safetensors(
            "krea2_lokr",
            serde_json::json!({"diffusion_model.blocks.0.attn.wq.lokr_w1": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}}),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Krea2));
        // Diffusers naming (official krea/Krea-2-LoRA-sunsetblur, metadata-free):
        // gated joint attention + text_fusion, keys verbatim from the real file.
        let p = fake_safetensors(
            "krea2_diffusers",
            serde_json::json!({
                "transformer.transformer_blocks.0.attn.to_gate.lora_A.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 0]},
                "transformer.text_fusion.layerwise_blocks.0.attn.to_q.lora_A.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 0]}
            }),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Krea2));
        // Wan's blocks stack (cross_attn.k, no w-prefix) must NOT read as Krea 2.
        let p = fake_safetensors(
            "krea2_not_wan",
            serde_json::json!({
                "diffusion_model.blocks.0.cross_attn.k.lora_down.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]},
                "diffusion_model.blocks.0.ffn.0.lora_down.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}
            }),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Wan));
    }

    /// LTX-Video LoRAs — key shapes taken verbatim from real files: the
    /// official Lightricks Cakeify LoRA (diffusers "transformer." prefix) and
    /// a Comfy-converted 13b community LoRA ("diffusion_model." prefix); both
    /// ship without any `__metadata__`, so only the tensor names identify them.
    #[test]
    fn fingerprints_ltx_tensor_names() {
        let p = fake_safetensors(
            "ltx_diffusers",
            serde_json::json!({"transformer.transformer_blocks.0.attn1.to_k.lora_A.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}}),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Ltx));
        let p = fake_safetensors(
            "ltx_comfy",
            serde_json::json!({"diffusion_model.transformer_blocks.0.attn2.to_out.0.lora_B.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}}),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Ltx));
        let p = fake_safetensors(
            "ltx_meta",
            serde_json::json!({"__metadata__": {"modelspec.architecture": "ltxv-13b/lora"}}),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Ltx));
    }

    /// SDXL UNet keys also contain "transformer_blocks" + "attn1" — they must
    /// keep classifying as SD-family, never LTX.
    #[test]
    fn sdxl_unet_keys_are_not_ltx() {
        let p = fake_safetensors(
            "sdxl_unet",
            serde_json::json!({"lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_k.lora_down.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}}),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Other));
    }

    /// Wan vs Anima: both are a plain "blocks" DiT stack with self/cross
    /// attention; the feed-forward naming (Wan: ffn, Cosmos: mlp) splits them.
    /// Wan keys taken verbatim from a real lightx2v Wan 2.2 distill LoRA
    /// (no `__metadata__` either).
    #[test]
    fn fingerprints_wan_and_anima_blocks() {
        let p = fake_safetensors(
            "wan_comfy",
            serde_json::json!({
                "diffusion_model.blocks.0.cross_attn.k.lora_down.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]},
                "diffusion_model.blocks.0.ffn.0.lora_down.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}
            }),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Wan));
        let p = fake_safetensors(
            "wan_musubi",
            serde_json::json!({
                "lora_unet_blocks_0_cross_attn_k.lora_down.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]},
                "lora_unet_blocks_0_ffn_0.lora_down.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}
            }),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Wan));
        let p = fake_safetensors(
            "anima_kohya",
            serde_json::json!({
                "lora_unet_blocks_0_cross_attn_k_proj.lora_down.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]},
                "lora_unet_blocks_0_mlp_layer1.lora_down.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}
            }),
        );
        assert!(matches!(sniff_lora_base(&p), LoraBase::Anima));
    }
}

/// The JSON header of a `.safetensors` file: an 8-byte little-endian length,
/// then that many bytes of JSON (tensor table + optional `__metadata__`).
fn read_safetensors_header(path: &Path) -> Option<serde_json::Value> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut len8 = [0u8; 8];
    f.read_exact(&mut len8).ok()?;
    let len = u64::from_le_bytes(len8);
    if len == 0 || len > 16 * 1024 * 1024 {
        return None; // corrupt or absurd header — not a real safetensors file
    }
    let mut buf = vec![0u8; len as usize];
    f.read_exact(&mut buf).ok()?;
    serde_json::from_slice(&buf).ok()
}

/// UI + runtime state for a Generate view. Lives on `RightPanelState` (one per
/// family — Flux and Z-Image each get their own).
pub struct GenerateState {
    family: GenFamily,
    model: GenModel,
    prompt: String,
    /// User's negative prompt (what to avoid). Edited in a popup opened from the
    /// "+" menu; combined with each family's built-in quality negative + any
    /// negative embeddings at generation. Empty = just the built-in negative.
    negative: String,
    /// The negative-prompt editor popup is open.
    show_negative_popup: bool,
    steps: i32,
    cfg: f32,
    width: i32,
    height: i32,
    seed: i64,
    randomize_seed: bool,
    hf_token: String,

    status: String,
    status_err: bool,
    /// When the run now going was started (for the seconds beside "Starting
    /// ComfyUI…" and "Warming up…").
    run_since: std::time::Instant,
    log: Vec<String>,
    rx: Option<Receiver<RunnerMsg>>,
    running: bool,
    orb: crate::ai_orb::AiOrb,
    last_image: Option<PathBuf>,
    /// Every image generated this session (plus any already in the outputs dir),
    /// oldest→newest — shown in the browser/viewer while the Generate view is open.
    gen_images: Vec<PathBuf>,
    /// Installed LoRAs (Z-Image), with their multi-select + weight state.
    loras: Vec<LoraEntry>,
    show_lora_popup: bool,
    /// A LoRA file awaiting delete confirmation (right-click → Delete LoRA…).
    lora_delete_confirm: Option<String>,
    /// Reveal LoRAs trained for other model families in the picker (off by
    /// default — they're hidden behind a checkbox at the bottom of the popup).
    show_other_loras: bool,
    /// Installed full checkpoints (auto-detected from `models/checkpoints/`),
    /// sniffed + filtered per family — offered alongside the built-in download
    /// options in the model picker.
    checkpoints: Vec<CkptEntry>,
    /// Text to Image's Model list is open. (Its own flag, not egui's one
    /// open pop-up: a tile's right-click menu opens over it.)
    model_list_open: bool,
    /// Text to Image's LoRAs or Embeddings list is open (and was last frame,
    /// for its opening and closing), and whose details fill it.
    extras_open: Option<image_view::extras::Extra>,
    extras_was_open: Option<image_view::extras::Extra>,
    extras_info: Option<String>,
    /// Krea 2's Enhance (see `image_view::enhance`): the chat model writing
    /// the prompt out, the prompt as it was and as it was written (for
    /// Undo), and why it couldn't.
    enhance: Option<crate::llm::OneShot>,
    enhance_undo: Option<(String, String)>,
    enhance_err: Option<String>,
    /// Favorites: models, LoRAs and embeddings (see `image_view::models`),
    /// read in when a list opens.
    faves: Option<Vec<String>>,
    /// The Model list's tile pictures, by model (see `image_view::models`).
    model_thumbs: std::collections::HashMap<String, image_view::models::Thumb>,
    /// The model the running generation uses, by its tile's key: its first
    /// image becomes the tile's picture when it has none. (None for video,
    /// and for an imported workflow, which picks its own.)
    run_thumb_key: Option<String>,
    /// The selected installed checkpoint filename, or `None` to use the built-in
    /// model's default checkpoint. Only meaningful for families that use a single
    /// swappable checkpoint (SDXL).
    checkpoint: Option<String>,
    /// Reveal checkpoints sniffed as other families in the model picker.
    show_other_ckpts: bool,
    /// Tracks the model-picker open/closed edge so the checkpoint scan runs once
    /// per open, not every frame.
    ckpt_menu_was_open: bool,
    /// Installed textual-inversion embeddings (auto-detected from
    /// `models/embeddings/`), filtered per family — inserted into the prompt as
    /// `embedding:<name>` tokens from the + menu.
    embeddings: Vec<EmbeddingEntry>,
    show_embeddings_popup: bool,
    /// Reveal embeddings sniffed as other families in the picker.
    show_other_embeddings: bool,
    /// When the embeddings-popup Refresh icon was last clicked (one-shot spin).
    embeddings_refresh_spin: Option<std::time::Instant>,
    /// Right-click → Delete Embedding… names the file here until confirmed.
    embedding_delete_confirm: Option<String>,
    show_log: bool,
    /// Brief tint flash on the Copy-log button: (when, was_ok). Green on success,
    /// red on failure; fades out after a short window.
    copy_flash: Option<(std::time::Instant, bool)>,
    /// Spell-check state for the prompt box (right-click suggestion menu).
    spell: crate::spellcheck::SpellcheckState,
    /// Separate spell-check state for the negative-prompt popup, so its
    /// right-click menu never crosses into the positive prompt box.
    neg_spell: crate::spellcheck::SpellcheckState,
    /// Cooperative cancel flag for the in-flight generation (the in-prompt stop
    /// button sets it; the runner thread polls it and interrupts ComfyUI).
    cancel: Arc<AtomicBool>,
    /// The running job is Setup or a drag-drop import, which can only stop
    /// between steps (a download or pip run in flight can't be aborted) — so
    /// Stop says so instead of a "Cancelling…" that looks stuck.
    stop_between_steps: bool,
    /// Runs started since main.rs last counted them into the settings
    /// (`Settings::gen_uses` — the hidden count the work assistant chooses
    /// the user's usual model by).
    runs_started: u32,
    /// Z-Image: measured height (last frame) of everything between the prompt box
    /// and the end of the Log row. The prompt stretches by this much short of the
    /// panel bottom, so the Log row + copy icon sit exactly on the bottom edge.
    below_h: f32,
    /// Video families (LTX): number of frames to render (snapped to 8k+1 in the
    /// workflow), the playback frame rate, and whether to animate the selected
    /// image (image-to-video) instead of pure text-to-video.
    frames: i32,
    fps: i32,
    i2v: bool,
    /// Z-Image: the reference square-edge size (px) the aspect tiles scale to, so
    /// one "Size" slider resizes every ratio at once. Unused by other families.
    size: i32,
    /// When the LoRA-popup Refresh icon was last clicked — drives its one-shot
    /// spin animation. `None` when not spinning.
    lora_refresh_spin: Option<std::time::Instant>,
    /// Last frame's on-screen rect of the prompt box, used to decide whether a
    /// drag/drop landed on the prompt (→ import metadata + install its tools)
    /// rather than the gallery. Published to [`PROMPT_DROP_RECT`] each frame.
    prompt_rect: Option<egui::Rect>,
    /// Drag-and-drop import status shown beside the Prompt header — e.g.
    /// "Installing 3 custom nodes…" then "3 custom nodes added". `None` hides it.
    nodes_status: Option<String>,
    /// The runnable ComfyUI API graph imported from a dropped image. When set,
    /// Generate runs *this* graph (custom nodes and all) with the prompt/seed
    /// swapped in, instead of the built-in pipeline. Cleared by dropping a
    /// non-workflow image or via the "+" menu.
    imported_workflow: Option<String>,
    /// Set by the header's Text-to-Image model dropdown when the user picks a
    /// different family; the right panel reads and clears it to switch views.
    pub family_switch: Option<GenFamily>,
    /// Link: the host this tab generates on, and what it has ready (`None`:
    /// generating on this PC, with its own files). Updated each frame.
    remote_host: Option<String>,
    remote_catalog: Option<Catalog>,
    /// The catalog generation last listed in the pickers.
    catalog_seen: u64,
    /// Text to Image: the setting open over the settings bar (one at a time),
    /// and whether the setup card under the header's button is.
    open_setting: Option<image_view::Setting>,
    show_setup: bool,
}

impl Default for GenerateState {
    fn default() -> Self {
        Self::new(GenFamily::Flux)
    }
}

impl GenerateState {
    /// Put `prompt` in the prompt box, in place of what's there: a Krea 2
    /// prompt taken over from the AI chat (the button under it).
    #[cfg_attr(target_os = "macos", allow(dead_code))] // no Text to Image there
    pub fn set_prompt(&mut self, prompt: String) {
        self.prompt = prompt;
    }

    /// The work assistant starts a generation with its own prompt
    /// (src/assistant.rs): into the prompt box, in place of what's there,
    /// and run as the Generate button runs it — with the model, size and
    /// LoRAs the view has. Why not, when it can't: it's busy, or not set up.
    pub fn assistant_generate(&mut self, prompt: &str, ctx: &egui::Context, current_image: Option<&Path>) -> Result<(), String> {
        if self.running {
            return Err(format!("{} is busy with another run.", self.family.title()));
        }
        match self.remote_host.as_ref().map(|host| remote_ready(self, host)) {
            Some(Err(why)) => return Err(why),
            Some(Ok(())) => {}
            None if !is_installed() => {
                return Err("Text to Image isn't set up yet — open it and run its setup first.".to_string());
            }
            // (A run would only end saying so: the assistant downloads nothing
            // on its own.)
            None if !self.downloaded() => {
                return Err(format!("{} isn't downloaded yet — run Setup Requirements in its view first.", self.family.title()));
            }
            None => {}
        }
        self.prompt = prompt.to_string();
        start_generate(self, ctx, current_image);
        if self.running { Ok(()) } else { Err(self.status.clone()) }
    }

    /// A run is going.
    pub fn busy(&self) -> bool {
        self.running
    }

    /// The model family this view is for, by name ("Krea 2").
    pub fn family_title(&self) -> &'static str {
        self.family.title()
    }

    /// The prompt currently typed in this generation view's box.
    pub fn current_prompt(&self) -> &str {
        self.prompt.trim()
    }

    /// The files the view's model needs are on disk.
    fn downloaded(&self) -> bool {
        #[cfg(test)]
        if let Some(downloaded) = DOWNLOADED_FOR_TEST.get() {
            return downloaded;
        }
        missing_files(self.model, self.checkpoint.as_deref()).is_empty()
    }

    /// The view's model as the work assistant chooses among them: its key
    /// in the settings, its name, whether its prompts are tags rather than
    /// sentences, and whether it can generate now. (`open` and `uses` are
    /// for right_details.rs to fill in.)
    pub fn assistant_model(&self) -> crate::assistant::ImageModel {
        let ready = match &self.remote_host {
            Some(host) => remote_ready(self, host).is_ok(),
            None => is_installed() && self.downloaded(),
        };
        crate::assistant::ImageModel {
            key: self.family.out_dir(),
            title: self.family.title(),
            tags: matches!(self.family, GenFamily::Sdxl | GenFamily::Anima),
            ready,
            open: false,
            uses: 0,
        }
    }

    /// The runs started here since this was last asked, for the count of
    /// what the user generates with.
    pub fn take_runs(&mut self) -> (&'static str, u32) {
        (self.family.out_dir(), std::mem::take(&mut self.runs_started))
    }

    /// Build the state for a given model family (Flux or Z-Image).
    pub fn new(family: GenFamily) -> Self {
        let model = family.default_model();
        // Video models are trained on landscape; a square/portrait canvas degrades
        // badly (washed-out, incoherent). Both LTX (its ×2 upscaler targets 1280×704)
        // and Wan 2.2 5B default to that 16:9 native (and best-looking) resolution —
        // matching the Landscape aspect tile so the initial state isn't a mismatch.
        let (width, height) = match family {
            GenFamily::Wan | GenFamily::Ltx => (1280, 704),
            // MiniMax H3's own 16:9 (the official 768p).
            GenFamily::MiniMax => (1344, 768),
            _ => (1024, 1024),
        };
        let frames = default_frames(family);
        Self {
            family,
            model,
            prompt: String::new(),
            negative: String::new(),
            show_negative_popup: false,
            steps: model.default_steps(),
            cfg: model.default_cfg(),
            width,
            height,
            seed: 0,
            randomize_seed: true,
            hf_token: crate::pixal3d::load_hf_token(),
            status: "Ready".to_string(),
            status_err: false,
            log: Vec::new(),
            rx: None,
            running: false,
            run_since: std::time::Instant::now(),
            orb: crate::ai_orb::AiOrb::default(),
            last_image: None,
            gen_images: load_outputs(family),
            loras: Vec::new(),
            show_lora_popup: false,
            lora_delete_confirm: None,
            show_other_loras: false,
            checkpoints: Vec::new(),
            model_list_open: false,
            extras_open: None,
            extras_was_open: None,
            extras_info: None,
            enhance: None,
            enhance_undo: None,
            enhance_err: None,
            faves: None,
            model_thumbs: Default::default(),
            run_thumb_key: None,
            checkpoint: None,
            show_other_ckpts: false,
            ckpt_menu_was_open: false,
            embeddings: Vec::new(),
            show_embeddings_popup: false,
            show_other_embeddings: false,
            embeddings_refresh_spin: None,
            embedding_delete_confirm: None,
            show_log: false,
            copy_flash: None,
            spell: crate::spellcheck::SpellcheckState::default(),
            neg_spell: crate::spellcheck::SpellcheckState::default(),
            cancel: Arc::new(AtomicBool::new(false)),
            stop_between_steps: false,
            runs_started: 0,
            below_h: 210.0,
            frames,
            fps: DEFAULT_FPS,
            i2v: false,
            size: DEFAULT_SIZE,
            lora_refresh_spin: None,
            prompt_rect: None,
            nodes_status: None,
            imported_workflow: None,
            family_switch: None,
            remote_host: None,
            remote_catalog: None,
            catalog_seen: 0,
            open_setting: None,
            show_setup: false,
        }
    }

    /// The session's generated images (browser/viewer source while open).
    pub fn gen_images(&self) -> &[PathBuf] {
        &self.gen_images
    }
}

/// All output files already in this family's outputs dir, oldest→newest —
/// `.png` for image families, video containers for video families (LTX).
fn load_outputs(family: GenFamily) -> Vec<PathBuf> {
    let dir = comfy_base().join("outputs").join(family.out_dir());
    let exts: &[&str] = if family.is_video() { &["mp4", "webm"] } else { &["png"] };
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| exts.iter().any(|e| x.eq_ignore_ascii_case(e))))
        .collect();
    v.sort_by_key(|p| p.metadata().and_then(|m| m.modified()).ok());
    v
}

/// Base install dir for the ComfyUI backend.
fn comfy_base() -> PathBuf {
    crate::tagger::models_root().join("comfyui")
}

/// LoRA `.safetensors` files in ComfyUI's `models/loras/` dir, alphabetical.
/// Resolved architecture sniffs, keyed by file path — shared by the LoRA and
/// embedding pickers. Sniffing opens the file and JSON-parses its safetensors
/// header (megabytes for kohya-trained LoRAs, cold disk on first open), which
/// froze the UI when done inline for every file — so a worker thread fills this
/// map and the pickers apply results as they land.
static SNIFF_CACHE: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<PathBuf, LoraBase>>> =
    std::sync::LazyLock::new(Default::default);

/// Sniff `paths` on a worker thread into [`SNIFF_CACHE`], repainting as each
/// result lands. Overlapping calls are fine — already-cached paths are skipped.
fn spawn_base_sniff(paths: Vec<PathBuf>, sniff: fn(&Path) -> LoraBase, ctx: egui::Context) {
    if paths.is_empty() {
        return;
    }
    std::thread::spawn(move || {
        for p in paths {
            if SNIFF_CACHE.lock().unwrap().contains_key(&p) {
                continue;
            }
            let base = sniff(&p);
            SNIFF_CACHE.lock().unwrap().insert(p, base);
            ctx.request_repaint();
        }
    });
}

/// Per-frame budget of thumbnail decodes across the LoRA/embedding pickers.
/// Decoding every cached preview JPEG in the first frame froze the popup open;
/// each picker resets this each frame and rows skip (and request a repaint)
/// once it's spent, so the list fills over a few fast frames instead.
static THUMB_DECODE_BUDGET: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Take one unit of this frame's decode budget; when spent, ask for another
/// frame so the remaining thumbnails load next time round.
fn take_thumb_decode_budget(ctx: &egui::Context) -> bool {
    if THUMB_DECODE_BUDGET.fetch_sub(1, Ordering::Relaxed) > 0 {
        true
    } else {
        ctx.request_repaint();
        false
    }
}

fn scan_loras() -> Vec<String> {
    let dir = comfy_base().join("ComfyUI").join("models").join("loras");
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("safetensors")))
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(String::from))
        .collect();
    v.sort();
    v
}

/// Re-scan the loras dir, preserving selection + weight of files still present.
/// New files get their base model sniffed on a worker thread (header reads
/// froze the first open when done inline) — until the result lands they list as
/// compatible with a pending flag. Also kicks off the background
/// Civitai-thumbnail fetch for any file without a cached preview.
fn refresh_loras(state: &mut GenerateState, ctx: &egui::Context) {
    if let Some(cat) = state.remote_catalog.clone() {
        state.loras = cat
            .loras
            .iter()
            .map(|(f, base)| {
                let prev = state.loras.iter().find(|l| l.file == *f);
                LoraEntry {
                    selected: prev.map(|l| l.selected).unwrap_or(false),
                    strength: prev.map(|l| l.strength).unwrap_or(DEFAULT_STRENGTH),
                    base: *base,
                    sniffed: true,
                    info_open: prev.map(|l| l.info_open).unwrap_or(false),
                    info: prev.and_then(|l| l.info.clone()),
                    thumb: prev.and_then(|l| l.thumb.clone()),
                    thumb_missing: prev.map(|l| l.thumb_missing).unwrap_or(false),
                    anim: prev.and_then(|l| l.anim.clone()),
                    anim_missing: prev.map(|l| l.anim_missing).unwrap_or(false),
                    file: f.clone(),
                }
            })
            .collect();
        spawn_remote_thumbs(false, state.loras.iter().map(|l| l.file.clone()).collect(), ctx.clone());
        return;
    }
    let dir = comfy_base().join("ComfyUI").join("models").join("loras");
    let mut to_sniff: Vec<PathBuf> = Vec::new();
    {
        let cache = SNIFF_CACHE.lock().unwrap();
        state.loras = scan_loras()
            .into_iter()
            .map(|f| {
                let prev = state.loras.iter().find(|l| l.file == f);
                let (base, sniffed) = match prev {
                    Some(p) if p.sniffed => (p.base, true),
                    _ => match cache.get(&dir.join(&f)) {
                        Some(b) => (*b, true),
                        None => {
                            to_sniff.push(dir.join(&f));
                            (LoraBase::Unknown, false)
                        }
                    },
                };
                LoraEntry {
                    selected: prev.map(|l| l.selected).unwrap_or(false),
                    strength: prev.map(|l| l.strength).unwrap_or(DEFAULT_STRENGTH),
                    base,
                    sniffed,
                    info_open: prev.map(|l| l.info_open).unwrap_or(false),
                    info: prev.and_then(|l| l.info.clone()),
                    thumb: prev.and_then(|l| l.thumb.clone()),
                    thumb_missing: prev.map(|l| l.thumb_missing).unwrap_or(false),
                    anim: prev.and_then(|l| l.anim.clone()),
                    anim_missing: prev.map(|l| l.anim_missing).unwrap_or(false),
                    file: f,
                }
            })
            .collect();
    }
    spawn_base_sniff(to_sniff, sniff_lora_base, ctx.clone());
    spawn_lora_thumb_fetch(state.loras.iter().map(|l| l.file.clone()).collect(), ctx.clone(), false);
}

/// Where downloaded LoRA preview thumbnails live: `<stem>.img` is the raw
/// downloaded JPEG; `<stem>.none` remembers "this hash isn't on Civitai".
fn lora_thumbs_dir() -> PathBuf {
    match picker_host() {
        Some((_, cache)) => cache.join("lora_thumbs"),
        None => local_lora_thumbs_dir(),
    }
}

/// This PC's own LoRA thumbnail cache.
fn local_lora_thumbs_dir() -> PathBuf {
    comfy_base().join("lora_thumbs")
}

/// Set when the LoRA picker closes; the thumb worker checks it between files,
/// so hashing/downloading only happens while the picker is actually open.
static THUMB_FETCH_CANCEL: AtomicBool = AtomicBool::new(false);
/// True while the LoRA thumbnail worker is running (drives the download glyph's
/// spinner).
static LORA_THUMB_RUNNING: AtomicBool = AtomicBool::new(false);

/// Stop the background thumbnail fetch (called when the picker closes; the
/// current file finishes, then the worker exits).
fn cancel_lora_thumb_fetch() {
    THUMB_FETCH_CANCEL.store(true, Ordering::SeqCst);
}

/// Whether the LoRA preview fetch is currently running.
fn lora_thumbs_fetching() -> bool {
    LORA_THUMB_RUNNING.load(Ordering::SeqCst)
}

/// Background pass fetching Civitai preview thumbnails for LoRAs without one:
/// SHA-256 of the file → Civitai's by-hash endpoint → first still preview,
/// saved to the thumbs cache. Single-flight; repaints as each thumb lands.
/// Runs only while the picker is open (see [`cancel_lora_thumb_fetch`]). `force`
/// re-attempts files previously marked "not on Civitai" (the download button).
fn spawn_lora_thumb_fetch(files: Vec<String>, ctx: egui::Context, force: bool) {
    // (Re)opening the picker un-cancels, which also lets a still-running worker
    // from a quick close/reopen resume instead of dying.
    THUMB_FETCH_CANCEL.store(false, Ordering::SeqCst);
    let tdir = lora_thumbs_dir();
    let todo: Vec<String> = files
        .into_iter()
        .filter(|f| {
            let stem = f.trim_end_matches(".safetensors");
            let have_img = tdir.join(format!("{stem}.img")).exists();
            let have_none = tdir.join(format!("{stem}.none")).exists();
            !have_img && (force || !have_none)
        })
        .collect();
    if todo.is_empty() || LORA_THUMB_RUNNING.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(move || {
        // Clear RUNNING on every exit path (incl. a panic), so one bad file
        // can't permanently wedge thumbnail fetching for the session.
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                LORA_THUMB_RUNNING.store(false, Ordering::SeqCst);
            }
        }
        let _reset = Reset;

        let dir = comfy_base().join("ComfyUI").join("models").join("loras");
        let _ = std::fs::create_dir_all(&tdir);
        let mut failed_in_a_row = 0;
        for f in todo {
            if THUMB_FETCH_CANCEL.load(Ordering::SeqCst) {
                break; // picker closed — finish later, when it reopens
            }
            let stem = f.trim_end_matches(".safetensors");
            // Hashing reads the whole file (LoRAs are ~100-300 MB) — that's why
            // this runs here and the result is cached forever. Unreadable right
            // now (locked, still being copied) — try again on the next open.
            let Some(sha) = cached_sha256(&dir.join(&f)) else { continue };
            match crate::civitai::preview_media_by_hash(&sha) {
                Ok(Some((still, mp4))) => {
                    let _ = std::fs::write(tdir.join(format!("{stem}.img")), still);
                    // Video-only preview: also build an animated GIF thumbnail
                    // from the CDN's small mp4 (best-effort — needs ffmpeg).
                    if let Some(mp4) = mp4 {
                        video_thumb_to_gif(&tdir, stem, &mp4);
                    }
                    failed_in_a_row = 0;
                }
                // Civitai's own answer: not there / no preview — remember it.
                Ok(None) => {
                    let _ = std::fs::write(tdir.join(format!("{stem}.none")), b"");
                    failed_in_a_row = 0;
                }
                // No verdict: writing `.none` here hid the preview for good, so
                // cache nothing — the next open retries (without re-hashing).
                // Civitai unavailable — stop, the rest would fail the same
                // way. Just this one failed — go on with the rest (stopping
                // here kept every LoRA after it from ever getting a
                // thumbnail), unless several in a row did.
                Err(crate::civitai::PreviewFail::Offline) => break,
                Err(crate::civitai::PreviewFail::Item) => {
                    failed_in_a_row += 1;
                    if failed_in_a_row >= MAX_ITEM_FAILURES_IN_A_ROW {
                        break;
                    }
                }
            }
            ctx.request_repaint();
        }
    });
}

/// Locate an ffmpeg binary: PATH first, then the copy imageio-ffmpeg ships
/// inside the Pixal3D tool env (present whenever Pixal3D is installed). None
/// means animated thumbnails are skipped — the still poster is kept instead.
fn find_ffmpeg() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path) {
            for name in ["ffmpeg.exe", "ffmpeg"] {
                let c = dir.join(name);
                if c.is_file() {
                    return Some(c);
                }
            }
        }
    }
    let bins = crate::tagger::models_root()
        .join("pixal3d")
        .join("python")
        .join("Lib")
        .join("site-packages")
        .join("imageio_ffmpeg")
        .join("binaries");
    std::fs::read_dir(bins)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("ffmpeg") && n.ends_with(".exe"))
        })
}

/// Convert a small Civitai preview mp4 into a looping `<stem>.gif` in the thumbs
/// cache (~200px, 10 fps, first 3 s) so video-only LoRAs get an animated
/// thumbnail. Best-effort: without ffmpeg (or on a failed convert) the poster
/// still saved alongside is used instead.
fn video_thumb_to_gif(tdir: &Path, stem: &str, mp4: &[u8]) {
    let Some(ffmpeg) = find_ffmpeg() else { return };
    let tmp = tdir.join(format!("{stem}.tmp.mp4"));
    if std::fs::write(&tmp, mp4).is_err() {
        return;
    }
    // ffmpeg writes its output incrementally and the picker polls `<stem>.gif`
    // every frame — so convert to a temp name and rename once complete, or the
    // row can decode (and permanently cache) a half-written animation.
    let gif = tdir.join(format!("{stem}.gif"));
    let gif_tmp = tdir.join(format!("{stem}.tmp.gif"));
    let mut cmd = std::process::Command::new(&ffmpeg);
    cmd.args(["-y", "-t", "3", "-i"])
        .arg(&tmp)
        .args(["-vf", "fps=10,scale=200:-2:flags=lanczos", "-loop", "0"])
        .arg(&gif_tmp);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let ok = cmd.output().map(|o| o.status.success()).unwrap_or(false);
    let _ = std::fs::remove_file(&tmp);
    if ok {
        let _ = std::fs::remove_file(&gif);
        let _ = std::fs::rename(&gif_tmp, &gif);
    } else {
        let _ = std::fs::remove_file(&gif_tmp);
    }
}

/// Decoded animated-thumbnail frames keyed by LoRA stem — `None` marks a GIF
/// that failed to decode (the row falls back to its still). Filled by
/// [`spawn_anim_decode`] worker threads so the multi-frame decode never runs on
/// the UI thread; textures are uploaded there too (egui allows off-thread
/// `load_texture`).
type AnimFrames = std::sync::Arc<Vec<(egui::TextureHandle, f32)>>;
static ANIM_CACHE: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<String, Option<AnimFrames>>>> =
    std::sync::LazyLock::new(Default::default);
/// Stems with a decode in flight (single-flight guard).
static ANIM_PENDING: std::sync::LazyLock<std::sync::Mutex<std::collections::HashSet<String>>> =
    std::sync::LazyLock::new(Default::default);

/// Decode a cached animated GIF thumbnail into textures on a worker thread.
/// Callers only invoke this when [`ANIM_CACHE`] has no entry for `stem` yet.
fn spawn_anim_decode(stem: String, path: PathBuf, ctx: egui::Context) {
    if !ANIM_PENDING.lock().unwrap().insert(stem.clone()) {
        return; // already decoding
    }
    std::thread::spawn(move || {
        // Clear the in-flight marker on every exit path (incl. a panic) so one
        // bad file can't wedge that row's animation forever.
        struct Reset(String);
        impl Drop for Reset {
            fn drop(&mut self) {
                ANIM_PENDING.lock().unwrap().remove(&self.0);
            }
        }
        let _reset = Reset(stem.clone());

        use image::AnimationDecoder;
        let frames = (|| {
            let file = std::io::BufReader::new(std::fs::File::open(&path).ok()?);
            let dec = image::codecs::gif::GifDecoder::new(file).ok()?;
            let mut out: Vec<(egui::TextureHandle, f32)> = Vec::new();
            // 3 s at 10 fps is 30 frames; the cap only guards a rogue file.
            for f in dec.into_frames().take(48) {
                // Keep what decoded on a bad frame (same as the viewer's
                // stream_gif) instead of throwing the whole animation away.
                let Ok(f) = f else { break };
                let (num, den) = f.delay().numer_denom_ms();
                // Same 16 ms floor as the viewer's GIF playback (anim.rs).
                let delay = (num as f32 / den.max(1) as f32 / 1000.0).max(0.016);
                let buf = f.into_buffer();
                let size = [buf.width() as usize, buf.height() as usize];
                let ci = egui::ColorImage::from_rgba_unmultiplied(size, buf.as_raw());
                let tex = ctx.load_texture(format!("lora_anim_{stem}_{}", out.len()), ci, Default::default());
                out.push((tex, delay));
            }
            // A one-frame "animation" is just a still — use the poster instead.
            (out.len() >= 2).then(|| std::sync::Arc::new(out))
        })();
        ANIM_CACHE.lock().unwrap().insert(stem.clone(), frames);
        ctx.request_repaint();
    });
}

/// A LoRA card frame (the Civitai-card look), highlighted with an accent border +
/// faint accent wash when selected — selection is shown by the whole card, not
/// a checkbox.
/// Fixed height reserved for the "Show for other models" switch row at the
/// bottom of the LoRA / embeddings pickers — always allocated (even with
/// nothing to toggle) so both popups keep exactly the same, constant height.
/// Sized for a one-line title plus the two-line subtitle.
const SHOW_OTHER_SLOT_H: f32 = 50.0;

/// A hard fixed-height region: children lay out inside but the parent's cursor
/// advances by exactly `h` no matter what they measure — so wrapped text or a
/// taller widget can never change the popup's height.
fn fixed_height_slot(ui: &mut egui::Ui, h: f32, add: impl FnOnce(&mut egui::Ui)) {
    let r = ui.available_rect_before_wrap();
    let slot = egui::Rect::from_min_size(r.min, egui::vec2(r.width(), h));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(slot).layout(Layout::top_down(Align::Min)));
    add(&mut child);
    ui.allocate_rect(slot, egui::Sense::hover());
}

fn lora_card(ui: &mut egui::Ui, selected: bool, add: impl FnOnce(&mut egui::Ui)) -> egui::Response {
    let (fill, stroke) = if selected {
        (
            lerp_color(PANEL(), ACCENT1(), 0.12),
            egui::Stroke::new(1.5_f32, ACCENT1()),
        )
    } else {
        (PANEL(), egui::Stroke::new(1.0_f32, EDGE()))
    };
    let r = egui::Frame::new()
        .fill(fill)
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::same(10))
        .stroke(stroke);
    // The card (frame `r`) goes in a Ui whose click area sits *under* what's
    // on it (it's registered first), so the controls on the card — the ℹ, the
    // copy glyph, the weight slider's value pill and its double-click — get
    // their own clicks, and a click anywhere else is the card's. Labels on it
    // don't take clicks (they'd start a text selection instead); a card's
    // details section turns that back on for its own text.
    let card = ui.scope_builder(egui::UiBuilder::new().sense(egui::Sense::click()), |ui| {
        ui.style_mut().interaction.selectable_labels = false;
        r.show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui);
        });
    });
    let rect = card.response.rect;
    // A whisper of a hover veil so unselected cards read as clickable.
    if !selected && ui.rect_contains_pointer(rect) {
        ui.painter()
            .rect_filled(rect, CornerRadius::same(14), TEXT().gamma_multiply(0.04));
    }
    ui.add_space(6.0);
    card.response
}

/// Blend `a` toward `b` by `t` (0..=1), per channel.
fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgba_unmultiplied(l(a.r(), b.r()), l(a.g(), b.g()), l(a.b(), b.b()), a.a())
}

/// The longest side a LoRA's or embedding's preview is kept at: the Text to
/// Image lists show them as wide as the column, at up to twice that in pixels.
const PREVIEW_EDGE: u32 = 768;

/// Pick up a LoRA's preview from the thumbnails folder once it's there: its
/// animation (decoded on a worker; the still shows until it lands) and its
/// still — a few decodes a frame across all LoRAs, so a first open never
/// stalls.
fn pick_up_lora_preview(ui: &egui::Ui, l: &mut LoraEntry, tdir: &Path) {
    // Pick up an animated GIF thumbnail (video-only Civitai previews). The
    // multi-frame decode runs on a worker thread; until it lands (or if it
    // fails) the still poster below shows as usual.
    if l.anim.is_none() && !l.anim_missing {
        let stem = l.file.trim_end_matches(".safetensors");
        let gif = tdir.join(format!("{stem}.gif"));
        if gif.exists() {
            // Copy the entry out FIRST — a `match` on the lock guard itself
            // keeps ANIM_CACHE locked through the arms, and the None arm's
            // spawn re-locks it: instant self-deadlock (UI freeze).
            let cached = ANIM_CACHE.lock().unwrap().get(stem).cloned();
            match cached {
                Some(Some(frames)) => l.anim = Some(frames),
                Some(None) => l.anim_missing = true,
                None => spawn_anim_decode(stem.to_string(), gif, ui.ctx().clone()),
            }
        }
    }

    // Pick up a freshly downloaded thumbnail from the cache — at most a few
    // decodes per frame across all rows, so the first open never stalls.
    if l.thumb.is_none() && !l.thumb_missing {
        let stem = l.file.trim_end_matches(".safetensors");
        let img = tdir.join(format!("{stem}.img"));
        if img.exists() {
            if take_thumb_decode_budget(ui.ctx()) {
                match std::fs::read(&img).ok().and_then(|b| crate::civitai::decode_thumb(&b, PREVIEW_EDGE)) {
                    Some(ci) => {
                        l.thumb = Some(ui.ctx().load_texture(
                            format!("lora_thumb_{stem}"),
                            ci,
                            Default::default(),
                        ));
                    }
                    None => l.thumb_missing = true, // corrupt download
                }
            }
        } else if tdir.join(format!("{stem}.none")).exists() {
            l.thumb_missing = true;
        }
    }
}

/// The frame of an animated preview to show now (and a repaint when the next
/// is due).
fn anim_frame(ui: &egui::Ui, frames: &AnimFrames) -> egui::TextureHandle {
    let total: f32 = frames.iter().map(|(_, d)| d).sum();
    let mut t = (ui.input(|i| i.time) as f32) % total.max(0.02);
    let mut cur = &frames[0];
    for f in frames.iter() {
        if t < f.1 {
            cur = f;
            break;
        }
        t -= f.1;
    }
    ui.ctx().request_repaint_after(std::time::Duration::from_secs_f32((cur.1 - t).max(0.01)));
    cur.0.clone()
}

/// Render one LoRA as a Civitai-style card: preview on the left, a top-right ℹ
/// action slot (same place + 20px size as the Civitai panel's Download arrow),
/// the name, and a weight slider when selected. The whole card is clickable —
/// selection is shown by an accent border (no checkbox). `off_family` flags
/// LoRAs trained for a different model than the current tab, marking them with a
/// coloured base-family dot.
fn lora_row(
    ui: &mut egui::Ui,
    l: &mut LoraEntry,
    loras_dir: &Path,
    tdir: &Path,
    off_family: bool,
) -> bool {
    // A host's LoRA: its details come from the host (once they've arrived).
    if l.info_open && l.info.is_none() && picker_host().is_some() {
        l.info = remote_lora_info_cached(&l.file, ui.ctx());
    }
    pick_up_lora_preview(ui, l, tdir);

    let mut info_clicked = false;
    let mut copy_clicked = false;
    let mut slider_rect: Option<egui::Rect> = None;
    let inner = lora_card(ui, l.selected, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            // Leading preview slot — every card gets one (a FIELD well with the
            // LoRA glyph while no Civitai preview exists) so the names line up
            // in a clean App Store-style list. An animated GIF preview (video-
            // only Civitai models) plays in place of the still.
            if let Some(frames) = l.anim.clone() {
                let frame = anim_frame(ui, &frames);
                ui.add(
                    egui::Image::new(&frame)
                        .max_height(80.0)
                        .max_width(130.0)
                        .corner_radius(8),
                );
            } else {
            match l.thumb.clone() {
                Some(tex) => {
                    ui.add(
                        egui::Image::new(&tex)
                            .max_height(80.0)
                            .max_width(130.0)
                            .corner_radius(8),
                    );
                }
                None => {
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(96.0, 64.0), egui::Sense::hover());
                    ui.painter().rect_filled(rect, CornerRadius::same(8), FIELD());
                    ui.painter().rect_stroke(
                        rect,
                        CornerRadius::same(8),
                        egui::Stroke::new(1.0_f32, EDGE()),
                        egui::StrokeKind::Inside,
                    );
                    egui::Image::new(egui::include_image!("../icons/lora.svg"))
                        .tint(icon_tint(MUTED()))
                        .paint_at(ui, egui::Rect::from_center_size(rect.center(), egui::vec2(22.0, 22.0)));
                }
            }
            }
            // Right slot added FIRST (reserves its width), then the name/weight
            // fill and wrap in what's left — same trick as the Civitai cards.
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(2.0);
                let tint = icon_tint(if l.info_open { TEXT() } else { MUTED() });
                let r = ui
                    .add(
                        egui::Image::new(egui::include_image!("../icons/info.svg"))
                            .fit_to_exact_size(egui::vec2(20.0, 20.0))
                            .tint(tint)
                            .sense(egui::Sense::click()),
                    )
                    .on_hover_text("Details & trigger words");
                if r.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                info_clicked = r.clicked();
                ui.with_layout(Layout::top_down(Align::Min), |ui| {
                    ui.set_width(ui.available_width());
                    // One-line name, ellipsised so long file names can never
                    // widen the card — hover for the full name.
                    let name = l.file.trim_end_matches(".safetensors");
                    let col = if l.selected { TEXT() } else { MUTED() };
                    ui.add(egui::Label::new(RichText::new(name).color(col).size(12.0)).truncate())
                        .on_hover_text(name);
                    // The base-family note sits UNDER the name (a coloured dot +
                    // family for off-family LoRAs; "base?" when unidentified).
                    if off_family {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            let (rect, dr) = ui
                                .allocate_exact_size(egui::vec2(8.0, 10.0), egui::Sense::hover());
                            ui.painter().circle_filled(rect.center(), 3.5, l.base.dot_color());
                            dr.on_hover_text(format!(
                                "Trained for {} — may not work on this model.",
                                l.base.label()
                            ));
                            ui.label(RichText::new(l.base.label()).color(l.base.dot_color()).size(10.0));
                        });
                    } else if l.base == LoraBase::Unknown && l.sniffed {
                        ui.label(RichText::new("base?").color(MUTED()).size(10.0)).on_hover_text(
                            "Couldn't identify this LoRA's base model from its file — it may not be made for this model.",
                        );
                    }
                    if l.selected {
                        ui.horizontal(|ui| {
                            ui.set_min_height(crate::slider::HEIGHT);
                            ui.label(RichText::new("Weight").color(MUTED()).size(10.5));
                            let sr = ui.add(
                                PillSlider::new(&mut l.strength, 0.0..=2.0).default_value(DEFAULT_STRENGTH as f64),
                            );
                            slider_rect = Some(sr.rect);
                        });
                    }
                });
            });
        });
        if l.info_open && l.info.is_none() {
            ui.add_space(6.0);
            ui.label(RichText::new("Loading…").color(MUTED()).size(10.5));
        }
        if l.info_open
            && let Some(info) = &l.info {
                // Hairline between the card body and its details, Settings-style.
                ui.add_space(8.0);
                let (lr, _) =
                    ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover());
                ui.painter().hline(lr.x_range(), lr.center().y, egui::Stroke::new(1.0_f32, EDGE()));
                ui.add_space(6.0);
                if info.triggers.is_empty() && info.facts.is_empty() {
                    ui.label(RichText::new("No metadata in this file.").color(MUTED()).size(10.5));
                }
                // The details' text can be selected (and copied).
                ui.style_mut().interaction.selectable_labels = ui.ctx().global_style().interaction.selectable_labels;
                if !info.triggers.is_empty() {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Trigger words").color(TEXT()).strong().size(11.0));
                        let cr = ui
                            .add(
                                egui::Image::new(egui::include_image!("../icons/copy.svg"))
                                    .fit_to_exact_size(egui::vec2(12.0, 12.0))
                                    .tint(icon_tint(MUTED()))
                                    .sense(egui::Sense::click()),
                            )
                            .on_hover_text("Copy trigger words");
                        if cr.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        copy_clicked = cr.clicked();
                    });
                    ui.add(egui::Label::new(
                        RichText::new(info.triggers.join(", ")).color(MUTED()).size(11.0),
                    ));
                }
                for (k, v) in &info.facts {
                    // A value too long for the row wraps in it: a long one
                    // (a note, a name) widened the whole window.
                    crate::settings::label_value_row(ui, &format!("{k}:"), v, 10.5);
                }
            }
    });
    // Whole card clickable: the ℹ slot toggles details, the copy glyph copies
    // triggers, the weight slider handles its own clicks and drags, and a
    // click anywhere else (de)selects the LoRA.
    let resp = inner;
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if info_clicked {
        l.info_open = !l.info_open;
        if l.info_open && l.info.is_none() && picker_host().is_none() {
            l.info = Some(read_lora_info(&loras_dir.join(&l.file)));
        }
    }
    if copy_clicked && let Some(info) = &l.info {
        let _ = arboard::Clipboard::new().and_then(|mut c| c.set_text(info.triggers.join(", ")));
    }
    // A click in the weight row's gaps (beside the pill) isn't a (de)select.
    if resp.clicked() && !resp.interact_pointer_pos().is_some_and(|p| slider_rect.is_some_and(|r| r.contains(p))) {
        l.selected = !l.selected;
    }

    // Right-click menu (same Apple styling as the image viewer's): pick a
    // custom preview image, or delete the LoRA file (confirmed by the caller).
    let mut want_thumb = false;
    let mut want_delete = false;
    egui::Popup::context_menu(&resp)
        .frame(crate::zoom::menu_frame())
        .show(|ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            if crate::zoom::menu_item(ui, egui::include_image!("../icons/image.svg"), "Set Thumbnail…") {
                want_thumb = true;
                ui.close();
            }
            // A host's LoRA is its owner's to delete, not this PC's.
            if picker_host().is_none() {
                crate::zoom::menu_sep(ui);
                if crate::zoom::menu_item(ui, egui::include_image!("../icons/delete.svg"), "Delete LoRA…") {
                    want_delete = true;
                    ui.close();
                }
            }
        });
    if want_thumb
        && let Some(src) = rfd::FileDialog::new()
            .add_filter("Images", &["png", "jpg", "jpeg", "webp", "gif", "bmp"])
            .pick_file()
    {
        set_lora_thumbnail(l, tdir, &src);
    }
    want_delete
}

/// Make the picture at `src` a LoRA's preview (a GIF also its animation).
fn set_lora_thumbnail(l: &mut LoraEntry, tdir: &Path, src: &Path) {
    // The thumb cache stores the raw image bytes ({stem}.img) and decodes
    // them on load — so the picked file's bytes are stored as-is, after a
    // decode check so a broken image can't wedge the card in "missing".
    let stem = l.file.trim_end_matches(".safetensors");
    if let Ok(bytes) = std::fs::read(src)
        && crate::civitai::decode_thumb(&bytes, 16).is_some()
    {
        let _ = std::fs::create_dir_all(tdir);
        let _ = std::fs::write(tdir.join(format!("{stem}.img")), &bytes);
        let _ = std::fs::remove_file(tdir.join(format!("{stem}.none")));
        // A picked GIF also becomes the animated preview; any other format
        // replaces (and stops) a previously auto-generated animation.
        let is_gif = src.extension().is_some_and(|x| x.eq_ignore_ascii_case("gif"));
        let gif = tdir.join(format!("{stem}.gif"));
        if is_gif {
            let _ = std::fs::write(&gif, &bytes);
        } else {
            let _ = std::fs::remove_file(&gif);
        }
        ANIM_CACHE.lock().unwrap().remove(stem); // decode the new file fresh
        l.anim = None;
        l.anim_missing = false;
        l.thumb = None; // reload from the new bytes next frame
        l.thumb_missing = false;
    }
}

/// The tallest the negative prompt's text box gets before it scrolls inside
/// (about twelve lines) — the popup then still fits the smallest app window.
const NEGATIVE_BOX_MAX_H: f32 = 200.0;

/// Negative-prompt editor popup (opened from the "+" menu). The text edits
/// `state.negative` live, so closing the popup keeps whatever was typed — there's
/// no explicit Save. Applied to the workflow's negative encoder at generation.
/// Styled like the LoRA / Embeddings pickers: icon title row, muted caption, a
/// rounded input well, and an accent Done button (which is also how it closes).
fn negative_popup(ctx: &egui::Context, state: &mut GenerateState) {
    use crate::PopupPlacement;
    egui::Window::new("")
        .id(egui::Id::new("gen_negative_popup"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .placed_centered(ctx)
        .frame(crate::settings::fresh_window_frame())
        .show(ctx, |ui| {
            // Only the top strip drags the popup — not stray drags on the body.
            crate::popup_drag_strip(ui, 30.0);
            ui.set_width(380.0);
            let radius = CornerRadius::same(10);
            {
                let v = ui.visuals_mut();
                v.widgets.inactive.corner_radius = radius;
                v.widgets.hovered.corner_radius = radius;
                v.widgets.active.corner_radius = radius;
            }

            // Title row (matches the LoRA / Embeddings pickers): icon + title.
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.add(
                    egui::Image::new(egui::include_image!("../icons/edit.svg"))
                        .fit_to_exact_size(egui::vec2(20.0, 20.0))
                        .tint(TEXT()),
                );
                ui.heading(RichText::new("Negative prompt").color(TEXT()).strong().size(17.0));
            });
            ui.add_space(6.0);
            ui.label(
                RichText::new("What to avoid in the image. Saved as you type.")
                    .color(MUTED())
                    .size(11.5),
            );
            ui.add_space(12.0);

            // The editor, as Text to Image's prompt box in the right panel has
            // it: the same sunk well, hairline edge, round corners and text
            // face. Edits land straight in state.negative (live save).
            egui::Frame::new()
                .fill(crate::tag_manager::well())
                .corner_radius(CornerRadius::same(22))
                .stroke(egui::Stroke::new(1.0_f32, crate::settings::hairline()))
                .inner_margin(Margin { left: 18, right: 8, top: 14, bottom: 14 })
                .show(ui, |ui| {
                    // Grows with the text up to NEGATIVE_BOX_MAX_H, then
                    // scrolls inside: a long negative prompt made the window
                    // taller than the app, its title and buttons out of reach.
                    egui::ScrollArea::vertical()
                        .id_salt("gen_negative_text")
                        .max_height(NEGATIVE_BOX_MAX_H)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            // Keep scrolling while a text selection is dragged past the edge.
                            crate::drag_select_autoscroll(ui);
                            let font = crate::tag_manager::medium(15.0);
                            // (The hint is set in the box's face too: left to
                            // itself it takes the app's body text.)
                            let hint = RichText::new("blurry, low quality, watermark, extra fingers…")
                                .font(font.clone())
                                .color(crate::tag_manager::faint());
                            let out = egui::TextEdit::multiline(&mut state.negative)
                                .font(font)
                                // Explicit: the Light theme's widget text is
                                // white (for its blue buttons).
                                .text_color(TEXT())
                                .hint_text(hint)
                                .frame(egui::Frame::NONE)
                                .margin(Margin::ZERO)
                                .desired_width(ui.available_width() - 10.0)
                                .desired_rows(6)
                                .show(ui);
                            // Spell-check the negative prompt too (right-click suggestions).
                            crate::spellcheck::attach(ui, &out, &mut state.negative, &mut state.neg_spell);
                        });
                });

            ui.add_space(12.0);
            ui.horizontal(|ui| {
                if !state.negative.trim().is_empty() {
                    let clear = egui::Button::new(RichText::new("Clear").color(TEXT()).size(12.0)).corner_radius(crate::PILL);
                    if ui.add_sized(egui::vec2(74.0, 30.0), clear).clicked() {
                        state.negative.clear();
                    }
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let done = egui::Button::new(RichText::new("Done").color(Color32::WHITE).strong()).fill(ACCENT1()).corner_radius(crate::PILL);
                    if ui.add_sized(egui::vec2(90.0, 30.0), done).clicked() {
                        state.show_negative_popup = false;
                    }
                });
            });
        });
}

/// installed LoRA.
fn lora_popup(ctx: &egui::Context, state: &mut GenerateState) {
    use crate::PopupPlacement;
    egui::Window::new("")
        // "…_fixed": fresh id so the stale auto-size remembered under the old
        // id (from before the constant-height layout) can't keep the window big.
        .id(egui::Id::new("zimage_lora_popup_fixed"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .placed_centered(ctx)
        .frame(crate::settings::fresh_window_frame())
        .show(ctx, |ui| {
            // Only the top strip drags the popup — not stray drags on the body.
            crate::popup_drag_strip(ui, 30.0);
            ui.set_width(380.0);
            let radius = CornerRadius::same(10);
            {
                let v = ui.visuals_mut();
                v.widgets.inactive.corner_radius = radius;
                v.widgets.hovered.corner_radius = radius;
                v.widgets.active.corner_radius = radius;
            }

            // Title row (matches the Find Issues / Backup popups): icon + title +
            // a Refresh action and a close ✕.
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.add(
                    egui::Image::new(egui::include_image!("../icons/lora.svg"))
                        .fit_to_exact_size(egui::vec2(20.0, 20.0))
                        .tint(TEXT()),
                );
                ui.heading(RichText::new("LoRAs").color(TEXT()).strong().size(17.0));
                // While the background fetch is pulling Civitai previews, show a
                // spinning download glyph so it's clear thumbnails are loading.
                if lora_thumbs_fetching() {
                    ui.add_space(4.0);
                    fetch_indicator(ui);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    // One-shot spin animation: 0.5s ease-out single turn on click.
                    let spin = match state.lora_refresh_spin {
                        Some(start) => {
                            let t = start.elapsed().as_secs_f32() / 0.5;
                            if t >= 1.0 {
                                state.lora_refresh_spin = None;
                                0.0
                            } else {
                                ui.ctx().request_repaint();
                                let ease = 1.0 - (1.0 - t).powi(3); // ease-out
                                ease * std::f32::consts::TAU
                            }
                        }
                        None => 0.0,
                    };
                    if ui
                        .add(egui::Button::image(
                            egui::Image::new(egui::include_image!("../icons/refresh.svg"))
                                .fit_to_exact_size(egui::vec2(20.0, 20.0))
                                .rotate(spin, egui::Vec2::splat(0.5))
                                .tint(icon_tint(TEXT())),
                        ).frame(false).sense(egui::Sense::click_and_drag()))
                        .on_hover_text("Refresh")
                        .clicked()
                    {
                        state.lora_refresh_spin = Some(std::time::Instant::now());
                        if state.remote_host.is_some() {
                            refetch_catalog();
                        }
                        refresh_loras(state, ui.ctx());
                    }
                });
            });
            ui.add_space(14.0);

            // LoRAs for this tab's model family are listed first (unknowns are
            // offered too — they may just lack metadata). Those for other models
            // stay hidden until the "Show for other models" switch below is
            // ticked, then appear under a divider, flagged with a coloured
            // base-family dot.
            let family = state.family;
            let loras_dir = comfy_base().join("ComfyUI").join("models").join("loras");
            // Apply any bases the background sniffer resolved since last frame,
            // and re-arm this frame's thumbnail-decode budget.
            if state.loras.iter().any(|l| !l.sniffed) {
                let cache = SNIFF_CACHE.lock().unwrap();
                for l in state.loras.iter_mut().filter(|l| !l.sniffed) {
                    if let Some(b) = cache.get(&loras_dir.join(&l.file)) {
                        l.base = *b;
                        l.sniffed = true;
                    }
                }
            }
            THUMB_DECODE_BUDGET.store(3, Ordering::Relaxed);
            let shown = state.loras.iter().filter(|l| l.base.matches(family)).count();
            let hidden = state.loras.len() - shown;
            let show_other = state.show_other_loras;
            let mut delete_req: Option<String> = None;
            // Push the scrollbar into the popup's margin so it rides the
            // window edge instead of sitting on the LoRA cards. The list region
            // is a fixed 360 tall (auto_shrink off) and the empty-state messages
            // render INSIDE it, so the popup height never changes.
            const SCROLL_GUTTER: f32 = 12.0;
            let mut scroll_ui = crate::edge_scroll_ui(ui, SCROLL_GUTTER);
            egui::ScrollArea::vertical().max_height(360.0).auto_shrink([false, false]).show(&mut scroll_ui, |ui| {
                ui.set_max_width(ui.available_width() - SCROLL_GUTTER);
                let tdir = lora_thumbs_dir();
                if state.loras.is_empty() {
                    ui.label(
                        RichText::new("No LoRAs found. Drop .safetensors files into models/loras/.")
                            .color(MUTED())
                            .size(12.0),
                    );
                } else if shown == 0 {
                    ui.label(
                        RichText::new(format!("No {} LoRAs found.", family.title()))
                            .color(MUTED())
                            .size(12.0),
                    );
                    ui.add_space(6.0);
                }
                for l in state.loras.iter_mut().filter(|l| l.base.matches(family)) {
                    if lora_row(ui, l, &loras_dir, &tdir, false) {
                        delete_req = Some(l.file.clone());
                    }
                }
                if hidden > 0 && show_other {
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(format!("FOR OTHER MODELS ({hidden})"))
                            .color(MUTED())
                            .strong()
                            .size(11.0),
                    );
                    ui.add_space(6.0);
                    for l in state.loras.iter_mut().filter(|l| !l.base.matches(family)) {
                        if lora_row(ui, l, &loras_dir, &tdir, true) {
                            delete_req = Some(l.file.clone());
                        }
                    }
                }
            });
            crate::edge_scroll_done(ui, &scroll_ui, SCROLL_GUTTER);
            if delete_req.is_some() {
                state.lora_delete_confirm = delete_req;
            }
            // Constant-height slot for the "show others" switch row — reserved
            // even when there's nothing to toggle, so the popup height matches
            // the embeddings picker exactly and never shifts.
            ui.add_space(6.0);
            fixed_height_slot(ui, SHOW_OTHER_SLOT_H, |ui| {
                    if hidden > 0 {
                        crate::settings::row(
                            ui,
                            &format!("Show for other models ({hidden})"),
                            Some("Architecture-bound — they usually have no effect on this model."),
                            |ui| {
                        crate::settings::switch(ui, &mut state.show_other_loras);
                        // Only once the others are revealed: a warning glyph that
                        // pops a disclaimer about cross-architecture LoRAs.
                        if state.show_other_loras {
                            let warn = ui
                                .add(
                                    egui::Image::new(egui::include_image!("../icons/warning.svg"))
                                        .fit_to_exact_size(egui::vec2(16.0, 16.0))
                                        .tint(Color32::from_rgb(235, 150, 45))
                                        .sense(egui::Sense::click()),
                                )
                                .on_hover_text("Why these may not work");
                            if warn.hovered() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            egui::Popup::from_toggle_button_response(&warn)
                                .align(egui::RectAlign::TOP_START)
                                .width(300.0)
                                .gap(6.0)
                                .frame(window_frame())
                                .show(|ui| {
                                    ui.label(RichText::new("Heads up").color(TEXT()).strong().size(12.5));
                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new(
                                            "LoRAs are tied to a model's architecture. One trained \
                                             for another base (SD 1.5, SDXL, Z-Image, …) won't apply \
                                             to this model — ComfyUI loads it but none of its weights \
                                             match, so it has no effect on the image (you'll just see \
                                             \"lora key not loaded\" warnings in the log).\n\nThey're \
                                             shown here only so you can pick one you know is \
                                             mislabelled.",
                                        )
                                        .color(MUTED())
                                        .size(11.0),
                                    );
                                });
                        }
                            },
                        );
                    }
            });

            ui.add_space(10.0);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let done = egui::Button::new(RichText::new("Done").color(Color32::WHITE).strong()).fill(ACCENT1()).corner_radius(crate::PILL);
                if ui.add_sized(egui::vec2(90.0, 30.0), done).clicked() {
                    state.show_lora_popup = false;
                    cancel_lora_thumb_fetch();
                }
            });
        });
}

/// Delete confirmation for a LoRA (right-click → Delete LoRA…): a compact
/// centred modal naming the file — deleting a couple-hundred-MB download by
/// accident would sting.
fn lora_delete_dialog(ctx: &egui::Context, state: &mut GenerateState) {
    if let Some(file) = state.lora_delete_confirm.clone() {
        egui::Window::new("Delete LoRA")
            .id(egui::Id::new("lora_delete_confirm"))
            .title_bar(false)
            .resizable(false)
            .collapsible(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .frame(crate::settings::fresh_window_frame())
            .show(ctx, |ui| {
                ui.set_max_width(280.0);
                ui.vertical_centered(|ui| {
                    ui.add(
                        egui::Image::new(egui::include_image!("../icons/warning.svg"))
                            .fit_to_exact_size(egui::vec2(32.0, 32.0))
                            .tint(Color32::from_rgb(220, 160, 50)),
                    );
                    ui.add_space(8.0);
                    ui.label(RichText::new("Delete this LoRA?").size(15.0).strong().color(TEXT()));
                    ui.add_space(4.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(file.trim_end_matches(".safetensors")).color(MUTED()).size(11.5),
                        )
                        .truncate(),
                    );
                    ui.label(
                        RichText::new("The file is removed from models/loras — this can't be undone.")
                            .color(MUTED())
                            .size(11.0),
                    );
                    ui.add_space(14.0);
                    ui.horizontal(|ui| {
                        let btn_w = 90.0;
                        let gap = 12.0;
                        ui.add_space((ui.available_width() - (btn_w * 2.0 + gap)) / 2.0);
                        ui.spacing_mut().item_spacing.x = gap;
                        if ui.add_sized(egui::vec2(btn_w, 30.0), egui::Button::new("Cancel").corner_radius(crate::PILL)).clicked() {
                            state.lora_delete_confirm = None;
                        }
                        let del = egui::Button::new(RichText::new("Delete").color(Color32::WHITE).strong())
                            .fill(Color32::from_rgb(180, 40, 40))
                            .corner_radius(crate::PILL);
                        if ui.add_sized(egui::vec2(btn_w, 30.0), del).clicked() {
                            let loras_dir = comfy_base().join("ComfyUI").join("models").join("loras");
                            let _ = std::fs::remove_file(loras_dir.join(&file));
                            // Drop its cached thumbnail state too.
                            let stem = file.trim_end_matches(".safetensors");
                            let tdir = lora_thumbs_dir();
                            let _ = std::fs::remove_file(tdir.join(format!("{stem}.img")));
                            let _ = std::fs::remove_file(tdir.join(format!("{stem}.none")));
                            let _ = std::fs::remove_file(tdir.join(format!("{stem}.gif")));
                            ANIM_CACHE.lock().unwrap().remove(stem);
                            state.lora_delete_confirm = None;
                            refresh_loras(state, ui.ctx());
                        }
                    });
                });
            });
    }
}

/// The embeddings (textual-inversion) picker. Mirrors the LoRA popup, but each
/// row inserts an `embedding:<name>` token into the prompt on click (embeddings
/// are prompt tokens, not separate loader nodes). Compatible embeddings list
/// first; off-family ones hide behind a checkbox.
fn embeddings_popup(ctx: &egui::Context, state: &mut GenerateState) {
    use crate::PopupPlacement;
    egui::Window::new("")
        // "…_fixed": fresh id so the stale auto-size remembered under the old
        // id (from before the constant-height layout) can't keep the window big.
        .id(egui::Id::new("embeddings_popup_fixed"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .placed_centered(ctx)
        .frame(crate::settings::fresh_window_frame())
        .show(ctx, |ui| {
            crate::popup_drag_strip(ui, 30.0);
            ui.set_width(380.0);
            let radius = CornerRadius::same(10);
            {
                let v = ui.visuals_mut();
                v.widgets.inactive.corner_radius = radius;
                v.widgets.hovered.corner_radius = radius;
                v.widgets.active.corner_radius = radius;
            }

            // Title row: icon + title + Refresh + close ✕.
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.add(
                    egui::Image::new(egui::include_image!("../icons/extension.svg"))
                        .fit_to_exact_size(egui::vec2(20.0, 20.0))
                        .tint(TEXT()),
                );
                ui.heading(RichText::new("Embeddings").color(TEXT()).strong().size(17.0));
                if embeddings_fetching() {
                    ui.add_space(4.0);
                    fetch_indicator(ui);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    // One-shot 0.5s ease-out spin on click (matches the LoRA popup).
                    let spin = match state.embeddings_refresh_spin {
                        Some(start) => {
                            let t = start.elapsed().as_secs_f32() / 0.5;
                            if t >= 1.0 {
                                state.embeddings_refresh_spin = None;
                                0.0
                            } else {
                                ui.ctx().request_repaint();
                                let ease = 1.0 - (1.0 - t).powi(3);
                                ease * std::f32::consts::TAU
                            }
                        }
                        None => 0.0,
                    };
                    if ui
                        .add(egui::Button::image(
                            egui::Image::new(egui::include_image!("../icons/refresh.svg"))
                                .fit_to_exact_size(egui::vec2(20.0, 20.0))
                                .rotate(spin, egui::Vec2::splat(0.5))
                                .tint(icon_tint(TEXT())),
                        ).frame(false).sense(egui::Sense::click_and_drag()))
                        .on_hover_text("Refresh")
                        .clicked()
                    {
                        state.embeddings_refresh_spin = Some(std::time::Instant::now());
                        if state.remote_host.is_some() {
                            refetch_catalog();
                        }
                        refresh_embeddings(state, ui.ctx());
                    }
                });
            });
            ui.add_space(14.0);

            let family = state.family;
            // Apply any bases the background sniffer resolved since last frame,
            // and re-arm this frame's thumbnail-decode budget.
            if state.embeddings.iter().any(|e| !e.sniffed) {
                let dir = comfy_base().join("ComfyUI").join("models").join("embeddings");
                let cache = SNIFF_CACHE.lock().unwrap();
                for e in state.embeddings.iter_mut().filter(|e| !e.sniffed) {
                    if let Some(b) = cache.get(&dir.join(&e.file)) {
                        e.base = *b;
                        e.sniffed = true;
                    }
                }
            }
            THUMB_DECODE_BUDGET.store(3, Ordering::Relaxed);
            let shown = state.embeddings.iter().filter(|e| e.base.matches(family)).count();
            let hidden = state.embeddings.len() - shown;
            let show_other = state.show_other_embeddings;
            let mut delete_req: Option<String> = None;
            // Push the scrollbar into the popup's margin so it rides the
            // window edge instead of sitting on the embedding cards. The list
            // region is a fixed 360 tall (auto_shrink off) and the empty-state
            // messages render INSIDE it, so the popup height never changes.
            const SCROLL_GUTTER: f32 = 12.0;
            let mut scroll_ui = crate::edge_scroll_ui(ui, SCROLL_GUTTER);
            egui::ScrollArea::vertical().max_height(360.0).auto_shrink([false, false]).show(&mut scroll_ui, |ui| {
                ui.set_max_width(ui.available_width() - SCROLL_GUTTER);
                let tdir = embedding_thumbs_dir();
                if state.embeddings.is_empty() {
                    ui.label(
                        RichText::new("No embeddings found. Drop files into models/embeddings/.")
                            .color(MUTED())
                            .size(12.0),
                    );
                } else if shown == 0 {
                    ui.label(
                        RichText::new(format!("No {} embeddings found.", family.title()))
                            .color(MUTED())
                            .size(12.0),
                    );
                    ui.add_space(6.0);
                }
                for e in state.embeddings.iter_mut().filter(|e| e.base.matches(family)) {
                    if embedding_row(ui, e, &tdir, false) {
                        delete_req = Some(e.file.clone());
                    }
                }
                if hidden > 0 && show_other {
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(format!("FOR OTHER MODELS ({hidden})"))
                            .color(MUTED())
                            .strong()
                            .size(11.0),
                    );
                    ui.add_space(6.0);
                    for e in state.embeddings.iter_mut().filter(|e| !e.base.matches(family)) {
                        if embedding_row(ui, e, &tdir, true) {
                            delete_req = Some(e.file.clone());
                        }
                    }
                }
            });
            crate::edge_scroll_done(ui, &scroll_ui, SCROLL_GUTTER);
            if delete_req.is_some() {
                state.embedding_delete_confirm = delete_req;
            }
            // Constant-height slot for the "show others" switch row — reserved
            // even when there's nothing to toggle, so the popup height matches
            // the LoRA picker exactly and never shifts.
            ui.add_space(6.0);
            fixed_height_slot(ui, SHOW_OTHER_SLOT_H, |ui| {
                    if hidden > 0 {
                        crate::settings::row(
                            ui,
                            &format!("Show for other models ({hidden})"),
                            Some("Architecture-bound — they usually have no effect on this model."),
                            |ui| {
                                crate::settings::switch(ui, &mut state.show_other_embeddings);
                                // Only once the others are revealed: a warning glyph that
                                // pops a disclaimer about cross-architecture embeddings.
                                if state.show_other_embeddings {
                                    let warn = ui
                                        .add(
                                            egui::Image::new(egui::include_image!("../icons/warning.svg"))
                                                .fit_to_exact_size(egui::vec2(16.0, 16.0))
                                                .tint(Color32::from_rgb(235, 150, 45))
                                                .sense(egui::Sense::click()),
                                        )
                                        .on_hover_text("Why these may not work");
                                    if warn.hovered() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                                    }
                                    egui::Popup::from_toggle_button_response(&warn)
                                        .align(egui::RectAlign::TOP_START)
                                        .width(300.0)
                                        .gap(6.0)
                                        .frame(window_frame())
                                        .show(|ui| {
                                            ui.label(RichText::new("Heads up").color(TEXT()).strong().size(12.5));
                                            ui.add_space(4.0);
                                            ui.label(
                                                RichText::new(
                                                    "Embeddings are token vectors sized for a specific \
                                                     text encoder. One made for another base (SD 1.5, \
                                                     SDXL, …) doesn't match this model's encoder, so it \
                                                     has little or no effect on the image.\n\nThey're \
                                                     shown here only so you can pick one you know is \
                                                     mislabelled.",
                                                )
                                                .color(MUTED())
                                                .size(11.0),
                                            );
                                        });
                                }
                            },
                        );
                    }
            });

            ui.add_space(10.0);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let done = egui::Button::new(RichText::new("Done").color(Color32::WHITE).strong()).fill(ACCENT1()).corner_radius(crate::PILL);
                if ui.add_sized(egui::vec2(90.0, 30.0), done).clicked() {
                    state.show_embeddings_popup = false;
                    cancel_embedding_thumb_fetch();
                }
            });
        });
}

/// Delete confirmation for an embedding (right-click → Delete Embedding…):
/// the same compact centred modal as the LoRA one.
fn embedding_delete_dialog(ctx: &egui::Context, state: &mut GenerateState) {
    if let Some(file) = state.embedding_delete_confirm.clone() {
        egui::Window::new("Delete Embedding")
            .id(egui::Id::new("embedding_delete_confirm"))
            .title_bar(false)
            .resizable(false)
            .collapsible(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .frame(crate::settings::fresh_window_frame())
            .show(ctx, |ui| {
                ui.set_max_width(280.0);
                ui.vertical_centered(|ui| {
                    ui.add(
                        egui::Image::new(egui::include_image!("../icons/warning.svg"))
                            .fit_to_exact_size(egui::vec2(32.0, 32.0))
                            .tint(Color32::from_rgb(220, 160, 50)),
                    );
                    ui.add_space(8.0);
                    ui.label(RichText::new("Delete this embedding?").size(15.0).strong().color(TEXT()));
                    ui.add_space(4.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(embed_stem(&file)).color(MUTED()).size(11.5),
                        )
                        .truncate(),
                    );
                    ui.label(
                        RichText::new("The file is removed from models/embeddings — this can't be undone.")
                            .color(MUTED())
                            .size(11.0),
                    );
                    ui.add_space(14.0);
                    ui.horizontal(|ui| {
                        let btn_w = 90.0;
                        let gap = 12.0;
                        ui.add_space((ui.available_width() - (btn_w * 2.0 + gap)) / 2.0);
                        ui.spacing_mut().item_spacing.x = gap;
                        if ui.add_sized(egui::vec2(btn_w, 30.0), egui::Button::new("Cancel").corner_radius(crate::PILL)).clicked() {
                            state.embedding_delete_confirm = None;
                        }
                        let del = egui::Button::new(RichText::new("Delete").color(Color32::WHITE).strong())
                            .fill(Color32::from_rgb(180, 40, 40))
                            .corner_radius(crate::PILL);
                        if ui.add_sized(egui::vec2(btn_w, 30.0), del).clicked() {
                            let dir = comfy_base().join("ComfyUI").join("models").join("embeddings");
                            let _ = std::fs::remove_file(dir.join(&file));
                            // Drop its cached thumbnail state too.
                            let stem = embed_stem(&file);
                            let tdir = embedding_thumbs_dir();
                            let _ = std::fs::remove_file(tdir.join(format!("{stem}.img")));
                            let _ = std::fs::remove_file(tdir.join(format!("{stem}.none")));
                            state.embedding_delete_confirm = None;
                            refresh_embeddings(state, ui.ctx());
                        }
                    });
                });
            });
    }
}

/// One embedding row: the same App Store-style card as [`lora_row`] — leading
/// preview slot, truncated name column, base-family note under the name — with
/// the embedding-specific Positive / Negative pill pair and Weight slider in the
/// name column when selected. A click anywhere else (de)selects it. Right-click
/// offers Set Thumbnail / Delete (delete is confirmed by the caller; returns
/// true when requested).
/// Pick up an embedding's preview from the thumbnails folder once it's there
/// (a few decodes a frame across all of them).
fn pick_up_embedding_preview(ui: &egui::Ui, e: &mut EmbeddingEntry, tdir: &Path) {
    // Pick up a freshly downloaded thumbnail from the cache — at most a few
    // decodes per frame across all rows, so the first open never stalls.
    if e.thumb.is_none() && !e.thumb_missing {
        let stem = embed_stem(&e.file);
        let img = tdir.join(format!("{stem}.img"));
        if img.exists() {
            if take_thumb_decode_budget(ui.ctx()) {
                match std::fs::read(&img).ok().and_then(|b| crate::civitai::decode_thumb(&b, PREVIEW_EDGE)) {
                    Some(ci) => {
                        e.thumb = Some(ui.ctx().load_texture(format!("embed_thumb_{stem}"), ci, Default::default()));
                    }
                    None => e.thumb_missing = true,
                }
            }
        } else if tdir.join(format!("{stem}.none")).exists() {
            e.thumb_missing = true;
        }
    }

}

fn embedding_row(ui: &mut egui::Ui, e: &mut EmbeddingEntry, tdir: &Path, off_family: bool) -> bool {
    let name = embed_stem(&e.file).to_string();

    pick_up_embedding_preview(ui, e, tdir);

    let base = e.base;
    let selected = e.selected;
    let negative = e.negative;
    let thumb = e.thumb.clone();
    // Rects captured so a click on the card can route to the polarity pills
    // (painted, not widgets) instead of toggling selection.
    let mut pos_rect = None;
    let mut neg_rect = None;
    let mut slider_rect = None;

    let inner = lora_card(ui, selected, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            // Leading preview slot — every card gets one (a FIELD well with the
            // extension glyph while no Civitai preview exists) so the names line
            // up in a clean App Store-style list, exactly like the LoRA cards.
            match thumb {
                Some(tex) => {
                    ui.add(
                        egui::Image::new(&tex)
                            .max_height(80.0)
                            .max_width(130.0)
                            .corner_radius(8),
                    );
                }
                None => {
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(96.0, 64.0), egui::Sense::hover());
                    ui.painter().rect_filled(rect, CornerRadius::same(8), FIELD());
                    ui.painter().rect_stroke(
                        rect,
                        CornerRadius::same(8),
                        egui::Stroke::new(1.0_f32, EDGE()),
                        egui::StrokeKind::Inside,
                    );
                    egui::Image::new(egui::include_image!("../icons/extension.svg"))
                        .tint(icon_tint(MUTED()))
                        .paint_at(ui, egui::Rect::from_center_size(rect.center(), egui::vec2(22.0, 22.0)));
                }
            }
            ui.with_layout(Layout::top_down(Align::Min), |ui| {
                ui.set_width(ui.available_width());
                // One-line name, ellipsised so long file names can never widen
                // the card — hover for the full name.
                let col = if selected { TEXT() } else { MUTED() };
                ui.add(egui::Label::new(RichText::new(&name).color(col).size(12.0)).truncate())
                    .on_hover_text(&name);
                // The base-family note sits UNDER the name (a coloured dot +
                // family for off-family embeddings; "base?" when unidentified).
                if off_family {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let (rect, dr) =
                            ui.allocate_exact_size(egui::vec2(8.0, 10.0), egui::Sense::hover());
                        ui.painter().circle_filled(rect.center(), 3.5, base.dot_color());
                        dr.on_hover_text(format!(
                            "Trained for {} — may not work on this model.",
                            base.label()
                        ));
                        ui.label(RichText::new(base.label()).color(base.dot_color()).size(10.0));
                    });
                } else if base == LoraBase::Unknown && e.sniffed {
                    ui.label(RichText::new("base?").color(MUTED()).size(10.0)).on_hover_text(
                        "Couldn't identify this embedding's base model from its file — it may not be made for this model.",
                    );
                }
                if selected {
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        pos_rect = Some(polarity_pill(ui, "Positive", !negative, Color32::from_rgb(70, 160, 90)));
                        neg_rect = Some(polarity_pill(ui, "Negative", negative, Color32::from_rgb(200, 80, 80)));
                    });
                    ui.horizontal(|ui| {
                        ui.set_min_height(crate::slider::HEIGHT);
                        ui.label(RichText::new("Weight").color(MUTED()).size(10.5));
                        let sr = ui.add(
                            PillSlider::new(&mut e.strength, 0.0..=2.0).default_value(DEFAULT_STRENGTH as f64),
                        );
                        slider_rect = Some(sr.rect);
                    });
                }
            });
        });
    });

    let resp = inner;
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if resp.clicked() {
        let p = resp.interact_pointer_pos();
        let hit = |r: Option<egui::Rect>| matches!((p, r), (Some(p), Some(r)) if r.contains(p));
        if hit(slider_rect) {
            // In the weight row's gaps (the slider takes its own clicks).
        } else if hit(pos_rect) {
            e.selected = true;
            e.negative = false;
        } else if hit(neg_rect) {
            e.selected = true;
            e.negative = true;
        } else {
            e.selected = !e.selected;
        }
    }

    // Right-click menu (same Apple styling as the LoRA cards): pick a custom
    // preview image, or delete the embedding file (confirmed by the caller).
    let mut want_thumb = false;
    let mut want_delete = false;
    egui::Popup::context_menu(&resp)
        .frame(crate::zoom::menu_frame())
        .show(|ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            if crate::zoom::menu_item(ui, egui::include_image!("../icons/image.svg"), "Set Thumbnail…") {
                want_thumb = true;
                ui.close();
            }
            // A host's embedding is its owner's to delete, not this PC's.
            if picker_host().is_none() {
                crate::zoom::menu_sep(ui);
                if crate::zoom::menu_item(ui, egui::include_image!("../icons/delete.svg"), "Delete Embedding…") {
                    want_delete = true;
                    ui.close();
                }
            }
        });
    if want_thumb
        && let Some(src) = rfd::FileDialog::new()
            .add_filter("Images", &["png", "jpg", "jpeg", "webp", "gif", "bmp"])
            .pick_file()
    {
        set_embedding_thumbnail(e, tdir, &src);
    }
    want_delete
}

/// Make the picture at `src` an embedding's preview.
fn set_embedding_thumbnail(e: &mut EmbeddingEntry, tdir: &Path, src: &Path) {
    // The thumb cache stores the raw image bytes ({stem}.img) and decodes
    // them on load — so the picked file's bytes are stored as-is, after a
    // decode check so a broken image can't wedge the card in "missing".
    let stem = embed_stem(&e.file);
    if let Ok(bytes) = std::fs::read(src)
        && crate::civitai::decode_thumb(&bytes, 16).is_some()
    {
        let _ = std::fs::create_dir_all(tdir);
        let _ = std::fs::write(tdir.join(format!("{stem}.img")), &bytes);
        let _ = std::fs::remove_file(tdir.join(format!("{stem}.none")));
        e.thumb = None; // reload from the new bytes next frame
        e.thumb_missing = false;
    }
}

/// Draw a small rounded "Positive"/"Negative" pill (active = filled with `accent`,
/// inactive = faint). Returns its rect for the parent card's click hit-testing.
fn polarity_pill(ui: &mut egui::Ui, text: &str, active: bool, accent: Color32) -> egui::Rect {
    let font = egui::FontId::proportional(11.0);
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(text.to_string(), font, if active { Color32::WHITE } else { MUTED() }));
    let pad = egui::vec2(10.0, 4.0);
    let (rect, _) = ui.allocate_exact_size(galley.size() + pad * 2.0, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let fill = if active { accent } else { PANEL().gamma_multiply(1.4) };
        ui.painter().rect_filled(rect, CornerRadius::same(9), fill);
        if !active {
            ui.painter().rect_stroke(rect, CornerRadius::same(9), egui::Stroke::new(1.0_f32, EDGE()), egui::StrokeKind::Inside);
        }
        ui.painter().galley(rect.min + pad, galley, Color32::WHITE);
    }
    rect
}

fn window_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(FLOAT())
        .corner_radius(CornerRadius::same(16))
        .inner_margin(Margin::same(18))
        .stroke(egui::Stroke::new(1.0_f32, EDGE()))
        .shadow(egui::epaint::Shadow {
            offset: [0, 6],
            blur: 22,
            spread: 0,
            color: Color32::from_black_alpha(150),
        })
}

/// True once ComfyUI's source is present (a rough "installed" check).
fn is_installed() -> bool {
    #[cfg(test)]
    if let Some(installed) = INSTALLED_FOR_TEST.get() {
        return installed;
    }
    comfy_base().join("ComfyUI").join("main.py").exists()
}

#[cfg(test)]
thread_local! {
    /// What [`is_installed`] answers in a test that sets it, whatever the
    /// machine running the tests has on disk.
    static INSTALLED_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// A test says whether a view's model is on disk, in place of looking.
    static DOWNLOADED_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A ComfyUI version ("0.29.4") older than `major.minor`. One that can't be
/// read isn't called old.
fn comfy_older_than(version: &str, (major, minor): (u32, u32)) -> bool {
    let mut parts = version.trim().trim_start_matches('v').split('.').map(|p| p.parse::<u32>());
    match (parts.next(), parts.next()) {
        (Some(Ok(a)), Some(Ok(b))) => (a, b) < (major, minor),
        _ => false,
    }
}

/// The installed ComfyUI version, read from its `comfyui_version.py`
/// (`__version__ = "x.y.z"`). `None` if not installed or unparsable.
pub fn comfyui_installed_version() -> Option<String> {
    let text = std::fs::read_to_string(comfy_base().join("ComfyUI").join("comfyui_version.py")).ok()?;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("__version__") {
            // grab the contents of the first quoted string on the line
            let bytes = line.as_bytes();
            if let Some(q1) = line.find(['"', '\'']) {
                let quote = bytes[q1];
                if let Some(rel) = line[q1 + 1..].bytes().position(|b| b == quote) {
                    return Some(line[q1 + 1..q1 + 1 + rel].to_string());
                }
            }
        }
    }
    None
}

/// Re-download ComfyUI and refresh the code in place, preserving the user's
/// `models/`, `custom_nodes/`, `user/`, `input/`, and `output/` dirs, then
/// re-install requirements. `tag` is the release to install (the one the update
/// check offered — a hotfix can live on a release branch, so master would still
/// be the older version); without one, master. Returns true on success. Runs on
/// a worker thread; all progress goes through `send`. The running server (if
/// any) is stopped first so its files aren't locked on Windows.
pub fn update_comfyui(tag: Option<&str>, send: &dyn Fn(String)) -> bool {
    let base = comfy_base();
    let comfy = base.join("ComfyUI");
    if !comfy.join("main.py").exists() {
        send("ERROR: ComfyUI isn't installed yet — run Setup Requirements first.".into());
        return false;
    }
    let Some(_install) = InstallGuard::acquire() else {
        send("ERROR: a ComfyUI Setup or drag-drop import is still running — update once it finishes.".into());
        return false;
    };

    // Stop the bundled server so its source files aren't held open while we copy.
    if let Ok(mut guard) = SERVER.lock()
        && let Some(mut child) = guard.take() {
            send("== Stopping ComfyUI server…".into());
            let _ = child.kill();
            let _ = child.wait();
        }

    // Only a plain tag name goes into the URL.
    let tag = tag.filter(|t| !t.is_empty() && t.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)));
    let url = match tag {
        Some(t) => {
            send(format!("== Downloading ComfyUI {t}…"));
            format!("https://github.com/comfyanonymous/ComfyUI/archive/refs/tags/{t}.zip")
        }
        None => {
            send("== Downloading latest ComfyUI…".into());
            COMFYUI_ZIP.to_string()
        }
    };
    let zip = base.join("comfyui_update.zip");
    if let Err(e) = download(&url, &zip, send) {
        send(format!("ERROR: download failed: {e}"));
        return false;
    }
    // Extract to a temp dir so we can copy the code over selectively.
    let tmp = base.join("comfyui_update_tmp");
    let _ = std::fs::remove_dir_all(&tmp);
    if let Err(e) = unzip(&zip, &tmp) {
        send(format!("ERROR: extract failed: {e}"));
        let _ = std::fs::remove_file(&zip);
        return false;
    }
    let _ = std::fs::remove_file(&zip);
    // The archive's one top-level folder (ComfyUI-master, ComfyUI-0.42.1…).
    let src = std::fs::read_dir(&tmp)
        .ok()
        .and_then(|mut d| d.find_map(|e| e.ok().map(|e| e.path()).filter(|p| p.join("main.py").exists())));
    let Some(src) = src else {
        send("ERROR: unexpected archive layout — aborting.".into());
        let _ = std::fs::remove_dir_all(&tmp);
        return false;
    };

    // Copy the fresh code over the install, but never touch the user's data dirs
    // (downloaded models, installed nodes, generated outputs).
    const KEEP: &[&str] = &["models", "custom_nodes", "user", "input", "output"];
    send("== Updating ComfyUI files…".into());
    if let Err(e) = copy_tree_skip(&src, &comfy, KEEP) {
        send(format!("ERROR: copy failed: {e}"));
        let _ = std::fs::remove_dir_all(&tmp);
        return false;
    }
    let _ = std::fs::remove_dir_all(&tmp);

    // Requirements may have changed between versions; refresh them.
    let py = if cfg!(windows) {
        base.join("python").join("python.exe")
    } else {
        base.join("python").join("bin").join("python3")
    };
    let py = py.to_string_lossy().to_string();
    let req = comfy.join("requirements.txt");
    if req.exists() {
        send("== Updating ComfyUI requirements…".into());
        let _ = pip_retry(&base, &py, &["-m", "pip", "install", "-r", &req.to_string_lossy()], send);
    }
    match comfyui_installed_version() {
        Some(v) => {
            if let Some(t) = tag
                && t.trim_start_matches('v') != v
            {
                send(format!("WARNING: {t} was downloaded, but it reports version {v}."));
            }
            send(format!("== ComfyUI updated to {v}. It will relaunch on the next generation."))
        }
        None => send("== ComfyUI updated. It will relaunch on the next generation.".into()),
    }
    true
}

/// Recursively copy `src` into `dst`, overwriting, but skip any top-level entry
/// whose name is in `skip_top` (case-insensitive). Used to refresh ComfyUI's code
/// without clobbering the user's data dirs.
fn copy_tree_skip(src: &Path, dst: &Path, skip_top: &[&str]) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        if skip_top.iter().any(|s| s.eq_ignore_ascii_case(&name.to_string_lossy())) {
            continue;
        }
        let (from, to) = (entry.path(), dst.join(&name));
        if from.is_dir() {
            copy_tree(&from, &to)?;
        } else {
            std::fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

/// Recursively copy `src` into `dst`, overwriting existing files.
fn copy_tree(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let (from, to) = (entry.path(), dst.join(entry.file_name()));
        if from.is_dir() {
            copy_tree(&from, &to)?;
        } else {
            std::fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

/// Render the Generate view into the right panel. `current_image` is the
/// browser's selected file, used as the source for LTX image-to-video (None for
/// the image families).
pub fn show(ui: &mut egui::Ui, state: &mut GenerateState, current_image: Option<&Path>) {
    // Text to Image has its own layout; what follows is the video Directors'.
    if !state.family.is_video() {
        image_view::show(ui, state);
        return;
    }
    // The whole view is one scrollable column. Normally everything fits exactly
    // (the prompt box is stretched so the Log row — and the log console while
    // open — bottoms out at the panel edge); the scroll area is the fallback
    // for short windows where the prompt's minimum height pushes content past
    // the edge.
    let panel_h = ui.available_height();
    // Push the scrollbar into the card's right margin so it rides the panel
    // edge instead of sitting on the controls (same treatment as the gallery).
    const SCROLL_GUTTER: f32 = 12.0;
    let mut scroll_ui = crate::edge_scroll_ui(ui, SCROLL_GUTTER);
    egui::ScrollArea::vertical()
        .id_salt(state.family.title()) // per-tab scroll position
        .auto_shrink([false, false])
        .show(&mut scroll_ui, |ui| {
            ui.set_max_width(ui.available_width() - SCROLL_GUTTER);
            show_inner(ui, state, panel_h, current_image)
        });
}

/// The view body. `fill_h` is the panel height to fill: the prompt box
/// stretches so the content below it ends exactly at that height.
fn show_inner(ui: &mut egui::Ui, state: &mut GenerateState, fill_h: f32, current_image: Option<&Path>) {
    let top_y = ui.cursor().min.y;
    sync_remote(state, ui.ctx());
    drain_runner(state, ui.ctx());

    // --- Header (title + status + orb), mirroring Pixal3D. ---
    egui::Frame::new()
        .fill(PANEL())
        .stroke(egui::Stroke::new(1.0_f32, EDGE()))
        .corner_radius(CornerRadius::same(18))
        .inner_margin(Margin::symmetric(12, 6))
        .show(ui, |ui| {
            ui.set_height(40.0);
            ui.horizontal_centered(|ui| {
                {
                    // A dropdown to switch model within this group — Text-to-Video
                    // (LTX / Wan) for the video Directors, Text-to-Image (SDXL /
                    // Anima / Flux / Z-Image) otherwise — with an arrow glyph to the
                    // left of the model name.
                    let options: &[GenFamily] = if state.family.is_video() {
                        &GenFamily::VIDEO
                    } else {
                        &[GenFamily::Sdxl, GenFamily::Anima, GenFamily::Krea2, GenFamily::Flux, GenFamily::ZImage]
                    };
                    // The Settings window's dropdown pill and list.
                    crate::settings::pill_combo(ui, "family_menu", 170.0, state.family.title(), |ui| {
                        for &fam in options {
                            if crate::settings::dropdown_option(ui, fam.title(), None, None, state.family == fam).clicked() {
                                if state.family != fam {
                                    state.family_switch = Some(fam);
                                }
                                ui.close();
                            }
                        }
                    });
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let warming = warming_status(state, ui.ctx());
                    let color = if state.status_err {
                        RED
                    } else if warming.is_some() {
                        WARMING
                    } else if state.running {
                        ACCENT1()
                    } else {
                        GREEN
                    };
                    // The text keeps to the room the dropdown and the orb
                    // (30 + the 6 before it) leave it.
                    let orb_room = 36.0 + ui.spacing().item_spacing.x;
                    let status = warming.as_deref().unwrap_or(&state.status);
                    crate::settings::header_status(ui, status, color, orb_room);
                    ui.add_space(6.0);
                    state.orb.set_state(if state.status_err {
                        crate::ai_orb::OrbState::Error
                    } else if state.running {
                        crate::ai_orb::OrbState::Thinking
                    } else {
                        crate::ai_orb::OrbState::Idle
                    });
                    state.orb.show(ui, 30.0, warming.is_some().then_some(WARMING));
                });
            });
        });

    ui.add_space(8.0);

    // --- Setup row (or, on a Link host, where the job runs). ---
    if let Some(host) = state.remote_host.clone() {
        ui.horizontal(|ui| {
            ui.set_min_height(28.0);
            // The note first, so it keeps its place at the right; the PC's
            // name has what's left and is cut short there (a long name ran
            // under the note and off the panel).
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let txt = match &state.remote_catalog {
                    None if catalog_error().is_some() => "Couldn't get its models",
                    None => "Checking its models…",
                    Some(c) if !c.installed => "Generation isn't set up there",
                    Some(_) => "Its GPU and models",
                };
                ui.label(RichText::new(txt).color(MUTED()).size(11.0));
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(RichText::new(format!("Runs on {host}")).color(TEXT()).strong().size(12.5))
                            .truncate(),
                    )
                    .on_hover_text("Settings → Link: this PC uses that PC's GPU and models");
                });
            });
        });
    } else {
        ui.horizontal(|ui| {
            let setup = egui::Button::new(RichText::new("Setup Requirements").color(Color32::WHITE))
                .fill(Color32::from_rgb(96, 99, 105))
                .corner_radius(crate::PILL);
            if ui.add_enabled_ui(!state.running, |ui| ui.add_sized(egui::vec2(150.0, 28.0), setup)).inner.clicked() {
                start_setup(state, ui.ctx());
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let txt = if is_installed() { "Installed" } else { "NVIDIA or recent AMD GPU required" };
                ui.label(RichText::new(txt).color(MUTED()).size(11.0));
            });
        });
    }

    ui.add_space(8.0);

    // (The model picker sits inside the prompt box footer, next to the send
    // icon; Z-Image's LoRA picker is in the + menu there.)
    if state.model.gated() && state.remote_host.is_none() {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label(RichText::new("HF token (dev is gated)").color(MUTED()).size(11.0));
            ui.add(
                egui::Image::new(egui::include_image!("../icons/info.svg"))
                    .fit_to_exact_size(egui::vec2(14.0, 14.0))
                    .tint(icon_tint(MUTED())),
            )
            .on_hover_ui(|ui| {
                ui.set_max_width(260.0);
                ui.label("Flux dev is a gated model: accept its license on Hugging Face and paste a token.");
                crate::arrow_link(ui, "Manage tokens", "https://huggingface.co/settings/tokens", None);
            });
            let resp = crate::settings::pill_field(
                ui,
                f32::INFINITY,
                egui::TextEdit::singleline(&mut state.hf_token).password(true),
            );
            if resp.lost_focus() {
                crate::pixal3d::save_hf_token(&state.hf_token);
            }
        });
    }

    popups(ui.ctx(), state);

    ui.add_space(10.0);

    let drag_over_prompt = dragging_over_prompt(ui, state);

    // --- Prompt (stretched to the panel; long text scrolls inside). ---
    // Header row: "Prompt" on the left; on the right, the drag-and-drop import
    // hint while a file is over the box, otherwise the "custom nodes added /
    // being used" status from the last import.
    ui.horizontal(|ui| {
        ui.label(RichText::new("Prompt").color(MUTED()).size(12.0));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if drag_over_prompt {
                ui.label(RichText::new("Drop to import prompt + install its tools").color(DROP_BLUE).size(12.0));
            } else if state.running {
                // While installing/generating, show the live status.
                if let Some(s) = &state.nodes_status {
                    ui.label(RichText::new(s).color(DROP_BLUE).size(12.0));
                }
            } else if state.imported_workflow.is_some() {
                // Persistent indicator: Generate will run the dropped workflow.
                ui.label(RichText::new("⚡ Custom nodes active — using imported workflow").color(GREEN).size(12.0))
                    .on_hover_text("Generate runs the dropped image's own ComfyUI graph (custom nodes and all).\nClear it from the + menu to use the built-in pipeline.");
            } else if let Some(s) = &state.nodes_status {
                ui.label(RichText::new(s).color(GREEN).size(12.0));
            }
        });
    });
    ui.add_space(2.0);
    // Both Flux and Z-Image dress the prompt box in the "Details & Actions" panel
    // styling (PANEL fill, rounded-22 corners, faint edge). No drop shadow: the
    // panel's shadow paints below the box and isn't clickable, which made the
    // textbox feel like you had to "click higher" to focus it.
    let prompt_frame = egui::Frame::new()
        .fill(PANEL())
        .corner_radius(CornerRadius::same(22))
        .inner_margin(Margin::same(12))
        .stroke(egui::Stroke::new(1.0_f32, EDGE()));
    // The box stretches downward so the settings + Log row below it (height
    // measured last frame → state.below_h) bottom out exactly at the panel's
    // edge. 24 = the prompt frame's own top+bottom inner margins.
    let prompt_max_h = (fill_h - (ui.cursor().min.y - top_y) - state.below_h - 24.0).max(140.0);
    // A strip at the bottom of the box is reserved for the footer buttons
    // (+ menu / model selector / send) so prompt text never hides under them.
    let btn_strip = 34.0;
    // Enough rows to fill the box's visible height, so a click anywhere inside
    // lands on the text. (egui 0.34 ignores TextEdit::min_size's height — the
    // allocation comes from desired_rows — so the row count is the only lever.)
    let row_h = ui.text_style_height(&egui::TextStyle::Body);
    let prompt_rows = (((prompt_max_h - btn_strip - 4.0) / row_h).floor() as usize).max(4);
    let prompt_resp = prompt_frame
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            egui::ScrollArea::vertical()
                .id_salt("flux_prompt")
                .max_height(prompt_max_h - btn_strip)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    // Keep scrolling while a text selection is dragged past the edge.
                    crate::drag_select_autoscroll(ui);
                    // Video models are very prompt-length-sensitive — nudge toward
                    // long, motion-describing prompts.
                    let hint = if state.family.is_video() {
                        "Describe the scene AND the motion, in a few detailed sentences — video models need long prompts…"
                    } else {
                        "a cinematic photo of…"
                    };
                    let out = egui::TextEdit::multiline(&mut state.prompt)
                        .desired_width(f32::INFINITY)
                        .desired_rows(prompt_rows)
                        .frame(egui::Frame::NONE)
                        .hint_text(hint)
                        .show(ui);
                    // Live spell-check: red squiggles + right-click suggestions.
                    crate::spellcheck::attach(ui, &out, &mut state.prompt, &mut state.spell);
                });
            {
                // Footer buttons pinned inside the box's bottom corners.
                // Allocate an exact-height strip: a bare `with_layout` here would
                // claim all remaining height (unbounded inside the outer scroll
                // area) and balloon the prompt box to thousands of pixels.
                ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), 28.0), Layout::left_to_right(Align::Center), |ui| {
                    // "+" menu in the bottom-LEFT corner (flips to an × while
                    // open) — home of the LoRA picker and future tools.
                    add_menu(ui, state, true);

                    // Send / stop pinned to the bottom-RIGHT corner, with the
                    // compact model selector to their left.
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        send_or_stop(ui, state, current_image);
                        ui.add_space(2.0);
                        model_selector(ui, state);
                    });
                });
            }
        });
    let after_prompt_y = ui.cursor().min.y;

    prompt_drop(ui, state, prompt_resp.response.rect, drag_over_prompt);

    ui.add_space(8.0);

    // --- Settings. ---
    slider(ui, "Steps", &mut state.steps, 1..=50, state.model.default_steps() as f64);
    if state.family.has_guidance() {
        slider(ui, "Guidance (CFG)", &mut state.cfg, 1.0..=8.0, state.model.default_cfg() as f64);
    }
    // Video families (LTX / Wan): length + frame rate, grouped with the sliders
    // above the Size / aspect-ratio block. (The text/image-to-video mode toggle
    // sits below the aspect tiles, just above the seed row.)
    if state.family.is_video() {
        slider(ui, "Frames", &mut state.frames, 25..=257, default_frames(state.family) as f64);
        if state.family.fixed_fps().is_none() {
            slider(ui, "FPS", &mut state.fps, 8..=30, DEFAULT_FPS as f64);
        }
    }
    // Resolution: every family uses a single "Size" slider + quick aspect-ratio
    // tiles (square/landscape/portrait) instead of fine Width/Height sliders — the
    // slider scales every preset live, and one click on a tile picks the ratio.
    // The presets are family-aware (see `aspect_dims`) so each model's landscape
    // tile sits on its native, best-looking resolution.
    {
        // The Size slider scales all three presets; recompute the active dims so the
        // current selection tracks the slider live (snapped to the family's grid).
        let mut size = state.size;
        ui.horizontal(|ui| {
            ui.set_min_height(crate::slider::HEIGHT);
            ui.label(RichText::new("Size").color(MUTED()).size(12.0));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add(PillSlider::new(&mut size, 512..=2048).step_by(64.0).default_value(DEFAULT_SIZE as f64));
            });
        });
        if size != state.size {
            state.size = size;
            let idx = aspect_idx(state.width, state.height);
            let (w, h) = aspect_dims(state.family, idx, size);
            state.width = w;
            state.height = h;
        }
        aspect_selector(ui, state);
    }
    // Video families: the text/image-to-video mode toggle, above the seed row.
    if state.family.is_video() {
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().icon_width_inner = 11.0;
            if ui.radio(!state.i2v, "").clicked() {
                state.i2v = false;
            }
            mode_label(ui, "Text", "video");
            ui.add_space(10.0);
            if ui.radio(state.i2v, "").clicked() {
                state.i2v = true;
            }
            mode_label(ui, "Image", "video");
        });
        if state.i2v {
            let txt = match current_image {
                Some(p) if crate::is_video(p) => {
                    "The selected file is a video — select an image to animate.".to_string()
                }
                Some(p) => format!(
                    "Source: {}",
                    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
                ),
                None => "Select an image in the browser to animate.".to_string(),
            };
            ui.label(RichText::new(txt).color(MUTED()).size(11.0));
        }
        ui.add_space(2.0);
    }
    ui.horizontal(|ui| {
        // A radio-style filled dot instead of a checkmark for the toggle.
        // Only the inner dot is enlarged; the outer circle keeps its default size.
        ui.spacing_mut().icon_width_inner = 11.0;
        if ui.radio(state.randomize_seed, "").clicked() {
            state.randomize_seed = !state.randomize_seed;
        }
        ui.label(RichText::new("Randomize seed").color(TEXT()).size(12.0));
    });
    if !state.randomize_seed {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Seed").color(MUTED()).size(12.0));
            ui.add(egui::DragValue::new(&mut state.seed));
        });
    }

    ui.add_space(10.0);

    // Generated images appear in the left browser + centre viewer while this view
    // is open (see ViewerApp::sync_flux_browser).
    if !state.gen_images.is_empty() {
        let noun = if state.family.is_video() { "video" } else { "image" };
        ui.label(
            RichText::new(format!(
                "{} {noun}(s) this session — browse them on the left.",
                state.gen_images.len()
            ))
            .color(MUTED())
            .size(11.0),
        );
        ui.add_space(8.0);
    }

    // --- Log (collapsible). ---
    ui.horizontal(|ui| {
        // SVG disclosure arrow: drop-down when open, right when collapsed.
        // `image_and_text` vertically centres the icon against the label.
        let arrow_src = if state.show_log {
            egui::include_image!("../icons/arrow_drop_down.svg")
        } else {
            egui::include_image!("../icons/arrow_right.svg")
        };
        // Fixed-size pill drawn by hand: the icon + label are painted centered
        // *inside* it, so the pill never moves or resizes with the content (egui's
        // Button auto-sizes to its content, which made it track the text).
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(46.0, 18.0), egui::Sense::click());
        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        if ui.is_rect_visible(rect) {
            let visuals = *ui.style().interact(&resp);
            let txt = visuals.text_color();
            ui.painter().rect(
                rect,
                CornerRadius::same(10), // pill (radius = half the 20px height)
                visuals.weak_bg_fill,
                visuals.bg_stroke,
                egui::StrokeKind::Inside,
            );

            // Lay out the "Log" label, then centre [icon | gap | text] as a group.
            let icon = 14.0_f32;
            let gap = 3.0_f32;
            let galley = ui.painter().layout_no_wrap("Log".to_owned(), egui::FontId::proportional(11.0), txt);
            let content_w = icon + gap + galley.size().x;
            let x0 = rect.center().x - content_w / 1.7;
            let cy = rect.center().y;

            let icon_rect = egui::Rect::from_min_size(egui::pos2(x0, cy - icon / 2.0), egui::vec2(icon, icon));
            egui::Image::new(arrow_src)
                .tint(icon_tint(txt))
                .paint_at(ui, icon_rect);
            ui.painter()
                .galley(egui::pos2(x0 + icon + gap, cy - galley.size().y / 2.0), galley, txt);
        }
        if resp.clicked() {
            state.show_log = !state.show_log;
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            // Flash the icon green (copied) or red (failed) for ~0.9s after a click.
            const COPY_FLASH_SECS: f32 = 0.9;
            let flash_tint = match state.copy_flash {
                Some((when, ok)) if when.elapsed().as_secs_f32() < COPY_FLASH_SECS => {
                    ui.ctx().request_repaint(); // fade out smoothly / clear when done
                    Some(if ok { GREEN } else { RED })
                }
                _ => None,
            };
            let tint = flash_tint.unwrap_or_else(|| icon_tint(MUTED()));
            let copy_icon = egui::Image::new(egui::include_image!("../icons/copy.svg"))
                .fit_to_exact_size(egui::vec2(16.0, 16.0))
                .tint(tint);
            let copy = egui::Button::image(copy_icon).frame(false);
            let tip = match state.copy_flash {
                Some((_, true)) if flash_tint.is_some() => "Copied!",
                Some((_, false)) if flash_tint.is_some() => "Copy failed",
                _ => "Copy the log",
            };
            if ui.add_enabled(!state.log.is_empty(), copy).on_hover_text(tip).clicked() {
                copy_log(state);
            }
        });
    });
    if state.show_log {
        let bg = crate::theme::console_bg();
        egui::Frame::new()
            .fill(bg)
            .corner_radius(CornerRadius::same(22))
            .inner_margin(Margin::same(10))
            .stroke(egui::Stroke::new(1.0_f32, EDGE()))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                // Same fixed-height well as the Gelbooru downloader console:
                // auto_shrink off so it holds its size instead of collapsing
                // to however few lines are logged.
                egui::ScrollArea::vertical()
                    .max_height(120.0)
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        // Keep scrolling while a text selection is dragged past the edge.
                        crate::drag_select_autoscroll(ui);
                        if state.log.is_empty() {
                            ui.label(
                                RichText::new("Log output will appear here.")
                                    .color(MUTED())
                                    .monospace()
                                    .size(12.0),
                            );
                        } else {
                            for l in &state.log {
                                ui.label(RichText::new(l).color(TEXT()).monospace().size(12.0));
                            }
                        }
                    });
            });
    }
    // Remember how tall everything between the prompt box and the panel bottom
    // is — the settings + Log row, plus the log console while it's open — so
    // next frame the prompt stretches (or shrinks) to land it all exactly on
    // the panel's bottom edge. Including the open console here is what keeps
    // it fully on screen instead of overflowing past the edge. Both cursor
    // reads sit one item-spacing past their widget, so the difference needs no
    // correction.
    let below_h = ui.cursor().min.y - after_prompt_y;
    if (below_h - state.below_h).abs() > 0.5 {
        // Sizing settles one frame after a layout change — repaint to get there.
        state.below_h = below_h;
        ui.ctx().request_repaint();
    }
}

/// The status and the orb's colour while a run isn't drawing yet: orange.
const WARMING: Color32 = Color32::from_rgb(240, 150, 40);

/// A run is on its way to its first step — ComfyUI starting, the job being
/// sent, the models loading — rather than generating.
fn warming_up(state: &GenerateState) -> bool {
    const BEFORE: [&str; 8] = [
        "Starting",
        "Warming up",
        "Waiting for ComfyUI",
        "Freeing the graphics card",
        "Restarting ComfyUI",
        "Uploading",
        "Queuing",
        "Sending to",
    ];
    state.running && !state.status_err && BEFORE.iter().any(|b| state.status.starts_with(b))
}

/// The status while a run is [`warming_up`], with how long it has been at
/// it ("Starting ComfyUI… 12s"); the view is drawn again as the seconds go.
fn warming_status(state: &GenerateState, ctx: &egui::Context) -> Option<String> {
    if !warming_up(state) {
        return None;
    }
    let since = state.run_since.elapsed();
    ctx.request_repaint_after(std::time::Duration::from_millis(1000 - u64::from(since.subsec_millis())));
    Some(format!("{} {}s", state.status, since.as_secs()))
}

/// Take in what the background runner has sent since the last frame.
fn drain_runner(state: &mut GenerateState, ctx: &egui::Context) {
    if let Some(rx) = &state.rx {
        let mut finished = false;
        while let Ok(msg) = rx.try_recv() {
            match msg {
                RunnerMsg::Line(line) => state.log.push(line),
                RunnerMsg::Status(s) => state.status = s,
                RunnerMsg::Output(p) => {
                    if let Some(key) = &state.run_thumb_key
                        && !crate::is_video(&p)
                    {
                        image_view::models::keep_first_image(key, &p);
                    }
                    state.last_image = Some(p.clone());
                    state.gen_images.push(p);
                }
                RunnerMsg::Done(ok) => {
                    state.running = false;
                    finished = true;
                    state.status_err = !ok;
                    if DIAG {
                        diag_send_log(state.family.title(), ok, &state.status, &state.log);
                    }
                }
                RunnerMsg::Nodes(s) => state.nodes_status = Some(s),
            }
        }
        if finished {
            state.rx = None;
        }
        if state.running {
            ctx.request_repaint();
        }
    }
}

/// The pop-ups the "+" menu opens, while they're open.
fn popups(ctx: &egui::Context, state: &mut GenerateState) {
    // LoRA selection popup (Z-Image).
    if state.show_lora_popup {
        lora_popup(ctx, state);
    }
    // Embeddings (textual inversion) picker.
    if state.show_embeddings_popup {
        embeddings_popup(ctx, state);
    }
    // Negative-prompt editor.
    if state.show_negative_popup {
        negative_popup(ctx, state);
    }
    // (A delete asked for in either picker — the pop-ups or the text box's
    // lists.)
    lora_delete_dialog(ctx, state);
    embedding_delete_dialog(ctx, state);
}

/// Is a file being dragged over the window right now? On Windows, winit
/// (0.30) doesn't emit cursor-move events during an OS file drag, so the
/// pointer position is unknown/stale — we can't reliably tell *where* over the
/// window the file is. So highlight whenever a file is over the window and the
/// pointer (if known at all) is over the box; the box is the drop target while
/// a generator is open. (Uses last frame's box rect: what's over the box is
/// drawn before this frame's box exists.)
fn dragging_over_prompt(ui: &egui::Ui, state: &GenerateState) -> bool {
    let dragging_files = ui.input(|i| !i.raw.hovered_files.is_empty());
    if dragging_files {
        ui.ctx().request_repaint();
    }
    let hover_pos = ui.input(|i| i.pointer.hover_pos());
    dragging_files && state.prompt_rect.is_none_or(|r| hover_pos.is_none_or(|p| r.contains(p)))
}

/// The prompt box's "+" (an × while its menu is open): the LoRA and
/// embeddings pickers (`pickers`: Text to Image has its own, beside it), the
/// negative prompt, and letting go of an imported workflow.
fn add_menu(ui: &mut egui::Ui, state: &mut GenerateState, pickers: bool) {
    let menu_id = ui.id().with(("add_menu", state.family.title()));
    let open = egui::Popup::is_id_open(ui.ctx(), menu_id);
    let (icon, tip) = if open {
        (egui::include_image!("../icons/close.svg"), "Close")
    } else {
        (egui::include_image!("../icons/add.svg"), "Add")
    };
    let add_resp = round_icon_button(ui, icon, 18.0, tip, true);
    egui::Popup::menu(&add_resp)
        .id(menu_id)
        .align(egui::RectAlign::TOP_START)
        .frame(crate::settings::dropdown_frame())
        .show(|ui| {
            ui.set_min_width(150.0);
            round_menu_rows(ui);
            if pickers {
                // Every selected LoRA is applied (incl. "other model"
                // picks), so count them all.
                let n = state.loras.iter().filter(|l| l.selected).count();
                let label = if n > 0 { format!("LoRA ({n})") } else { "LoRA".to_string() };
                let licon = egui::Image::new(egui::include_image!("../icons/lora.svg"))
                    .fit_to_exact_size(egui::vec2(16.0, 16.0))
                    .tint(icon_tint(TEXT()));
                if ui.add(egui::Button::image_and_text(licon, RichText::new(label).size(12.0)).frame(false)).clicked() {
                    refresh_loras(state, ui.ctx());
                    state.show_lora_popup = true;
                    ui.close();
                }

                // Embeddings (textual inversion): selected ones are
                // injected into the workflow's pos/neg encoder.
                let en = state.embeddings.iter().filter(|e| e.selected).count();
                let elabel = if en > 0 { format!("Embeddings ({en})") } else { "Embeddings".to_string() };
                let eicon = egui::Image::new(egui::include_image!("../icons/extension.svg"))
                    .fit_to_exact_size(egui::vec2(16.0, 16.0))
                    .tint(icon_tint(TEXT()));
                if ui.add(egui::Button::image_and_text(eicon, RichText::new(elabel).size(12.0)).frame(false)).clicked() {
                    refresh_embeddings(state, ui.ctx());
                    state.show_embeddings_popup = true;
                    ui.close();
                }
            }

            // Negative prompt: opens an editor popup; the text
            // is saved live and applied to the negative encoder.
            let nlabel = if state.negative.trim().is_empty() {
                "Negative prompt".to_string()
            } else {
                "Negative prompt (set)".to_string()
            };
            let nicon = egui::Image::new(egui::include_image!("../icons/edit.svg"))
                .fit_to_exact_size(egui::vec2(16.0, 16.0))
                .tint(icon_tint(TEXT()));
            if ui.add(egui::Button::image_and_text(nicon, RichText::new(nlabel).size(12.0)).frame(false)).clicked() {
                state.show_negative_popup = true;
                ui.close();
            }

            // Shown only when a dropped image's workflow is in
            // use — lets the user revert to the built-in pipeline.
            if state.imported_workflow.is_some() {
                let cicon = egui::Image::new(egui::include_image!("../icons/close.svg"))
                    .fit_to_exact_size(egui::vec2(16.0, 16.0))
                    .tint(icon_tint(TEXT()));
                if ui.add(egui::Button::image_and_text(cicon, RichText::new("Clear imported workflow").size(12.0)).frame(false)).clicked() {
                    state.imported_workflow = None;
                    state.nodes_status = None;
                    ui.close();
                }
            }
        });
}

/// What a click on the send icon came to, other than a run.
#[derive(PartialEq)]
enum SendClick {
    Nothing,
    /// Generation isn't set up on this PC yet.
    NotSetUp,
}

/// The prompt box's send icon — its stop icon while a job runs, and nothing
/// (a blank of its size) while there's no prompt to send.
fn send_or_stop(ui: &mut egui::Ui, state: &mut GenerateState, current_image: Option<&Path>) -> SendClick {
    if state.running {
        let tip = if state.stop_between_steps { "Stop after the current step" } else { "Stop generating" };
        if round_icon_button(ui, egui::include_image!("../icons/stop.svg"), 18.0, tip, true).clicked() {
            state.cancel.store(true, Ordering::SeqCst);
            state.status = if state.stop_between_steps {
                "Stopping after the current step…".into()
            } else {
                "Cancelling…".into()
            };
        }
    } else if !state.prompt.trim().is_empty() {
        // The send button only appears once you start typing.
        // On a Link host: what it has ready.
        let remote_ready = state.remote_host.as_ref().map(|h| remote_ready(state, h));
        let inst = remote_ready.as_ref().map_or_else(is_installed, |r| r.is_ok());
        // Image-to-video needs a selected source *image*. After a
        // video run the browser selects the newest output (a
        // .webm), which ComfyUI can't use as the start frame.
        let src_is_video = current_image.is_some_and(crate::is_video);
        let needs_img =
            state.family.is_video() && state.i2v && (current_image.is_none() || src_is_video);
        let ready = inst && !needs_img;
        let not_ready = match &remote_ready {
            Some(Err(why)) => why.clone(),
            _ => "Run Setup Requirements first".to_string(),
        };
        let tip = if !inst {
            not_ready.as_str()
        } else if needs_img && src_is_video {
            "The selected file is a video — select an image to animate"
        } else if needs_img {
            "Select an image in the browser first"
        } else {
            "Generate"
        };
        if round_icon_button(ui, egui::include_image!("../icons/send.svg"), 18.0, tip, ready).clicked() {
            if ready {
                start_generate(state, ui.ctx(), current_image);
            } else if !inst && remote_ready.is_none() {
                return SendClick::NotSetUp;
            }
        }
    } else {
        // Invisible stand-in so the model selector doesn't
        // drift into the corner while the send icon is hidden.
        ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::hover());
    }
    SendClick::Nothing
}

/// The prompt box at `prompt_rect` as a drop target: the rect is kept for the
/// next frame's hit-test, the box is tinted while a file is over it, and a
/// file dropped on it is imported.
fn prompt_drop(ui: &mut egui::Ui, state: &mut GenerateState, prompt_rect: egui::Rect, drag_over_prompt: bool) {
    // Remember the box rect for next frame's drag-over hit-test, and publish it
    // so the gallery's global drop handler knows a drop here is ours, not media.
    state.prompt_rect = Some(prompt_rect);
    if let Ok(mut g) = PROMPT_DROP_RECT.lock() {
        *g = Some((prompt_rect, ui.input(|i| i.time)));
    }

    // While a file is dragged over the box, tint it blue and show the attach
    // icon centred — the visual cue that dropping will import its metadata.
    if drag_over_prompt {
        let p = ui.painter();
        p.rect_filled(prompt_rect, CornerRadius::same(22), DROP_BLUE.gamma_multiply(0.18));
        p.rect_stroke(
            prompt_rect,
            CornerRadius::same(22),
            egui::Stroke::new(2.0_f32, DROP_BLUE),
            egui::StrokeKind::Inside,
        );
        let side = 56.0_f32.min(prompt_rect.height() * 0.5);
        let icon_rect = egui::Rect::from_center_size(prompt_rect.center(), egui::vec2(side, side));
        egui::Image::new(egui::include_image!("../icons/attach_file.svg"))
            .tint(DROP_BLUE)
            .paint_at(ui, icon_rect);
    }

    // Handle a drop that landed on the box (only when idle). The first dropped
    // file is imported: prompt + settings filled, and its workflow's custom
    // nodes downloaded into ComfyUI.
    if !state.running {
        let dropped: Option<PathBuf> = ui.input(|i| {
            i.raw.dropped_files.iter().find_map(|f| f.path.clone())
        });
        if let Some(path) = dropped {
            // Same tolerance as the highlight: when the release position is
            // unknown (typical for Windows DnD), accept the drop — this
            // generator's box was the highlighted target.
            let release_pos = ui.input(|i| i.pointer.interact_pos().or(i.pointer.latest_pos()));
            if release_pos.is_none_or(|p| prompt_rect.contains(p)) {
                import_dropped_file(state, &path, ui.ctx());
            }
        }
    }
}

/// Copy the log; the Copy icon flashes green or red on how that went.
fn copy_log(state: &mut GenerateState) {
    // Use arboard directly so we get a success/failure result to flash on.
    let ok = arboard::Clipboard::new()
        .and_then(|mut c| c.set_text(state.log.join("\n")))
        .is_ok();
    state.copy_flash = Some((std::time::Instant::now(), ok));
}

/// The model list: the family's built-in models, then (for the families that
/// load one swappable file) the installed checkpoints found on disk and the
/// switch that shows the other families' ones. `short` leaves out what the
/// Text to Image bar says beside the list: the family's name goes from each
/// built-in model's, and its size is the row's note.
fn model_list(ui: &mut egui::Ui, state: &mut GenerateState) {
    // Built-in (downloadable) model variants. Selecting one clears any
    // custom-checkpoint override.
    for &m in GenModel::all_for(state.family) {
        let selected = state.checkpoint.is_none() && state.model == m;
        let missing_on_host = match (&state.remote_host, &state.remote_catalog) {
            (Some(host), Some(cat)) if !cat.ready.contains(&m) => Some(format!("not set up on {host}")),
            _ => None,
        };
        if crate::settings::dropdown_option(ui, m.label(), None, missing_on_host.as_deref(), selected).clicked() {
            state.model = m;
            state.checkpoint = None;
            state.steps = m.default_steps();
            state.cfg = m.default_cfg();
            ui.close();
        }
    }

    // Auto-detected installed checkpoints, filtered to this family (like
    // the LoRA picker). Only families that load a single swappable
    // checkpoint show this section.
    if state.family.uses_checkpoint_picker() {
        let family = state.family;
        let show_other = state.show_other_ckpts;
        let sel = state.checkpoint.clone();
        // Partition into compatible (this family / unknown) vs off-family.
        // Owned copies so the list isn't borrowed while we mutate `state`.
        let mut compatible: Vec<(String, LoraBase)> = Vec::new();
        let mut others: Vec<(String, LoraBase)> = Vec::new();
        let base_files = family.builtin_ckpt_files();
        for c in &state.checkpoints {
            // The built-in base(s) are already listed above — don't duplicate.
            if base_files.contains(&c.file.as_str()) {
                continue;
            }
            if c.base.matches(family) || c.base == LoraBase::Unknown {
                compatible.push((c.file.clone(), c.base));
            } else {
                others.push((c.file.clone(), c.base));
            }
        }

        let mut pick: Option<String> = None;
        if !compatible.is_empty() || (!others.is_empty() && show_other) {
            ui.separator();
            ui.label(RichText::new("Installed checkpoints").color(MUTED()).size(11.0));
        }
        for (file, _) in &compatible {
            let selected = sel.as_deref() == Some(file.as_str());
            if crate::settings::dropdown_option(ui, ckpt_display_name(file), None, None, selected).clicked() {
                pick = Some(file.clone());
            }
        }
        if show_other {
            for (file, base) in &others {
                let selected = sel.as_deref() == Some(file.as_str());
                let resp =
                    crate::settings::dropdown_option(ui, ckpt_display_name(file), None, Some(base.label()), selected);
                if resp.clicked() {
                    pick = Some(file.clone());
                }
            }
        }
        if let Some(file) = pick {
            // A custom checkpoint runs through the family's default model
            // node config; keep that model's default steps/cfg.
            let m = family.default_model();
            state.model = m;
            state.steps = m.default_steps();
            state.cfg = m.default_cfg();
            state.checkpoint = Some(file);
            ui.close();
        }

        if !others.is_empty() {
            ui.separator();
            ui.horizontal(|ui| {
                ui.add_space(8.0);
                ui.label(RichText::new("Show other-family checkpoints").color(TEXT()).size(12.0));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.add_space(4.0);
                    crate::settings::switch(ui, &mut state.show_other_ckpts);
                });
            });
        }
    }
}

/// Round the hover highlight of menu rows (egui's default is square).
fn round_menu_rows(ui: &mut egui::Ui) {
    let radius = CornerRadius::same(6);
    ui.visuals_mut().widgets.inactive.corner_radius = radius;
    ui.visuals_mut().widgets.hovered.corner_radius = radius;
}

/// Compact model selector for the prompt-box footer: the model name (truncated
/// with … past 150px — hover shows the full name) plus an up/down chevron.
/// Clicking opens the model list in a rounded-22 popup above the footer.
fn model_selector(ui: &mut egui::Ui, state: &mut GenerateState) {
    // When an installed checkpoint is selected, the footer shows its (extension-
    // stripped) filename; otherwise the built-in model's label.
    let full: String = match &state.checkpoint {
        Some(f) => ckpt_display_name(f).to_string(),
        None => state.model.label().to_string(),
    };
    let menu_id = ui.id().with(("model_menu", state.family.title()));
    let open = egui::Popup::is_id_open(ui.ctx(), menu_id);

    // Auto-detect installed checkpoints once each time the picker opens (cheap
    // header reads), so newly-downloaded checkpoints show up without a restart.
    if state.family.uses_checkpoint_picker() && open && !state.ckpt_menu_was_open {
        refresh_checkpoints(state);
    }
    state.ckpt_menu_was_open = open;

    let mut job = egui::text::LayoutJob::simple_singleline(full.clone(), egui::FontId::proportional(12.0), TEXT());
    job.wrap = egui::text::TextWrapping::truncate_at_width(150.0);
    let galley = ui.fonts_mut(|f| f.layout_job(job));
    let (arrow, gap) = (14.0, 2.0);
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(galley.size().x + gap + arrow, 28.0), egui::Sense::click());
    let resp = resp.on_hover_text(full).on_hover_cursor(egui::CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let text_pos = egui::pos2(rect.left(), rect.center().y - galley.size().y / 2.0);
        ui.painter().galley(text_pos, galley, TEXT());
        let arrow_src = if open {
            egui::include_image!("../icons/arrow_up.svg")
        } else {
            egui::include_image!("../icons/arrow_down.svg")
        };
        let arrow_rect = egui::Rect::from_center_size(
            egui::pos2(rect.right() - arrow / 2.0, rect.center().y),
            egui::vec2(arrow, arrow),
        );
        egui::Image::new(arrow_src).tint(icon_tint(MUTED())).paint_at(ui, arrow_rect);
    }
    egui::Popup::menu(&resp)
        .id(menu_id)
        .align(egui::RectAlign::TOP_END)
        .frame(crate::settings::dropdown_frame())
        .show(|ui| {
            // Fixed: the rows fill the list's width, so an open-ended one
            // stretched across the window.
            ui.set_width(260.0);
            ui.spacing_mut().item_spacing.y = 3.0;
            model_list(ui, state);
        });
}

/// A checkpoint's display name: the filename with its `.safetensors` / `.ckpt`
/// extension stripped.
fn ckpt_display_name(file: &str) -> &str {
    file.trim_end_matches(".safetensors").trim_end_matches(".ckpt")
}

/// A bare icon button on a 28px click target: the SVG is painted dead-centre,
/// tinted to the theme's text colour (dark in light mode, white in dark mode,
/// pink on Aurora — the white-authored SVGs take the tint 1:1). Dims when
/// disabled.
fn round_icon_button(
    ui: &mut egui::Ui,
    icon: egui::ImageSource<'_>,
    icon_size: f32,
    tip: &str,
    enabled: bool,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::click());
    let resp = resp.on_hover_text(tip);
    let resp = if enabled { resp.on_hover_cursor(egui::CursorIcon::PointingHand) } else { resp };
    if ui.is_rect_visible(rect) {
        let tint = icon_tint(TEXT());
        let tint = if enabled { tint } else { tint.gamma_multiply(0.45) };
        egui::Image::new(icon)
            .tint(tint)
            .paint_at(ui, egui::Rect::from_center_size(rect.center(), egui::vec2(icon_size, icon_size)));
    }
    resp
}

/// A non-interactive Gelbooru-style "downloading previews" indicator: a blue
/// filled circle with a white down-arrow, wrapped in an animated spinning ring.
/// Shown in the LoRA / embeddings picker titles only while the background preview
/// fetch is running, so it's clear thumbnails are being pulled automatically.
fn fetch_indicator(ui: &mut egui::Ui) -> egui::Response {
    let size = 24.0;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    let resp = resp.on_hover_text("Downloading preview cards…");
    let painter = ui.painter().clone();
    let center = rect.center();

    // Filled blue circle + white down-arrow.
    painter.circle_filled(center, 9.0, ACCENT1());
    let icon = 13.0;
    egui::Image::new(egui::include_image!("../icons/Arrow Downward Alt.svg"))
        .tint(Color32::WHITE)
        .paint_at(ui, egui::Rect::from_center_size(center, egui::vec2(icon, icon)));
    // Spinning arc around it (this is only drawn while a fetch is in flight).
    let radius = 11.0;
    let t = ui.input(|i| i.time) as f32;
    painter.circle_stroke(center, radius, egui::Stroke::new(2.0_f32, ACCENT1().gamma_multiply(0.25)));
    let start = (t * 3.0) % std::f32::consts::TAU;
    let sweep = std::f32::consts::PI * 0.6;
    let pts: Vec<egui::Pos2> = (0..=24)
        .map(|k| {
            let a = start + sweep * (k as f32 / 24.0);
            center + radius * egui::vec2(a.cos(), a.sin())
        })
        .collect();
    painter.add(egui::Shape::line(pts, egui::Stroke::new(2.0_f32, ACCENT1())));
    ui.ctx().request_repaint();
    resp
}

/// The aspect tile index for a (width, height): 0 square, 1 landscape, 2 portrait.
/// Matched by orientation so a tweaked size still selects the right tile.
fn aspect_idx(width: i32, height: i32) -> usize {
    match width.cmp(&height) {
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
        std::cmp::Ordering::Less => 2,
    }
}

/// The (width, height) for an aspect tile at the reference `size`.
/// `idx`: 0 square, 1 landscape, 2 portrait. The landscape "bucket" is each
/// family's native, best-looking resolution, scaled by the Size slider and
/// snapped to the family's latent grid — so the landscape tile lands exactly on
/// the native dims rather than degrading them:
///   • Wan 2.2 5B → 1280×704 (16:9), multiples of 32
///   • LTX        → 768×512  (3:2),  multiples of 32
///   • image families (Z-Image/Flux/SDXL/Anima) → 1216×832 (≈3:2), multiples of 64
fn aspect_dims(family: GenFamily, idx: usize, size: i32) -> (i32, i32) {
    let grid = if family.is_video() { 32 } else { 64 };
    let snap = |v: f32| (((v / grid as f32).round() as i32).max(1)) * grid;
    let scale = size as f32 / 1024.0;
    let (lw, lh) = match family {
        // Both video families render landscape best at 16:9; LTX-2.3 upscales a
        // half-res base to exactly 1280×704, and Wan 2.2 5B is native there.
        GenFamily::Wan | GenFamily::Ltx => (1280.0, 704.0),
        // MiniMax H3's native 16:9 (the official 768p).
        GenFamily::MiniMax => (1344.0, 768.0),
        _ => (1216.0, 832.0),
    };
    match idx {
        1 => (snap(lw * scale), snap(lh * scale)),
        2 => (snap(lh * scale), snap(lw * scale)),
        _ => (snap(size as f32), snap(size as f32)),
    }
}

/// Resolution picker: three equal-width tiles (square / landscape / portrait)
/// replacing the Width/Height sliders. Each shows its live pixel size (scaled by
/// the Size slider, family-aware via `aspect_dims`) and sets the dimensions on
/// click; the tile matching the current orientation is highlighted with the
/// accent border.
fn aspect_selector(ui: &mut egui::Ui, state: &mut GenerateState) {
    let tiles = [
        (egui::include_image!("../icons/square.svg"), "Square"),
        (egui::include_image!("../icons/landscape.svg"), "Landscape"),
        (egui::include_image!("../icons/portrait.svg"), "Portrait"),
    ];
    let active = aspect_idx(state.width, state.height);

    ui.label(RichText::new("Aspect ratio").color(MUTED()).size(12.0));
    ui.add_space(4.0);
    ui.columns(3, |cols| {
        for (i, (icon, label)) in tiles.into_iter().enumerate() {
            let (w, h) = aspect_dims(state.family, i, state.size);
            if aspect_tile(&mut cols[i], icon, label, &format!("{w}×{h}"), i == active) {
                state.width = w;
                state.height = h;
            }
        }
    });
}

/// One aspect-ratio tile: a card-framed icon + label + live `dims` text that
/// highlights when active (same accent treatment as the LoRA cards). Returns true
/// on click.
fn aspect_tile(ui: &mut egui::Ui, icon: egui::ImageSource<'_>, label: &str, dims: &str, selected: bool) -> bool {
    let (fill, stroke) = if selected {
        (lerp_color(PANEL(), ACCENT1(), 0.14), egui::Stroke::new(2.0_f32, ACCENT1()))
    } else {
        (PANEL(), egui::Stroke::new(1.0_f32, EDGE()))
    };
    let inner = egui::Frame::new()
        .fill(fill)
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(8, 10))
        .stroke(stroke)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical_centered(|ui| {
                let col = if selected { TEXT() } else { MUTED() };
                ui.add(
                    egui::Image::new(icon)
                        .fit_to_exact_size(egui::vec2(26.0, 26.0))
                        .tint(icon_tint(col)),
                );
                ui.add_space(3.0);
                ui.label(RichText::new(label).color(col).size(11.0));
                ui.label(RichText::new(dims).color(MUTED()).size(9.5));
            });
        });
    let resp = inner.response.interact(egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp.clicked()
}

/// Label + right-aligned slider row, its notch at `default`; works for both
/// the f32 and i32 settings.
fn slider<N: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut N,
    range: std::ops::RangeInclusive<N>,
    default: f64,
) {
    ui.horizontal(|ui| {
        ui.set_min_height(crate::slider::HEIGHT);
        ui.label(RichText::new(label).color(MUTED()).size(12.0));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(PillSlider::new(value, range).default_value(default));
        });
    });
}

/// A family's default clip length (snapped to each model's stride later). Wan
/// 2.2 5B at its native 1280×704 is heavy (~45 s/step on a 16 GB laptop), so
/// it defaults to a short 2-second clip (49 = 4·12+1) for a fast first run;
/// LTX is far lighter, so it keeps the fuller 97-frame default. MiniMax H3 is
/// the heaviest of all: 3 seconds (73 = 17·4+5 at 24 fps) to begin with.
fn default_frames(family: GenFamily) -> i32 {
    match family {
        GenFamily::Wan => 49,
        GenFamily::MiniMax => 73,
        _ => 97,
    }
}

/// A "<from> → <to>" mode label using the arrow_right_alt SVG glyph in place of a
/// literal "→" (e.g. "Text → video"). Rendered inline with tight spacing.
fn mode_label(ui: &mut egui::Ui, from: &str, to: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(RichText::new(from).color(TEXT()).size(12.0));
        ui.add(
            egui::Image::new(egui::include_image!("../icons/arrow_right_alt.svg"))
                .fit_to_exact_size(egui::vec2(16.0, 14.0))
                .tint(TEXT()),
        );
        ui.label(RichText::new(to).color(TEXT()).size(12.0));
    });
}

/// Set while Setup, a drag-drop import or a ComfyUI update installs into the
/// shared ComfyUI tree. Each Generate tab has its own `running`, so without this
/// two tabs could run Setup at once — writing the same `python.tar.gz` /
/// `comfyui.zip` `.part` files and pip-installing into one Python env.
static INSTALL_BUSY: AtomicBool = AtomicBool::new(false);

/// Holds [`INSTALL_BUSY`]; released on drop, so every exit path (a panic
/// included) frees it.
struct InstallGuard;

impl InstallGuard {
    /// `None` while another install holds it.
    fn acquire() -> Option<InstallGuard> {
        if INSTALL_BUSY.swap(true, Ordering::SeqCst) {
            None
        } else {
            Some(InstallGuard)
        }
    }
}

impl Drop for InstallGuard {
    fn drop(&mut self) {
        INSTALL_BUSY.store(false, Ordering::SeqCst);
    }
}

fn start_setup(state: &mut GenerateState, ctx: &egui::Context) {
    let Some(install) = InstallGuard::acquire() else {
        state.status = "Another ComfyUI Setup or import is already running".into();
        state.status_err = true;
        return;
    };
    let (tx, rx) = mpsc::channel();
    state.rx = Some(rx);
    state.running = true;
    state.status = "Setting up…".into();
    state.status_err = false;
    state.log.clear();
    state.show_log = true; // surface progress + any error
    // Fresh flag: a Stop left over from an earlier job must not cancel this run.
    state.cancel.store(false, Ordering::SeqCst);
    state.stop_between_steps = true;
    let cancel = state.cancel.clone();

    let model = state.model;
    let token = state.hf_token.trim().to_string();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let _install = install;
        let ok = run_setup(model, &token, &tx, &ctx, &cancel);
        let _ = tx.send(RunnerMsg::Done(ok));
        ctx.request_repaint();
    });
}

/// The model files a variant needs at generation time, as (sub-dir, filename)
/// under ComfyUI's `models/` dir. Mirrors exactly what `run_setup` downloads — the
/// single source of truth for the pre-flight check.
fn required_files(model: GenModel) -> Vec<(&'static str, String)> {
    match model.family() {
        GenFamily::Flux => vec![
            ("clip", "clip_l.safetensors".into()),
            ("clip", "t5xxl_fp8_e4m3fn.safetensors".into()),
            ("vae", "ae.safetensors".into()),
            ("unet", model.unet_file().to_string()),
        ],
        GenFamily::ZImage => vec![
            ("text_encoders", model.zimage_te_file().to_string()),
            ("diffusion_models", "z_image_turbo_bf16.safetensors".into()),
            ("vae", "ae_zimage.safetensors".into()),
        ],
        GenFamily::Ltx if model == GenModel::Ltx2Distilled => vec![
            ("checkpoints", "ltx-2.3-22b-distilled-fp8.safetensors".into()),
            ("text_encoders", "gemma_3_12B_it_fp4_mixed.safetensors".into()),
            ("latent_upscale_models", "ltx-2.3-spatial-upscaler-x2-1.1.safetensors".into()),
        ],
        GenFamily::Ltx => vec![
            ("checkpoints", "ltxv-2b-0.9.6-distilled-04-25.safetensors".into()),
            ("text_encoders", "t5xxl_fp8_e4m3fn.safetensors".into()),
            ("latent_upscale_models", "ltxv-spatial-upscaler-0.9.7.safetensors".into()),
        ],
        GenFamily::Wan => vec![
            ("diffusion_models", "wan2.2_ti2v_5B_fp16.safetensors".into()),
            ("text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors".into()),
            ("vae", "wan2.2_vae.safetensors".into()),
        ],
        GenFamily::MiniMax => {
            let mut files = vec![
                ("diffusion_models", H3_UNET.to_string()),
                ("text_encoders", H3_TE.to_string()),
                ("vae", H3_VAE.to_string()),
                ("vae", H3_AUDIO_VAE.to_string()),
            ];
            if model == GenModel::MiniMaxH3Turbo {
                files.push(("loras", H3_TURBO_LORA.to_string()));
            }
            files
        }
        GenFamily::Sdxl => vec![("checkpoints", "sd_xl_base_1.0.safetensors".into())],
        GenFamily::Anima => vec![
            ("diffusion_models", "anima-base-v1.0.safetensors".into()),
            ("text_encoders", "qwen_3_06b_base.safetensors".into()),
            ("vae", "qwen_image_vae.safetensors".into()),
        ],
        GenFamily::Krea2 => vec![
            ("diffusion_models", "krea2_turbo_fp8_scaled.safetensors".into()),
            ("text_encoders", "qwen3vl_4b_fp8_scaled.safetensors".into()),
            ("vae", "qwen_image_vae.safetensors".into()),
        ],
    }
}

/// Filenames `model` needs that aren't on disk yet — empty means good to generate.
fn missing_files(model: GenModel, custom_ckpt: Option<&str>) -> Vec<String> {
    let models = comfy_base().join("ComfyUI").join("models");
    // A user-picked installed checkpoint can live in any of the checkpoint dirs
    // (we register them all with ComfyUI), so look for it across the whole set.
    if let Some(c) = custom_ckpt {
        let present = CKPT_DIRS.iter().any(|sub| models.join(sub).join(c).exists());
        let mut missing: Vec<String> = if present { Vec::new() } else { vec![c.to_string()] };
        // The custom file replaces the family's swappable model entry; still verify
        // the other required files (text encoder, VAE, …) for this family.
        let model_sub = model.family().model_subdir();
        for (sub, file) in required_files(model) {
            if sub != model_sub && !file.is_empty() && !models.join(sub).join(&file).exists() {
                missing.push(file);
            }
        }
        // A custom Wan model is a 14B I2V finetune: it needs the Wan 2.1 VAE, not the
        // 5B TI2V's 2.2 VAE that required_files() lists. Swap the requirement.
        if model.family() == GenFamily::Wan {
            missing.retain(|f| f != "wan2.2_vae.safetensors");
            if !models.join("vae").join("wan_2.1_vae.safetensors").exists() {
                missing.push("wan_2.1_vae.safetensors".to_string());
            }
        }
        return missing;
    }
    required_files(model)
        .into_iter()
        .filter(|(sub, file)| !file.is_empty() && !models.join(sub).join(file).exists())
        .map(|(_, file)| file)
        .collect()
}

fn run_setup(
    model: GenModel,
    token: &str,
    tx: &mpsc::Sender<RunnerMsg>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
) -> bool {
    let send = |s: String| {
        let _ = tx.send(RunnerMsg::Line(s));
        ctx.request_repaint();
    };
    let status = |s: &str| {
        let _ = tx.send(RunnerMsg::Status(s.to_string()));
        ctx.request_repaint();
    };
    // Stop is honoured between steps and between model files: net.rs can't
    // abort a download in flight, and killing pip mid-install can leave a
    // half-installed package. Like a cancelled generation it isn't an error,
    // and a later Setup resumes (finished steps are skipped, `.part`s resume).
    let stopped = || {
        let stop = cancel.load(Ordering::SeqCst);
        if stop {
            send("== Setup cancelled — Setup Requirements resumes from here.".into());
            status("Setup cancelled");
        }
        stop
    };

    let base = comfy_base();
    if let Err(e) = std::fs::create_dir_all(&base) {
        send(format!("ERROR: could not create {}: {e}", base.display()));
        return false;
    }
    send(format!("== Install dir: {}", base.display()));

    // 1 — standalone Python.
    let py = if cfg!(windows) {
        base.join("python").join("python.exe")
    } else {
        base.join("python").join("bin").join("python3")
    };
    if !py.exists() {
        status("Downloading Python…");
        send("== [1/6] Downloading standalone Python…".into());
        let tarball = base.join("python.tar.gz");
        if let Err(e) = download(&crate::pixal3d::py_tarball_url(), &tarball, &send) {
            send(format!("ERROR: Python download failed: {e}"));
            return false;
        }
        send("== Extracting Python…".into());
        if !run_streamed(&base, "tar", &["-xzf", "python.tar.gz"], &send) {
            send("ERROR: failed to extract Python".into());
            return false;
        }
        let _ = std::fs::remove_file(&tarball);
    } else {
        send("== Python already present".into());
    }
    let py = py.to_string_lossy().to_string();
    if stopped() {
        return true;
    }

    // 2 — PyTorch: CUDA 12.8, or AMD's ROCm build on a Radeon it supports
    // (never the CUDA one there: it would replace AMD's, and ComfyUI then
    // ends at startup with "Found no NVIDIA driver").
    status("Installing PyTorch…");
    let amd = crate::voice::rocm_card();
    match &amd {
        Some(card) => send(format!("== [2/6] Installing AMD's PyTorch (ROCm 7.2.1) for the {card}…")),
        None => send("== [2/6] Installing PyTorch 2.8 (CUDA 12.8)…".into()),
    }
    if !pip_retry(&base, &py, &["-m", "pip", "install", "--upgrade", "pip"], &send) {
        send("WARNING: pip upgrade failed".into());
    }
    if amd.is_some() {
        if torch_is_rocm(&base) {
            send("== AMD's PyTorch already present".into());
        } else if !install_amd_torch(&base, &py, &send) {
            return false;
        }
    } else if !pip_retry(
        // torch + torchvision + torchaudio MUST come from the same cu128 build, or
        // torchaudio's native DLL fails to load on Windows (WinError 127) and crashes
        // ComfyUI at startup (it imports torchaudio).
        &base,
        &py,
        &["-m", "pip", "install", "torch==2.8.0", "torchvision==0.23.0", "torchaudio==2.8.0", "--index-url", TORCH_INDEX],
        &send,
    ) {
        send("ERROR: PyTorch install failed".into());
        return false;
    }
    if stopped() {
        return true;
    }

    // 3 — ComfyUI source.
    let comfy = base.join("ComfyUI");
    if !comfy.join("main.py").exists() {
        status("Downloading ComfyUI…");
        send("== [3/6] Downloading ComfyUI…".into());
        let zip = base.join("comfyui.zip");
        if let Err(e) = download(COMFYUI_ZIP, &zip, &send) {
            send(format!("ERROR: ComfyUI download failed: {e}"));
            return false;
        }
        if let Err(e) = unzip(&zip, &base) {
            send(format!("ERROR: failed to extract ComfyUI: {e}"));
            return false;
        }
        let _ = std::fs::remove_file(&zip);
        // The zip extracts as ComfyUI-master; rename to ComfyUI. The rename
        // fails on Windows when ComfyUI/ already exists (a model download
        // creates ComfyUI/models before the source lands) — silently ignoring
        // that left installs with no main.py and a permanently disabled send
        // button. Fall back to merging the source in around the user dirs.
        let extracted = base.join("ComfyUI-master");
        if extracted.exists() && std::fs::rename(&extracted, &comfy).is_err() {
            const KEEP: &[&str] = &["models", "custom_nodes", "user", "input", "output"];
            if let Err(e) = copy_tree_skip(&extracted, &comfy, KEEP) {
                send(format!("ERROR: failed to install ComfyUI source: {e}"));
                return false;
            }
            let _ = std::fs::remove_dir_all(&extracted);
        }
    } else {
        send("== ComfyUI already present".into());
    }
    if stopped() {
        return true;
    }

    // 4 — ComfyUI requirements + the GGUF node.
    status("Installing ComfyUI deps…");
    send("== [4/6] Installing ComfyUI requirements…".into());
    let reqs = comfy.join("requirements.txt");
    if reqs.exists() {
        let reqs_s = reqs.to_string_lossy().to_string();
        if !pip_retry(&base, &py, &["-m", "pip", "install", "-r", &reqs_s], &send) {
            send("WARNING: some ComfyUI requirements failed".into());
        }
    }
    // ComfyUI's requirements list torchaudio unpinned, which can pull a newer build
    // than torch 2.8.0 — re-pin it (no-deps so torch/vision aren't disturbed) to
    // fix the Windows DLL-load crash.
    // (AMD's set stays as it is: its three wheels are one build already.)
    if amd.is_none() {
        send("== Re-pinning torchaudio to 2.8.0 (cu128) to match torch…".into());
        pip_retry(
            &base,
            &py,
            &["-m", "pip", "install", "--force-reinstall", "--no-deps", "torchaudio==2.8.0", "--index-url", TORCH_INDEX],
            &send,
        );
    }
    // ComfyUI-GGUF custom node (for the .gguf UNet loader) + the gguf lib.
    let nodes = comfy.join("custom_nodes");
    let _ = std::fs::create_dir_all(&nodes);
    if !nodes.join("ComfyUI-GGUF").exists() {
        send("== Installing ComfyUI-GGUF node…".into());
        let zip = base.join("gguf_node.zip");
        if download(COMFYUI_GGUF_ZIP, &zip, &send).is_ok() {
            let _ = unzip(&zip, &nodes);
            let _ = std::fs::remove_file(&zip);
            let extracted = nodes.join("ComfyUI-GGUF-main");
            if extracted.exists() {
                let _ = std::fs::rename(&extracted, nodes.join("ComfyUI-GGUF"));
            }
        }
    }
    pip_retry(&base, &py, &["-m", "pip", "install", "gguf"], &send);
    if stopped() {
        return true;
    }

    // 5/6 — the chosen family's model files.
    let m = |sub: &str| comfy.join("models").join(sub);
    let fetch = |url: &str, dest: PathBuf, name: &str, auth: &str, send: &dyn Fn(String)| -> bool {
        if dest.exists() {
            send(format!("== {name} already present"));
            return true;
        }
        // Stopped: skip the remaining files (reported once, below).
        if cancel.load(Ordering::SeqCst) {
            return false;
        }
        send(format!("== Downloading {name}…"));
        match download_auth(url, &dest, auth, send) {
            Ok(()) => true,
            Err(e) => {
                send(format!("ERROR: {name} failed: {e}"));
                false
            }
        }
    };
    let mut ok = true;
    match model.family() {
        GenFamily::Flux => {
            status("Downloading Flux model + encoders…");
            let _ = std::fs::create_dir_all(m("clip"));
            let _ = std::fs::create_dir_all(m("vae"));
            let _ = std::fs::create_dir_all(m("unet"));
            ok &= fetch(CLIP_L, m("clip").join("clip_l.safetensors"), "clip_l", "", &send);
            ok &= fetch(T5XXL_FP8, m("clip").join("t5xxl_fp8_e4m3fn.safetensors"), "t5xxl_fp8", "", &send);
            ok &= fetch(FLUX_VAE, m("vae").join("ae.safetensors"), "Flux VAE", "", &send);
            let unet_dest = m("unet").join(model.unet_file());
            if unet_dest.exists() {
                send("== UNet already present".into());
            } else if model.gated() && token.is_empty() {
                // (The token's box is on the card under the header's setup button.)
                send("ERROR: this dev model is gated — add an HF token under the setup button and retry".into());
                ok = false;
            } else {
                let auth = if model.gated() { token } else { "" };
                ok &= fetch(&model.unet_url(), unet_dest, model.unet_file(), auth, &send);
            }
        }
        GenFamily::ZImage => {
            status("Downloading Z-Image model + encoders…");
            let _ = std::fs::create_dir_all(m("text_encoders"));
            let _ = std::fs::create_dir_all(m("diffusion_models"));
            let _ = std::fs::create_dir_all(m("vae"));
            // Fetch BOTH encoders (fp8 + bf16) so either variant works after a
            // single Setup — they share the same diffusion model + VAE, and the
            // only difference between the two tab options is which one is loaded.
            for te in [
                GenModel::ZImageFast.zimage_te_file(),
                GenModel::ZImageQuality.zimage_te_file(),
            ] {
                let te_url = format!(
                    "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/{te}?download=true"
                );
                ok &= fetch(&te_url, m("text_encoders").join(te), te, "", &send);
            }
            ok &= fetch(ZIMAGE_DIFFUSION, m("diffusion_models").join("z_image_turbo_bf16.safetensors"), "Z-Image diffusion", "", &send);
            ok &= fetch(ZIMAGE_VAE, m("vae").join("ae_zimage.safetensors"), "Z-Image VAE", "", &send);
        }
        GenFamily::Ltx if model == GenModel::Ltx2Distilled => {
            // LTX-2.3 22B quality option (~40 GB). The full checkpoint bundles the
            // video+audio VAE, so only checkpoint + encoder + upscaler are needed.
            status("Downloading LTX-2.3 (22B) — large, ~40 GB…");
            let _ = std::fs::create_dir_all(m("checkpoints"));
            let _ = std::fs::create_dir_all(m("text_encoders"));
            let _ = std::fs::create_dir_all(m("latent_upscale_models"));
            ok &= fetch(LTX2_CKPT, m("checkpoints").join("ltx-2.3-22b-distilled-fp8.safetensors"), "LTX-2.3 22B checkpoint", "", &send);
            ok &= fetch(LTX2_GEMMA, m("text_encoders").join("gemma_3_12B_it_fp4_mixed.safetensors"), "Gemma-3 12B encoder", "", &send);
            ok &= fetch(LTX2_UPSCALER, m("latent_upscale_models").join("ltx-2.3-spatial-upscaler-x2-1.1.safetensors"), "LTX-2.3 spatial upscaler", "", &send);
        }
        GenFamily::Ltx => {
            status("Downloading LTX-Video model + encoder…");
            let _ = std::fs::create_dir_all(m("checkpoints"));
            let _ = std::fs::create_dir_all(m("text_encoders"));
            let _ = std::fs::create_dir_all(m("latent_upscale_models"));
            ok &= fetch(LTX_CKPT, m("checkpoints").join("ltxv-2b-0.9.6-distilled-04-25.safetensors"), "LTX checkpoint", "", &send);
            ok &= fetch(T5XXL_FP8, m("text_encoders").join("t5xxl_fp8_e4m3fn.safetensors"), "t5xxl_fp8", "", &send);
            ok &= fetch(LTX_UPSCALER, m("latent_upscale_models").join("ltxv-spatial-upscaler-0.9.7.safetensors"), "LTX spatial upscaler", "", &send);
            // Video output uses ComfyUI's native SaveWEBM node — no custom node.
        }
        GenFamily::Wan => {
            // Wan 2.2 TI2V 5B — one model + the umt5 encoder + the Wan VAE, all
            // native ComfyUI nodes. Both tab variants (fast/quality) share these
            // files; only the load-time precision differs.
            status("Downloading Wan 2.2 (5B) model + encoder…");
            let _ = std::fs::create_dir_all(m("diffusion_models"));
            let _ = std::fs::create_dir_all(m("text_encoders"));
            let _ = std::fs::create_dir_all(m("vae"));
            ok &= fetch(WAN_TI2V_5B, m("diffusion_models").join("wan2.2_ti2v_5B_fp16.safetensors"), "Wan 2.2 5B model", "", &send);
            ok &= fetch(WAN_UMT5, m("text_encoders").join("umt5_xxl_fp8_e4m3fn_scaled.safetensors"), "umt5-xxl encoder", "", &send);
            ok &= fetch(WAN_VAE, m("vae").join("wan2.2_vae.safetensors"), "Wan 2.2 VAE", "", &send);
            // The Wan 2.1 VAE — needed by custom 14B I2V models selected from the
            // picker (the 5B itself doesn't use it). Small (~254 MB).
            ok &= fetch(WAN_VAE_21, m("vae").join("wan_2.1_vae.safetensors"), "Wan 2.1 VAE", "", &send);
        }
        GenFamily::MiniMax => {
            // MiniMax H3 — transformer + Qwen3-VL 32B encoder + video and
            // audio VAEs, all native ComfyUI nodes (0.30+). Both variants
            // share them; the Lightning LoRA is Turbo's.
            status("Downloading MiniMax H3 — large, ~43 GB…");
            for sub in ["diffusion_models", "text_encoders", "vae", "loras"] {
                let _ = std::fs::create_dir_all(m(sub));
            }
            let url = |sub: &str, file: &str| format!("{H3_REPO}/{sub}/{file}?download=true");
            ok &= fetch(&url("diffusion_models", H3_UNET), m("diffusion_models").join(H3_UNET), "MiniMax H3 model", "", &send);
            ok &= fetch(&url("text_encoders", H3_TE), m("text_encoders").join(H3_TE), "Qwen3-VL 32B encoder", "", &send);
            ok &= fetch(&url("vae", H3_VAE), m("vae").join(H3_VAE), "MiniMax H3 video VAE", "", &send);
            ok &= fetch(&url("vae", H3_AUDIO_VAE), m("vae").join(H3_AUDIO_VAE), "MiniMax H3 audio VAE", "", &send);
            ok &= fetch(&url("loras", H3_TURBO_LORA), m("loras").join(H3_TURBO_LORA), "MiniMax H3 Turbo LoRA", "", &send);
        }
        GenFamily::Sdxl => {
            // SDXL Base 1.0 — a single checkpoint (UNet + dual CLIP + VAE).
            status("Downloading SDXL Base 1.0 (~6.9 GB)…");
            let _ = std::fs::create_dir_all(m("checkpoints"));
            ok &= fetch(SDXL_CKPT, m("checkpoints").join("sd_xl_base_1.0.safetensors"), "SDXL Base 1.0", "", &send);
        }
        GenFamily::Anima => {
            // Anima Base v1.0 — diffusion model + Qwen3 0.6B encoder + Qwen-Image VAE.
            status("Downloading Anima Base v1.0 (~5 GB)…");
            let _ = std::fs::create_dir_all(m("diffusion_models"));
            let _ = std::fs::create_dir_all(m("text_encoders"));
            let _ = std::fs::create_dir_all(m("vae"));
            ok &= fetch(ANIMA_UNET, m("diffusion_models").join("anima-base-v1.0.safetensors"), "Anima Base v1.0", "", &send);
            ok &= fetch(ANIMA_TE, m("text_encoders").join("qwen_3_06b_base.safetensors"), "Qwen3 0.6B encoder", "", &send);
            ok &= fetch(ANIMA_VAE, m("vae").join("qwen_image_vae.safetensors"), "Qwen-Image VAE", "", &send);
        }
        GenFamily::Krea2 => {
            // Krea 2 Turbo — fp8 diffusion model + Qwen3-VL 4B encoder + Qwen-Image
            // VAE (the same VAE file Anima uses, so it may already be present).
            status("Downloading Krea 2 Turbo (~17 GB)…");
            let _ = std::fs::create_dir_all(m("diffusion_models"));
            let _ = std::fs::create_dir_all(m("text_encoders"));
            let _ = std::fs::create_dir_all(m("vae"));
            ok &= fetch(KREA2_UNET, m("diffusion_models").join("krea2_turbo_fp8_scaled.safetensors"), "Krea 2 Turbo fp8", "", &send);
            ok &= fetch(KREA2_TE, m("text_encoders").join("qwen3vl_4b_fp8_scaled.safetensors"), "Qwen3-VL 4B encoder", "", &send);
            ok &= fetch(KREA2_VAE, m("vae").join("qwen_image_vae.safetensors"), "Qwen-Image VAE", "", &send);
        }
    }
    if stopped() {
        return true;
    }

    if ok {
        status("Setup complete");
        send("== Setup complete. Click Generate.".into());
    } else {
        status("Setup finished with errors — see log");
    }
    ok
}

const SERVER_URL: &str = "http://127.0.0.1:8188";

/// The long-lived ComfyUI server process (started on first Generate, reused after).
static SERVER: std::sync::Mutex<Option<std::process::Child>> = std::sync::Mutex::new(None);

/// ComfyUI must restart to pick up new custom nodes (a drag-drop import) or
/// changed model folders, which it only reads at startup. The server is shared
/// by every Generate tab, so instead of stopping it on the spot (killing any
/// job another tab has running) the next generation restarts it once the
/// queue is idle. Cleared whenever a fresh server process is launched.
static SERVER_RESTART_PENDING: AtomicBool = AtomicBool::new(false);

fn start_generate(state: &mut GenerateState, ctx: &egui::Context, cur_image: Option<&Path>) {
    // Image-to-video needs an image: after a video run the browser selects the
    // newest output (a .webm), which would otherwise be uploaded as the start
    // frame and fail inside ComfyUI.
    if state.family.is_video() && state.i2v && cur_image.is_some_and(crate::is_video) {
        state.status = "The selected file is a video — select an image to animate".into();
        state.status_err = true;
        return;
    }
    let (tx, rx) = mpsc::channel();
    state.rx = Some(rx);
    state.running = true;
    // (Not "Generating…" yet: ComfyUI may have to start, and the model to
    // load, before a step is drawn — see `warming_up`.)
    state.status = "Starting…".into();
    state.run_since = std::time::Instant::now();
    state.status_err = false;
    state.nodes_status = None;
    state.run_thumb_key = image_view::models::run_key(state);
    state.cancel.store(false, Ordering::SeqCst);
    state.stop_between_steps = false;
    state.runs_started += 1;
    let cancel = state.cancel.clone();

    let seed = if state.randomize_seed {
        (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
            & 0x7FFF_FFFF_FFFF) as i64
    } else {
        state.seed
    };
    // Image-to-video uses the currently-selected image as the first frame.
    let i2v = state.family.is_video() && state.i2v;
    let job = GenJob {
        model: state.model,
        prompt: state.prompt.clone(),
        steps: state.steps,
        guidance: state.cfg,
        width: state.width,
        height: state.height,
        seed,
        checkpoint: state.checkpoint.clone(),
        // Every selected LoRA: the family filter only decides which rows the
        // picker lists — its "other model" rows exist so a known-mislabelled
        // LoRA can be picked, which filtering here silently dropped.
        loras: state
            .loras
            .iter()
            .filter(|l| l.selected)
            .map(|l| (l.file.clone(), l.strength))
            .collect(),
        pos_embeds: embed_tokens(state, false),
        neg_embeds: embed_tokens(state, true),
        negative: state.negative.clone(),
        frames: state.frames,
        fps: state.fps,
        i2v,
        src_image: if i2v { cur_image.map(|p| p.to_path_buf()) } else { None },
        imported_workflow: state.imported_workflow.clone(),
        out_dir: None,
        remote: false,
    };
    let ctx = ctx.clone();
    // Linked to a host sharing this kind of generation: it runs there.
    let host = remote(state.family);
    std::thread::spawn(move || {
        if DIAG {
            diag_report(host.as_ref().map(|(_, name)| name.as_str()), &job, &tx);
        }
        let ok = match host {
            Some((peer, name)) => run_on_host(job, &peer, &name, &tx, &ctx, &cancel),
            None => run_generate(job, &tx, &ctx, &cancel),
        };
        let _ = tx.send(RunnerMsg::Done(ok));
        ctx.request_repaint();
    });
}

/// Drag-and-drop import: read the dropped file's generation metadata, fill the
/// prompt + settings, and (when its workflow used custom nodes) download/install
/// them into ComfyUI on a background thread. Only called when idle.
fn import_dropped_file(state: &mut GenerateState, path: &Path, ctx: &egui::Context) {
    let Some(meta) = crate::sd_metadata::read_generation(path) else {
        state.nodes_status = Some("No generation metadata in that file".into());
        return;
    };

    // Adopt the dropped image's runnable graph so Generate runs *its* workflow
    // (custom nodes and all). Dropping a non-workflow image clears it.
    state.imported_workflow.clone_from(&meta.workflow_api);

    // Fill the prompt + settings (the user opted into both).
    if !meta.positive.trim().is_empty() {
        state.prompt.clone_from(&meta.positive);
    }
    if !meta.negative.trim().is_empty() {
        state.negative.clone_from(&meta.negative);
    }
    if let Some(s) = meta.steps {
        state.steps = (s as i32).clamp(1, 50);
    }
    if let Some(c) = meta.cfg {
        state.cfg = (c as f32).clamp(1.0, 8.0);
    }
    if let Some(seed) = meta.seed
        && seed >= 0 {
            state.seed = seed;
            state.randomize_seed = false;
        }
    if let (Some(w), Some(h)) = (meta.width, meta.height)
        && w > 0 && h > 0 {
            state.width = w as i32;
            state.height = h as i32;
            // Image families drive every aspect tile off a single "Size" edge.
            state.size = (w.max(h) as i32).clamp(256, 2048);
        }

    // Auto-select the LoRAs the generation used, matching installed files by stem
    // (case-insensitive) and applying the recorded strength.
    if !meta.loras.is_empty() {
        refresh_loras(state, ctx);
        let mut matched = 0usize;
        for (name, weight) in &meta.loras {
            let want = name.trim_end_matches(".safetensors");
            if let Some(l) = state
                .loras
                .iter_mut()
                .find(|l| l.file.trim_end_matches(".safetensors").eq_ignore_ascii_case(want))
            {
                l.selected = true;
                l.strength = *weight;
                matched += 1;
            }
        }
        let total = meta.loras.len();
        state.log.push(if matched == total {
            format!("== Selected {total} LoRA(s) from the dropped image")
        } else {
            format!("== Selected {matched}/{total} LoRA(s); the rest aren't installed in models/loras/")
        });
    }

    ctx.request_repaint();

    let nodes = meta.custom_nodes;
    let graph = state.imported_workflow.clone();
    let civitai = meta.civitai;
    // Nothing to fetch (no custom nodes, no runnable graph) → just report.
    if nodes.is_empty() && graph.is_none() {
        state.nodes_status = Some("Imported — no custom nodes used".into());
        return;
    }

    // Download/install the workflow's custom nodes AND any referenced model files
    // it's missing, on a worker — reusing the Log + `running` machinery so
    // progress shows and the orb spins. One install at a time across tabs (see
    // INSTALL_BUSY): the prompt + settings above are already filled either way.
    let Some(install) = InstallGuard::acquire() else {
        state.nodes_status = Some("Another ComfyUI install is running — drop the file again once it finishes".into());
        return;
    };
    let names: Vec<String> = nodes.iter().map(|n| n.name.clone()).collect();
    let (tx, rx) = mpsc::channel();
    state.rx = Some(rx);
    state.running = true;
    state.status = if nodes.is_empty() { "Fetching models…".into() } else { "Installing custom nodes…".into() };
    state.status_err = false;
    let n = nodes.len();
    state.nodes_status = Some(if n == 0 {
        "Fetching models…".to_string()
    } else {
        format!("Installing {n} custom node{}…", if n == 1 { "" } else { "s" })
    });
    if !names.is_empty() {
        state.log.push(format!("== Importing workflow tools: {}", names.join(", ")));
    }
    // Fresh flag: a Stop left over from an earlier job must not cancel this run.
    state.cancel.store(false, Ordering::SeqCst);
    state.stop_between_steps = true;
    let cancel = state.cancel.clone();

    let ctx2 = ctx.clone();
    std::thread::spawn(move || {
        let _install = install;
        let ok = nodes.is_empty() || install_custom_nodes(nodes, &tx, &ctx2, &cancel);
        // Then resolve + download any model files the workflow needs.
        if let Some(graph) = graph
            && !cancel.load(Ordering::SeqCst)
        {
            download_missing_models(&graph, &civitai, &tx, &ctx2, &cancel);
        }
        // Always end on a status — otherwise the header kept the starting
        // "Installing custom nodes…" (or "Stopping…" after a Stop) for good.
        // A cancel isn't an error, same as a cancelled generation.
        let cancelled = cancel.load(Ordering::SeqCst);
        let msg = if cancelled {
            "Import cancelled"
        } else if ok {
            "Import complete"
        } else {
            "Import finished with issues — see Log"
        };
        let _ = tx.send(RunnerMsg::Status(msg.into()));
        let _ = tx.send(RunnerMsg::Done(ok || cancelled));
        ctx2.request_repaint();
    });
}

/// ComfyUI-Manager's canonical model index: maps a model `filename` to a download
/// `url` + `save_path`/`type`. The standard way the ComfyUI ecosystem resolves a
/// bare model filename to a source.
const MODEL_LIST_URL: &str = "https://raw.githubusercontent.com/Comfy-Org/ComfyUI-Manager/main/model-list.json";

/// Resolve + download the model files an imported workflow references but that
/// aren't installed, using ComfyUI-Manager's model index. Best-effort: well-known
/// models (VAEs, SAM, upscalers, common CLIP) resolve; Civitai/community-specific
/// checkpoints usually won't, and are reported for manual download.
fn download_missing_models(
    graph: &str,
    civitai: &[crate::sd_metadata::CivitaiRef],
    tx: &mpsc::Sender<RunnerMsg>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
) {
    let send = |s: String| {
        let _ = tx.send(RunnerMsg::Line(s));
        ctx.request_repaint();
    };
    let label = |s: String| {
        let _ = tx.send(RunnerMsg::Nodes(s));
        ctx.request_repaint();
    };

    let comfy = comfy_base().join("ComfyUI");
    let missing = imported_missing_models(graph, &comfy);
    if missing.is_empty() {
        return;
    }
    send(format!("== Workflow needs {} model file(s) not installed — resolving…", missing.len()));
    label(format!("Downloading {} model(s)…", missing.len()));
    let models_dir = comfy.join("models");
    let mut got = 0usize;

    // Track what's still missing as bare filenames; passes remove what they fetch.
    let mut remaining: Vec<String> = missing
        .iter()
        .map(|n| n.replace('\\', "/").rsplit('/').next().unwrap_or(n).to_string())
        .collect();

    // Stop is honoured between files (a download in flight can't be aborted).
    let stopped = || cancel.load(Ordering::SeqCst);

    // Pass 1 — ComfyUI-Manager's index (well-known VAEs, SAM, upscalers, CLIP…).
    let index = fetch_model_list(&send);
    remaining.retain(|base| match index.get(&base.to_ascii_lowercase()) {
        Some((url, folder)) => {
            let dir = models_dir.join(folder);
            let _ = std::fs::create_dir_all(&dir);
            let dest = dir.join(base);
            if dest.exists() {
                got += 1;
                return false;
            }
            if stopped() {
                return true;
            }
            send(format!("== Downloading {base} → models/{folder}/"));
            if download(url, &dest, &send).is_ok() {
                got += 1;
                false
            } else {
                send(format!("   FAILED to download {base}"));
                true
            }
        }
        None => true,
    });

    // Pass 2 — Civitai resources by version id (the checkpoint + LoRAs the image
    // was made with). Civitai's served filenames often differ from the workflow's
    // local names (e.g. JANIMA_v10 vs JANIMA_V1), so match by resource CATEGORY
    // against what's still missing and fetch each resource's primary file.
    if !remaining.is_empty() && !civitai.is_empty() {
        let cats = referenced_model_cats(graph);
        // Count how many of each category are still missing.
        let mut need: std::collections::HashMap<ModelCat, usize> = std::collections::HashMap::new();
        for r in &remaining {
            if let Some(c) = cats.get(&r.to_ascii_lowercase()) {
                *need.entry(*c).or_default() += 1;
            }
        }
        let key = crate::civitai::load_civitai_key();
        for cref in civitai {
            if stopped() {
                break;
            }
            let cat = air_cat(&cref.kind);
            if need.get(&cat).copied().unwrap_or(0) == 0 {
                continue; // already have every model of this category
            }
            let files = fetch_civitai_version_files(cref.version_id, &send);
            let chosen = files.iter().find(|(_, _, p)| *p).cloned().or_else(|| files.first().cloned());
            let Some((fname, mut url, _)) = chosen else { continue };

            let folder = civitai_folder(&cref.kind);
            let dir = models_dir.join(folder);
            let _ = std::fs::create_dir_all(&dir);
            let dest = dir.join(&fname);
            let downloaded = if dest.exists() {
                true
            } else {
                // Token goes in the query string — Civitai 302-redirects to S3.
                if !key.is_empty() {
                    url.push(if url.contains('?') { '&' } else { '?' });
                    url.push_str("token=");
                    url.push_str(&key);
                }
                send(format!("== Downloading {fname} (Civitai {}) → models/{folder}/", cref.kind));
                if download(&url, &dest, &send).is_ok() {
                    true
                } else {
                    send(format!("   FAILED to download {fname} from Civitai (gated? add an API key in the Civitai panel)"));
                    false
                }
            };
            if !downloaded {
                continue;
            }
            got += 1;
            *need.entry(cat).or_insert(1) = need.get(&cat).copied().unwrap_or(1).saturating_sub(1);
            // Resolve one missing slot of this category (names may differ).
            if let Some(idx) = remaining.iter().position(|r| cats.get(&r.to_ascii_lowercase()) == Some(&cat)) {
                let resolved = remaining.remove(idx);
                if !resolved.eq_ignore_ascii_case(&fname) {
                    send(format!("   note: workflow references '{resolved}' — downloaded as '{fname}'; rename it if the workflow can't find it."));
                }
            }
        }
    }

    if stopped() {
        send(format!("== Cancelled — {} model file(s) not downloaded.", remaining.len()));
        label(format!("Cancelled · {got} model(s) downloaded"));
    } else if remaining.is_empty() {
        send("== All referenced models are present.".into());
        label(format!("{got} model(s) downloaded"));
    } else {
        send(format!(
            "== Couldn't auto-resolve {} model file(s): {}",
            remaining.len(),
            remaining.join(", ")
        ));
        send("   Download those manually into ComfyUI/models/<folder>/ to run this workflow.".into());
        label(format!("{got} downloaded · {} need manual download", remaining.len()));
    }
}

/// Fetch a Civitai model version's downloadable files as `(filename, url, primary)`.
/// Listing needs no token; the download itself may.
fn fetch_civitai_version_files(version_id: i64, send: &dyn Fn(String)) -> Vec<(String, String, bool)> {
    let url = format!("https://civitai.com/api/v1/model-versions/{version_id}");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::NativeTls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .build(),
        )
        .max_redirects(5)
        .build()
        .into();
    let resp = match agent.get(&url).header("User-Agent", "Clarity-TagFlow").call() {
        Ok(r) => r,
        Err(e) => {
            send(format!("   Civitai lookup for version {version_id} failed: {e}"));
            return Vec::new();
        }
    };
    let Ok(json) = read_json(resp) else { return Vec::new() };
    let Some(files) = json.get("files").and_then(|f| f.as_array()) else { return Vec::new() };
    files
        .iter()
        .filter_map(|f| {
            let name = f.get("name").and_then(|v| v.as_str())?.to_string();
            let dl = f.get("downloadUrl").and_then(|v| v.as_str())?.to_string();
            let primary = f.get("primary").and_then(|v| v.as_bool()).unwrap_or(false);
            Some((name, dl, primary))
        })
        .collect()
}

/// Map a Civitai AIR resource kind to its ComfyUI `models/` subfolder.
fn civitai_folder(kind: &str) -> &'static str {
    match kind.to_ascii_lowercase().as_str() {
        "checkpoint" => "checkpoints",
        "lora" | "locon" | "lycoris" | "dora" => "loras",
        "textualinversion" | "embedding" => "embeddings",
        "vae" => "vae",
        "controlnet" => "controlnet",
        "upscaler" => "upscale_models",
        _ => "checkpoints",
    }
}

/// Coarse model category, used to match a Civitai resource (by its AIR kind)
/// against a still-missing model in the workflow when their filenames differ.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ModelCat {
    Checkpoint,
    Lora,
    Vae,
    Clip,
    Controlnet,
    Upscale,
    Sam,
    Other,
}

/// Map a Civitai AIR resource kind to a category.
fn air_cat(kind: &str) -> ModelCat {
    match kind.to_ascii_lowercase().as_str() {
        "checkpoint" => ModelCat::Checkpoint,
        "lora" | "locon" | "lycoris" | "dora" => ModelCat::Lora,
        "vae" => ModelCat::Vae,
        "controlnet" => ModelCat::Controlnet,
        "upscaler" => ModelCat::Upscale,
        _ => ModelCat::Other,
    }
}

/// Map a loader node's input field (disambiguated by class_type where needed) to
/// the model category it loads.
fn field_cat(class_type: &str, key: &str) -> Option<ModelCat> {
    Some(match key {
        "ckpt_name" | "unet_name" => ModelCat::Checkpoint,
        "vae_name" => ModelCat::Vae,
        k if k.starts_with("clip_name") => ModelCat::Clip,
        "lora_name" | "lora" => ModelCat::Lora,
        "control_net_name" => ModelCat::Controlnet,
        "model_name" => match class_type {
            "UpscaleModelLoader" => ModelCat::Upscale,
            "SAMLoader" => ModelCat::Sam,
            _ => return None,
        },
        _ => return None,
    })
}

/// Build `filename(lowercased) → category` for every model file an imported
/// graph references through a recognised loader field — so a Civitai resource of
/// a given kind can be matched to the right missing file even when names differ.
fn referenced_model_cats(graph: &str) -> std::collections::HashMap<String, ModelCat> {
    let mut out = std::collections::HashMap::new();
    let Some(root) = crate::sd_metadata::parse_comfy_json(graph) else { return out };
    let Some(map) = root.as_object() else { return out };
    let base = |s: &str| s.replace('\\', "/").rsplit('/').next().unwrap_or(s).to_ascii_lowercase();
    for node in map.values() {
        let ct = node.get("class_type").and_then(|v| v.as_str()).unwrap_or("");
        let Some(inputs) = node.get("inputs").and_then(|v| v.as_object()) else { continue };
        for (k, v) in inputs {
            if let Some(s) = v.as_str() {
                if let Some(c) = field_cat(ct, k) {
                    out.insert(base(s), c);
                }
            } else if k.starts_with("lora_") && v.is_object() {
                // rgthree Power Lora Loader: nested { lora: "name", on, strength }.
                if let Some(name) = v.get("lora").and_then(|x| x.as_str())
                    && !name.is_empty() {
                        out.insert(base(name), ModelCat::Lora);
                    }
            }
        }
    }
    out
}

/// Fetch ComfyUI-Manager's model index into `filename(lowercased) → (url, folder)`.
/// `folder` is the `save_path` when set (e.g. `sams`, `controlnet/sdxl`), else the
/// `type` (which is the default models/ subfolder name). Empty map on failure.
fn fetch_model_list(send: &dyn Fn(String)) -> std::collections::HashMap<String, (String, String)> {
    let mut out = std::collections::HashMap::new();
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::NativeTls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .build(),
        )
        .max_redirects(5)
        .build()
        .into();
    let resp = match agent.get(MODEL_LIST_URL).header("User-Agent", "Clarity-TagFlow").call() {
        Ok(r) => r,
        Err(e) => {
            send(format!("   model index fetch failed: {e}"));
            return out;
        }
    };
    let Ok(json) = read_json(resp) else { return out };
    let Some(models) = json.get("models").and_then(|m| m.as_array()) else { return out };
    for m in models {
        let (Some(file), Some(url)) = (
            m.get("filename").and_then(|v| v.as_str()),
            m.get("url").and_then(|v| v.as_str()),
        ) else {
            continue;
        };
        if file.is_empty() || url.is_empty() {
            continue;
        }
        let save_path = m.get("save_path").and_then(|v| v.as_str()).unwrap_or("default");
        let ty = m.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let folder = if save_path != "default" && !save_path.is_empty() {
            save_path.to_string()
        } else {
            ty.to_string()
        };
        if folder.is_empty() {
            continue;
        }
        out.entry(file.to_ascii_lowercase()).or_insert((url.to_string(), folder));
    }
    out
}

/// Download + install the given custom nodes into ComfyUI's `custom_nodes/`
/// (GitHub zip → unzip → pip-install its `requirements.txt`). Returns true when
/// every node ended up installed. Progress + the corner label go through `tx`.
fn install_custom_nodes(
    nodes: Vec<crate::sd_metadata::CustomNodeRef>,
    tx: &mpsc::Sender<RunnerMsg>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
) -> bool {
    let send = |s: String| {
        let _ = tx.send(RunnerMsg::Line(s));
        ctx.request_repaint();
    };
    let label = |s: String| {
        let _ = tx.send(RunnerMsg::Nodes(s));
        ctx.request_repaint();
    };

    let comfy = comfy_base().join("ComfyUI");
    if !comfy.join("main.py").exists() {
        send("ERROR: ComfyUI isn't installed yet — run Setup Requirements first.".into());
        label("Install ComfyUI first".into());
        return false;
    }
    let custom_dir = comfy.join("custom_nodes");
    let _ = std::fs::create_dir_all(&custom_dir);

    // The bundled standalone Python, for each node's requirements.
    let py = if cfg!(windows) {
        comfy_base().join("python").join("python.exe")
    } else {
        comfy_base().join("python").join("bin").join("python3")
    };
    let py = py.to_string_lossy().to_string();

    let total = nodes.len();
    let mut ok_count = 0usize;
    for (i, node) in nodes.iter().enumerate() {
        // Stop is honoured between nodes (a download or pip run in flight
        // can't be aborted safely).
        if cancel.load(Ordering::SeqCst) {
            send("== Cancelled — the remaining custom nodes weren't installed.".into());
            break;
        }
        label(format!("Installing {}/{}: {}", i + 1, total, node.name));
        send(format!("== [{}/{}] {}", i + 1, total, node.name));

        // Resolve a GitHub repo: prefer the embedded aux_id, else the registry.
        let repo = match &node.repo {
            Some(r) => Some(r.clone()),
            None => node.cnr_id.as_deref().and_then(|id| resolve_cnr_repo(id, &send)),
        };
        let Some(repo) = repo else {
            send(format!("   skipped {} — couldn't resolve a download source", node.name));
            continue;
        };

        match install_one_repo(&repo, &custom_dir, &send) {
            // Only (re)install requirements for a *freshly downloaded* node —
            // re-running pip for already-present nodes on every drop is slow and
            // pointless (their deps are already satisfied).
            Some((dir, newly_installed)) => {
                if newly_installed {
                    let reqs = dir.join("requirements.txt");
                    if reqs.exists() {
                        send(format!("   installing {} requirements…", node.name));
                        let _ = pip_retry(&comfy, &py, &["-m", "pip", "install", "-r", &reqs.to_string_lossy()], &send);
                    }
                }
                ok_count += 1;
            }
            None => send(format!("   FAILED to download {repo}")),
        }
    }

    // New nodes only register when ComfyUI (re)starts. Not stopped here: the
    // server is shared, and another tab may be mid-job on it — the next
    // generation restarts it once nothing is running (see run_generate).
    SERVER_RESTART_PENDING.store(true, Ordering::SeqCst);
    if ok_count == total {
        label(format!("{total} custom node{} added", if total == 1 { "" } else { "s" }));
        send("== Done. ComfyUI will relaunch with the new nodes on the next generation.".into());
        true
    } else {
        label(format!("{ok_count}/{total} custom nodes added — see Log"));
        send(format!("== Finished with issues: {ok_count}/{total} installed."));
        false
    }
}

/// Download a GitHub repo (`owner/name`) as a zip and unpack it into
/// `custom_dir/<name>`. Tries the `main` branch, then `master`, then the repo's
/// actual default branch (looked up via the GitHub API — this handles repos on
/// `Main`, `dev`, etc.). Returns the installed dir + whether it was *newly*
/// downloaded (`false` = already present, so the caller can skip re-running its
/// requirements). `None` on failure.
fn install_one_repo(repo: &str, custom_dir: &Path, send: &dyn Fn(String)) -> Option<(PathBuf, bool)> {
    let name = repo.rsplit('/').next().unwrap_or(repo);
    let dest = custom_dir.join(name);
    if dest.exists() {
        send(format!("   {name} already installed"));
        return Some((dest, false));
    }

    let mut tried = Vec::new();
    let try_branch = |branch: &str, send: &dyn Fn(String)| -> bool {
        let url = format!("https://github.com/{repo}/archive/refs/heads/{branch}.zip");
        let zip = custom_dir.join(format!(".{name}-{branch}.zip"));
        if download(&url, &zip, send).is_err() {
            let _ = std::fs::remove_file(&zip);
            return false;
        }
        let ok = extract_repo_zip(&zip, custom_dir, name);
        let _ = std::fs::remove_file(&zip);
        ok
    };

    for branch in ["main", "master"] {
        tried.push(branch.to_string());
        if try_branch(branch, send) {
            return Some((dest, true));
        }
    }
    // Neither default worked — ask GitHub for the repo's real default branch.
    if let Some(branch) = github_default_branch(repo, send)
        && !tried.contains(&branch) && try_branch(&branch, send) {
            return Some((dest, true));
        }
    None
}

/// Unzip a downloaded GitHub archive into `custom_dir`, renaming its single
/// top-level folder (named like `<repo>-<branch>` or `<owner>-<repo>-<sha>`) to
/// `custom_dir/<name>`. Robust to whatever the archive's root dir is called.
fn extract_repo_zip(zip: &Path, custom_dir: &Path, name: &str) -> bool {
    let tmp = custom_dir.join(format!(".import_{name}"));
    let _ = std::fs::remove_dir_all(&tmp);
    if std::fs::create_dir_all(&tmp).is_err() || unzip(zip, &tmp).is_err() {
        let _ = std::fs::remove_dir_all(&tmp);
        return false;
    }
    // The archive contains exactly one top-level directory — move it to <name>.
    let root = std::fs::read_dir(&tmp)
        .ok()
        .and_then(|mut it| it.find_map(|e| e.ok().map(|e| e.path()).filter(|p| p.is_dir())));
    let ok = match root {
        Some(src) => {
            let dest = custom_dir.join(name);
            let _ = std::fs::remove_dir_all(&dest);
            std::fs::rename(&src, &dest).is_ok()
        }
        None => false,
    };
    let _ = std::fs::remove_dir_all(&tmp);
    ok
}

/// Look up a GitHub repo's default branch (`owner/repo` → e.g. `Main`, `dev`)
/// via the public API. Needs a `User-Agent` (GitHub rejects requests without
/// one). Best-effort: `None` if the API can't be reached or parsed.
fn github_default_branch(repo: &str, send: &dyn Fn(String)) -> Option<String> {
    let url = format!("https://api.github.com/repos/{repo}");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::NativeTls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .build(),
        )
        .max_redirects(5)
        .build()
        .into();
    let resp = agent.get(&url).header("User-Agent", "Clarity-TagFlow").call().ok()?;
    let v = read_json(resp).ok()?;
    let branch = v.get("default_branch").and_then(|x| x.as_str())?.to_string();
    send(format!("   default branch for {repo} is {branch}"));
    Some(branch)
}

/// Resolve a Comfy-registry node id to its GitHub `owner/repo` via the public
/// registry API. Best-effort: `None` (logged) if it can't be resolved.
fn resolve_cnr_repo(id: &str, send: &dyn Fn(String)) -> Option<String> {
    let url = format!("https://api.comfy.org/nodes/{id}");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::NativeTls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .build(),
        )
        .max_redirects(5)
        .build()
        .into();
    let resp = agent.get(&url).call().ok()?;
    let v = read_json(resp).ok()?;
    let repo_url = v
        .get("repository")
        .and_then(|x| x.as_str())
        .or_else(|| v.get("repository_url").and_then(|x| x.as_str()))?;
    let repo = github_owner_repo(repo_url)?;
    send(format!("   resolved {id} → {repo}"));
    Some(repo)
}

/// Pull `owner/repo` out of a GitHub URL (`https://github.com/owner/repo[.git]`).
fn github_owner_repo(url: &str) -> Option<String> {
    let s = url.trim().trim_end_matches('/');
    let s = s.strip_suffix(".git").unwrap_or(s);
    let rest = s.split("github.com/").nth(1)?;
    let mut it = rest.split('/');
    let owner = it.next()?;
    let name = it.next()?;
    if owner.is_empty() || name.is_empty() {
        return None;
    }
    Some(format!("{owner}/{name}"))
}

/// Which of the tab's settings [`override_imported`] actually wrote into an
/// imported graph — the only ones the PNG metadata can vouch for.
#[derive(Clone, Copy, Default)]
struct ImportedOverrides {
    prompt: bool,
    negative: bool,
    seed: bool,
}

/// Swap the current prompt / negative / seed into an imported ComfyUI API graph,
/// leaving everything else (model, steps, cfg, size, custom nodes) exactly as the
/// dropped image had it. Returns the edited graph plus what was swapped in, or
/// `None` if it can't be parsed (the caller then runs it verbatim). Steps/CFG/size
/// are intentionally left alone — they're part of the imported recipe and
/// overriding every sampler would break multi-stage (e.g. upscale) workflows.
fn override_imported(graph: &str, job: &GenJob) -> Option<(serde_json::Value, ImportedOverrides)> {
    use serde_json::json;
    let mut root: serde_json::Value = crate::sd_metadata::parse_comfy_json(graph)?;

    // Find which CLIPTextEncode nodes feed each sampler's positive/negative, by
    // tracing links on a read-only snapshot before mutating.
    let snap = root.clone();
    let snap_map = snap.as_object()?;
    let mut pos_ids = std::collections::BTreeSet::new();
    let mut neg_ids = std::collections::BTreeSet::new();
    for node in snap_map.values() {
        let ct = node.get("class_type").and_then(|v| v.as_str()).unwrap_or("");
        if ct.starts_with("KSampler") {
            let inp = node.get("inputs");
            if let Some(id) = inp.and_then(|i| trace_encode_id(snap_map, i.get("positive"), 0)) {
                pos_ids.insert(id);
            }
            if let Some(id) = inp.and_then(|i| trace_encode_id(snap_map, i.get("negative"), 0)) {
                neg_ids.insert(id);
            }
        }
    }

    let map = root.as_object_mut()?;
    let mut applied = ImportedOverrides::default();
    for (id, node) in map.iter_mut() {
        let ct = node.get("class_type").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let Some(inputs) = node.get_mut("inputs").and_then(|v| v.as_object_mut()) else { continue };
        if ct.starts_with("KSampler") {
            if inputs.contains_key("seed") {
                inputs.insert("seed".into(), json!(job.seed));
                applied.seed = true;
            }
            if inputs.contains_key("noise_seed") {
                inputs.insert("noise_seed".into(), json!(job.seed));
                applied.seed = true;
            }
        }
        if pos_ids.contains(id.as_str()) && inputs.get("text").is_some_and(|t| t.is_string()) {
            inputs.insert("text".into(), json!(with_embeds(&job.prompt, &job.pos_embeds)));
            applied.prompt = true;
        }
        if neg_ids.contains(id.as_str()) && inputs.get("text").is_some_and(|t| t.is_string()) {
            inputs.insert("text".into(), json!(with_embeds(&job.negative, &job.neg_embeds)));
            applied.negative = true;
        }
    }
    Some((root, applied))
}

/// Scan an imported API graph for the model files it references (checkpoints,
/// UNet/CLIP/VAE, LoRAs, upscale/SAM models, …) and return those **not present**
/// under `comfy/models/`. The API `prompt` only contains nodes that actually
/// execute (bypassed nodes are excluded), so anything here is genuinely required.
/// Lets us tell the user exactly what's missing instead of surfacing an opaque
/// ComfyUI error.
fn imported_missing_models(graph: &str, comfy: &Path) -> Vec<String> {
    let Some(root) = crate::sd_metadata::parse_comfy_json(graph) else { return Vec::new() };
    let Some(map) = root.as_object() else { return Vec::new() };

    const EXTS: &[&str] = &["safetensors", "ckpt", "pth", "pt", "gguf", "bin", "sft", "onnx"];
    let is_model = |s: &str| {
        let l = s.to_ascii_lowercase();
        EXTS.iter().any(|e| l.ends_with(&format!(".{e}")))
    };
    let basename = |s: &str| s.replace('\\', "/").rsplit('/').next().unwrap_or(s).to_ascii_lowercase();

    // Referenced model files (any string input whose value looks like a weight
    // file — robust to the many custom loader nodes / field names out there).
    let mut referenced: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut display: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    for node in map.values() {
        if let Some(inputs) = node.get("inputs").and_then(|v| v.as_object()) {
            for v in inputs.values() {
                if let Some(s) = v.as_str()
                    && is_model(s) {
                        let b = basename(s);
                        display.entry(b.clone()).or_insert_with(|| s.to_string());
                        referenced.insert(b);
                    }
            }
        }
    }
    if referenced.is_empty() {
        return Vec::new();
    }

    // Everything actually installed under models/ (recursively).
    fn walk(dir: &Path, out: &mut std::collections::BTreeSet<String>, depth: u32) {
        if depth > 6 {
            return;
        }
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out, depth + 1);
                } else if let Some(n) = p.file_name().and_then(|n| n.to_str()) {
                    out.insert(n.to_ascii_lowercase());
                }
            }
        }
    }
    let mut installed = std::collections::BTreeSet::new();
    walk(&comfy.join("models"), &mut installed, 0);

    referenced
        .into_iter()
        .filter(|r| !installed.contains(r))
        .map(|r| display.get(&r).cloned().unwrap_or(r))
        .collect()
}

/// Follow a ComfyUI API link (`[node_id, slot]`) to the `CLIPTextEncode` node id
/// that ultimately feeds it (through pass-through conditioning nodes). Depth-
/// guarded against malformed graphs.
fn trace_encode_id(
    map: &serde_json::Map<String, serde_json::Value>,
    link: Option<&serde_json::Value>,
    depth: u32,
) -> Option<String> {
    if depth > 64 {
        return None;
    }
    let arr = link?.as_array()?;
    let id = arr
        .first()
        .and_then(|v| v.as_str().map(|s| s.to_string()).or_else(|| v.as_i64().map(|n| n.to_string())))?;
    let node = map.get(&id)?;
    let ct = node.get("class_type").and_then(|v| v.as_str()).unwrap_or("");
    if ct == "CLIPTextEncode" || ct == "CLIPTextEncodeSDXL" {
        return Some(id);
    }
    if ct == "ConditioningZeroOut" {
        return None;
    }
    let inputs = node.get("inputs")?;
    for key in ["conditioning", "positive", "negative", "text"] {
        if let Some(next) = inputs.get(key)
            && next.is_array()
                && let Some(r) = trace_encode_id(map, Some(next), depth + 1) {
                    return Some(r);
                }
    }
    None
}

struct GenJob {
    model: GenModel,
    prompt: String,
    steps: i32,
    guidance: f32,
    width: i32,
    height: i32,
    seed: i64,
    /// An auto-detected installed checkpoint to use instead of the model's
    /// built-in default (SDXL only); `None` uses the built-in checkpoint.
    checkpoint: Option<String>,
    /// Selected LoRAs (filename, weight) — chained into the workflow.
    loras: Vec<(String, f32)>,
    /// Selected embeddings as `embedding:<name>` tokens, split by polarity and
    /// space-joined — appended to the positive / negative encoder text.
    pos_embeds: String,
    neg_embeds: String,
    /// User's negative prompt — prepended to each family's built-in quality
    /// negative in the negative encoder. Empty = just the built-in negative.
    negative: String,
    /// Video (LTX): frame count + playback rate.
    frames: i32,
    fps: i32,
    /// Video (LTX): animate `src_image` (image-to-video) instead of text-to-video.
    i2v: bool,
    src_image: Option<PathBuf>,
    /// An imported ComfyUI API graph to run verbatim (with prompt/negative/seed
    /// swapped in) instead of the built-in pipeline. `None` = built-in.
    imported_workflow: Option<String>,
    /// Where the result is saved (`None`: this family's outputs folder).
    out_dir: Option<PathBuf>,
    /// A Link device's job (run here for another PC): ComfyUI's own copies of
    /// its start image and result are removed once the result is fetched —
    /// the other PC's pictures don't stay on this one.
    remote: bool,
}

fn run_generate(job: GenJob, tx: &mpsc::Sender<RunnerMsg>, ctx: &egui::Context, cancel: &AtomicBool) -> bool {
    let send = |s: String| {
        let _ = tx.send(RunnerMsg::Line(s));
        ctx.request_repaint();
    };
    let status = |s: &str| {
        let _ = tx.send(RunnerMsg::Status(s.to_string()));
        ctx.request_repaint();
    };

    let base = comfy_base();
    let comfy = base.join("ComfyUI");
    let py = if cfg!(windows) {
        base.join("python").join("python.exe")
    } else {
        base.join("python").join("bin").join("python3")
    };

    // 0 — pre-flight: make sure this variant's model files are actually on disk.
    // Without this, a missing file only surfaces as an opaque HTTP 400 from the
    // queue endpoint (e.g. picking the bf16 encoder before it was downloaded).
    // An imported workflow references its own models (not this tab's built-in
    // variant), so check those instead — and name exactly what's missing.
    if let Some(graph) = &job.imported_workflow {
        let missing = imported_missing_models(graph, &comfy);
        if !missing.is_empty() {
            send(format!(
                "ERROR: the imported workflow needs {} model file(s) you don't have installed: {}. \
                 Put them in ComfyUI/models/ (matching the loader's folder), or clear the imported \
                 workflow from the + menu to use the built-in pipeline.",
                missing.len(),
                missing.join(", ")
            ));
            return false;
        }
    } else {
        let missing = missing_files(job.model, job.checkpoint.as_deref());
        if !missing.is_empty() {
            send(format!(
                "ERROR: this model isn't fully downloaded — select this variant and click \
                 Setup Requirements. Missing file(s): {}",
                missing.join(", ")
            ));
            return false;
        }
        // MiniMax H3's nodes came with ComfyUI 0.30: on an older one the
        // queue would only answer that a node doesn't exist.
        if job.model.family() == GenFamily::MiniMax
            && let Some(have) = comfyui_installed_version().filter(|v| comfy_older_than(v, H3_MIN_COMFY))
        {
            send(format!(
                "ERROR: MiniMax H3 needs ComfyUI {}.{} or newer — this one is {have}. Update ComfyUI in \
                 Settings → Updates, then try again.",
                H3_MIN_COMFY.0, H3_MIN_COMFY.1
            ));
            return false;
        }
    }

    // 1 — make sure the ComfyUI server is up. For checkpoint-picker families,
    // register the extra checkpoint folders first; if that config changed, the
    // running server must be restarted to pick it up (paths load at startup only).
    // So must one that's missing a drag-drop import's new custom nodes. Wait for
    // the queue to empty first: the server is shared, and stopping it would kill
    // another tab's job.
    if job.model.family().uses_checkpoint_picker() && ensure_checkpoint_paths(&comfy) {
        SERVER_RESTART_PENDING.store(true, Ordering::SeqCst);
    }
    if SERVER_RESTART_PENDING.load(Ordering::SeqCst) && ping() {
        status("Restarting ComfyUI to load new nodes / model folders…");
        if !wait_until_idle(cancel, &status) {
            send("== Cancelled".into());
            status("Cancelled");
            return true;
        }
        // swap: when two tabs get here together, only one restarts it.
        if SERVER_RESTART_PENDING.swap(false, Ordering::SeqCst) {
            stop_server();
        }
    }
    // (A ComfyUI the user runs themselves — an AMD build, say — that's slow to
    // answer is waited for: launching the app's own beside it would only fail,
    // or on a card that isn't NVIDIA say it needs one.)
    let up = ping() || match wait_for_foreign_server(cancel, &status) {
        Some(answered) => answered,
        None => {
            send("== Cancelled".into());
            status("Cancelled");
            return true;
        }
    };
    // On AMD's PyTorch the chat model and the image model can't share the
    // graphics card (seen on a Radeon 8060S, whatever "Take turns on the
    // graphics card" says): ComfyUI doesn't come up while the chat model is
    // on it — it stops where it sets the card up — and one already running
    // draws a picture of coloured noise with the models it had loaded. So
    // the chat model goes before the run (it loads again with the next
    // message), and a ComfyUI that was running beside it loads its models
    // afresh.
    if torch_is_rocm(&base) && crate::llm::worker_loaded() {
        status("Freeing the graphics card…");
        send("== Freeing the graphics card for the image model (the chat model loads again with your next message)…".into());
        crate::llm::release_shared_worker();
        if up {
            free_server_models();
        }
    }
    // A chat model that has just stepped aside for this run (the work
    // assistant's) is still freeing its memory: let it finish first.
    crate::llm::wait_for_retired(std::time::Duration::from_secs(60));
    if !up {
        // (Said in the log: which ComfyUI a run used is otherwise a guess.)
        send(if port_taken() {
            "== Something holds port 8188 but isn't answering as ComfyUI — starting the app's own.".into()
        } else {
            "== No ComfyUI is running on port 8188 — starting the app's own.".into()
        });
        // A Radeon whose ComfyUI got the NVIDIA build of PyTorch (every Setup
        // before 6.2.15 installed it, over AMD's): put AMD's back first, or
        // the server ends at startup with "Found no NVIDIA driver".
        if !torch_is_rocm(&base)
            && let Some(card) = crate::voice::rocm_card()
        {
            status("Installing AMD's PyTorch…");
            send(format!(
                "== ComfyUI here has the NVIDIA build of PyTorch, which can't run on the {card}: installing AMD's (ROCm 7.2.1 — a few GB, one time)…"
            ));
            let installed = match InstallGuard::acquire() {
                Some(_install) => install_amd_torch(&base, &py.to_string_lossy(), &send),
                None => {
                    send("ERROR: another ComfyUI Setup or import is running — try again when it's done".into());
                    false
                }
            };
            if !installed {
                return false;
            }
        }
        if DIAG {
            send(format!("[debug] launching ComfyUI — chat model loaded={} — {}", crate::llm::worker_loaded(), diag_vram()));
        }
        status("Starting ComfyUI…");
        match start_server(&comfy, &py, &send, cancel) {
            Ok(true) => {}
            Ok(false) => {
                send("== Cancelled".into());
                status("Cancelled");
                return true;
            }
            Err(e) => {
                send(format!("ERROR: {e}"));
                send_server_log_tail(&send);
                return false;
            }
        }
    }

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(30)))
        .build()
        .into();

    // Remember where the server log is now, so we only read THIS run's progress.
    let log_path = base.join("comfyui-server.log");
    let log_offset = std::fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);

    // 2 — image source. Image-to-video uploads the selected frame. LTX-2.3's
    // unified graph also needs *a* valid image for text-to-video (it's bypassed),
    // so upload a neutral blank in that case.
    let mut image_name: Option<String> = None;
    // A Link device's start image, removed from ComfyUI's input folder when
    // the job ends (however it ends).
    let forget_input = ForgetComfyFile::new(&comfy, "input");
    let ltx2 = job.model == GenModel::Ltx2Distilled;
    if job.i2v {
        if let Some(src) = &job.src_image {
            status("Uploading source image…");
            match upload_image(&agent, src) {
                Ok(name) => {
                    send(format!("== Uploaded {name}"));
                    if job.remote {
                        forget_input.set("", &name);
                    }
                    image_name = Some(name);
                }
                Err(e) => {
                    send(format!("ERROR: image upload failed: {e}"));
                    return false;
                }
            }
        }
    } else if ltx2 {
        // Neutral 1280×704 gray frame; bypassed by the workflow but must exist.
        let png = blank_png(1280, 704);
        match upload_image_bytes(&agent, "clarity_blank.png", png) {
            Ok(name) => image_name = Some(name),
            Err(e) => {
                send(format!("ERROR: blank-image upload failed: {e}"));
                return false;
            }
        }
    }

    // Queue the workflow. Scope `http_status_as_error(false)` to THIS request so a
    // 4xx returns a readable body instead of a bare status code — ComfyUI puts the
    // real reason (missing model, bad node input) in the body's `error`/`node_errors`.
    status("Queuing…");
    // What got swapped into an imported graph — all the PNG metadata can vouch for.
    let mut applied = ImportedOverrides::default();
    let wf = match &job.imported_workflow {
        // Run the dropped image's own graph (custom nodes and all), swapping in
        // the current prompt / negative / seed. Falls back to verbatim if the
        // graph can't be parsed for substitution.
        Some(graph) => {
            send("== Using imported workflow (custom nodes)".into());
            match override_imported(graph, &job) {
                Some((wf, a)) => {
                    applied = a;
                    wf
                }
                None => crate::sd_metadata::parse_comfy_json(graph).unwrap_or(serde_json::Value::Null),
            }
        }
        None => build_workflow(&job, image_name.as_deref()),
    };
    let body = serde_json::json!({ "prompt": wf, "client_id": "clarity-tagflow" }).to_string();
    let resp = match agent
        .post(&format!("{SERVER_URL}/prompt"))
        .config()
        .http_status_as_error(false)
        .build()
        .header("Content-Type", "application/json")
        .send(body.as_str())
    {
        Ok(r) => r,
        Err(e) => {
            send(format!("ERROR: queue request failed: {e}"));
            return false;
        }
    };
    let code = resp.status().as_u16();
    let json: serde_json::Value = match read_json(resp) {
        Ok(j) => j,
        Err(e) => {
            send(format!("ERROR: bad queue response (HTTP {code}): {e}"));
            return false;
        }
    };
    // A rejected job comes back as 4xx and/or a populated `node_errors` — pull out
    // ComfyUI's human-readable reason rather than reporting just the status.
    let node_errs = json.get("node_errors").filter(|v| v.is_object() && !v.as_object().unwrap().is_empty());
    if code >= 400 || node_errs.is_some() {
        // Prefer node_errors (names the offending node + input/file), then the
        // generic top-level error message, then the raw error object.
        let detail = node_errs
            .map(|e| e.to_string())
            .or_else(|| {
                json.get("error")
                    .and_then(|e| e.get("message").and_then(|m| m.as_str()).map(str::to_string))
            })
            .or_else(|| json.get("error").map(|e| e.to_string()))
            .unwrap_or_else(|| "no detail".into());
        send(format!("ERROR: ComfyUI rejected the job (HTTP {code}): {detail}"));
        return false;
    }
    let Some(prompt_id) = json.get("prompt_id").and_then(|v| v.as_str()).map(str::to_string) else {
        send("ERROR: no prompt_id in response".into());
        return false;
    };

    // 3 — poll /history until the output is ready. Save nodes report their files
    // under "images" (SaveImage/SaveWEBM/SaveVideo) or "gifs"; the node id varies
    // per workflow, so scan all output nodes. Images allow ~10 min (Flux is slow
    // on first load); video allows ~60 min — Wan 2.2 5B at its native 1280×704
    // can run ~45 s/step on a 16 GB laptop (no cu130 fp8 kernels → fp16 fallback
    // + VRAM offloading), so a full clip is 20-30 min. The user can Stop anytime.
    let is_video = job.model.family().is_video();
    let max_polls = if is_video { 7200 } else { 1200 };
    // The job is queued, and nothing is drawn until its models are loaded:
    // "Generating…" waits for the first step.
    status("Warming up…");
    let mut images: Option<serde_json::Value> = None;
    // Consecutive polls that found nothing listening on the port.
    let mut refused = 0u32;
    for _ in 0..max_polls {
        if cancel.load(Ordering::SeqCst) {
            // Cancel only THIS job, then bail out without flagging an error. The
            // server is shared by every Generate tab, and a bare /interrupt stops
            // whatever is executing — possibly another tab's job. So drop ours
            // from the pending queue first (then it can't start), and interrupt
            // only if it's the one running. (Recent ComfyUI also honours a
            // prompt_id on /interrupt; older builds ignore the body — hence the
            // queue check.)
            let _ = agent
                .post(&format!("{SERVER_URL}/queue"))
                .header("Content-Type", "application/json")
                .send(serde_json::json!({ "delete": [prompt_id] }).to_string().as_str());
            if server_queue().is_some_and(|q| queue_has(&q, "queue_running", &prompt_id)) {
                let _ = agent
                    .post(&format!("{SERVER_URL}/interrupt"))
                    .header("Content-Type", "application/json")
                    .send(serde_json::json!({ "prompt_id": prompt_id }).to_string().as_str());
            }
            send("== Cancelled".into());
            status("Cancelled");
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
        // Live step progress, parsed from the server's tqdm output → shown by the orb.
        if let Some(pct) = read_progress(&log_path, log_offset) {
            status(&format!("Generating… {pct}%"));
        }
        let h = match agent.get(&format!("{SERVER_URL}/history/{prompt_id}")).call() {
            Ok(h) => {
                refused = 0;
                h
            }
            // Nothing listening: the server died mid-job (crash, OOM kill). Fail
            // now, with its log, instead of polling a dead port for up to an
            // hour — at once when it's our own process that exited, after a
            // short run of refusals for a server we didn't launch.
            Err(ureq::Error::Io(e)) if e.kind() == std::io::ErrorKind::ConnectionRefused => {
                refused += 1;
                let exited = server_exit_status();
                if exited.is_some() || refused >= 20 {
                    send(match exited {
                        Some(st) => format!("ERROR: ComfyUI exited during the job ({st})"),
                        None => "ERROR: lost the connection to ComfyUI — it stopped responding".into(),
                    });
                    send_server_log_tail(&send);
                    return false;
                }
                continue;
            }
            Err(_) => {
                refused = 0;
                continue;
            }
        };
        let Ok(hist) = read_json(h) else { continue };
        let Some(entry) = hist.get(&prompt_id) else { continue };
        // Surface a node error if the run failed.
        if entry.get("status").and_then(|s| s.get("status_str")).and_then(|v| v.as_str()) == Some("error") {
            send(format!("ERROR: generation failed: {}", entry.get("status").cloned().unwrap_or_default()));
            return false;
        }
        if let Some(outs) = entry.get("outputs").and_then(|o| o.as_object()) {
            let found = outs.values().find_map(|n| {
                n.get("images").or_else(|| n.get("gifs")).filter(|v| v.as_array().is_some_and(|a| !a.is_empty()))
            });
            if let Some(imgs) = found {
                images = Some(imgs.clone());
                break;
            }
        }
    }
    let Some(images) = images else {
        send("ERROR: timed out waiting for the output".into());
        return false;
    };
    let Some(img0) = images.as_array().and_then(|a| a.first()) else {
        send("ERROR: no output produced".into());
        return false;
    };
    let filename = img0.get("filename").and_then(|v| v.as_str()).unwrap_or("");
    let subfolder = img0.get("subfolder").and_then(|v| v.as_str()).unwrap_or("");
    let kind = img0.get("type").and_then(|v| v.as_str()).unwrap_or("output");
    // A Link device's result: ComfyUI's own copy goes once it's fetched.
    let forget_output = ForgetComfyFile::new(&comfy, "output");
    if job.remote {
        forget_output.set(subfolder, filename);
    }

    // 4 — fetch the bytes and save them into our outputs dir.
    status("Saving…");
    let view = format!(
        "{SERVER_URL}/view?filename={}&subfolder={}&type={}",
        urlencode(filename),
        urlencode(subfolder),
        kind
    );
    let bytes = match agent.get(&view).call().map_err(|e| e.to_string()).and_then(read_bytes) {
        Ok(b) => b,
        Err(e) => {
            send(format!("ERROR: fetching output failed: {e}"));
            return false;
        }
    };
    let outdir = job.out_dir.clone().unwrap_or_else(|| base.join("outputs").join(job.model.family().out_dir()));
    let _ = std::fs::create_dir_all(&outdir);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if is_video {
        // Video: keep ComfyUI's container extension (webm) and write raw — the PNG
        // metadata stamping below is image-only.
        let ext = Path::new(filename).extension().and_then(|e| e.to_str()).unwrap_or("webm");
        let dest = outdir.join(format!("gen_{stamp}.{ext}"));
        if let Err(e) = std::fs::write(&dest, &bytes) {
            send(format!("ERROR: could not save video: {e}"));
            return false;
        }
        send(format!("== Saved {}", dest.display()));
        let _ = tx.send(RunnerMsg::Output(dest));
        status("Done");
        return true;
    }
    let dest = outdir.join(format!("gen_{stamp}.png"));
    // Stamp A1111-style generation metadata (incl. the Clarity TagFlow version) so
    // sites like Civitai surface the prompt/settings and attribute the tool.
    let bytes = add_png_text(&bytes, "parameters", &build_params(&job, applied));
    if let Err(e) = std::fs::write(&dest, &bytes) {
        send(format!("ERROR: could not save image: {e}"));
        return false;
    }
    send(format!("== Saved {}", dest.display()));
    let _ = tx.send(RunnerMsg::Output(dest));
    status("Done");
    true
}

/// Deletes a file from ComfyUI's input or output folder when dropped, if one
/// was named — a Link device's start image and result, which mustn't stay on
/// this PC. Only plain names inside that folder are touched.
struct ForgetComfyFile {
    dir: PathBuf,
    file: std::cell::RefCell<Option<PathBuf>>,
}

impl ForgetComfyFile {
    fn new(comfy: &Path, kind: &str) -> ForgetComfyFile {
        ForgetComfyFile { dir: comfy.join(kind), file: std::cell::RefCell::new(None) }
    }

    fn set(&self, subfolder: &str, name: &str) {
        let plain = |s: &str| !s.is_empty() && s != "." && s != ".." && !s.contains(['/', '\\', ':']);
        if !plain(name) {
            return;
        }
        let mut path = self.dir.clone();
        for part in subfolder.split(['/', '\\']).filter(|p| !p.is_empty()) {
            if !plain(part) {
                return;
            }
            path.push(part);
        }
        path.push(name);
        *self.file.borrow_mut() = Some(path);
    }
}

impl Drop for ForgetComfyFile {
    fn drop(&mut self) {
        if let Some(p) = self.file.borrow_mut().take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Upload an image file to ComfyUI's input dir so a LoadImage node can reference
/// it by the returned name. Used for LTX image-to-video.
fn upload_image(agent: &ureq::Agent, path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "source.png".to_string());
    upload_image_bytes(agent, &name, bytes)
}

/// Upload raw image bytes (multipart/form-data) under `name`; returns the
/// server-side filename.
fn upload_image_bytes(agent: &ureq::Agent, name: &str, bytes: Vec<u8>) -> Result<String, String> {
    let boundary = "----claritytagflowboundary";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&bytes);
    body.extend_from_slice(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n").as_bytes());

    let resp = agent
        .post(&format!("{SERVER_URL}/upload/image"))
        .header("Content-Type", &format!("multipart/form-data; boundary={boundary}"))
        .send(&body[..])
        .map_err(|e| e.to_string())?;
    let json = read_json(resp)?;
    // ComfyUI returns {"name": "...", "subfolder": "", "type": "input"}.
    json.get("name")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| "no name in upload response".to_string())
}

/// A solid-gray PNG of the given size — used as the (bypassed) LoadImage source
/// for LTX-2.3 text-to-video, whose unified graph still requires a valid image.
fn blank_png(w: u32, h: u32) -> Vec<u8> {
    let img = image::RgbImage::from_pixel(w, h, image::Rgb([127, 127, 127]));
    let mut buf = std::io::Cursor::new(Vec::new());
    let _ = image::DynamicImage::ImageRgb8(img).write_to(&mut buf, image::ImageFormat::Png);
    buf.into_inner()
}

/// Build an A1111-style `parameters` string for the PNG metadata, recording what
/// the workflow really ran with — the Details panel, the Civitai panel and
/// uploads read this block ahead of ComfyUI's own graph. The trailing
/// `Version:` field is how generators attribute themselves (Civitai shows it).
fn build_params(job: &GenJob, applied: ImportedOverrides) -> String {
    let version = format!("Version: Clarity TagFlow v{}", env!("CARGO_PKG_VERSION"));
    if job.imported_workflow.is_some() {
        // An imported graph ran its own model, sampler, steps, CFG, size and
        // LoRA loaders (the tab only holds clamped copies of the dropped image's
        // values), so record just what was swapped into it; the ComfyUI `prompt`
        // chunk saved alongside has the rest. Without a `Steps:` key readers
        // treat this as a note rather than a full parameter block.
        let mut lines = Vec::new();
        if applied.prompt {
            lines.push(with_embeds(&job.prompt, &job.pos_embeds));
        }
        let neg = with_embeds(&job.negative, &job.neg_embeds);
        if applied.negative && !neg.is_empty() {
            lines.push(format!("Negative prompt: {neg}"));
        }
        lines.push(if applied.seed { format!("Seed: {}, {version}", job.seed) } else { version });
        return lines.join("\n");
    }
    let model = match job.model {
        GenModel::SchnellQ4 | GenModel::SchnellQ8 => "FLUX.1-schnell",
        GenModel::DevQ4 | GenModel::DevQ8 => "FLUX.1-dev",
        GenModel::ZImageFast | GenModel::ZImageQuality => "Z-Image Turbo",
        // Video models don't go through this PNG-metadata path, but keep the
        // match exhaustive.
        GenModel::LtxDistilled => "LTX-Video",
        GenModel::Ltx2Distilled => "LTX-2.3",
        GenModel::WanTi2v5bFast | GenModel::WanTi2v5bQuality => "Wan 2.2 5B",
        GenModel::MiniMaxH3 | GenModel::MiniMaxH3Turbo => "MiniMax H3",
        GenModel::SdxlBase => "SDXL 1.0",
        GenModel::AnimaBase => "Anima v1.0",
        GenModel::Krea2Turbo => "Krea 2 Turbo",
    };
    // A picked installed checkpoint / diffusion model is what actually loaded.
    let model = job.checkpoint.as_deref().map(ckpt_display_name).unwrap_or(model);
    // The KSampler settings and negative-encoder text each workflow builder
    // below really uses (the params_match_each_builtin_workflow test keeps the
    // two in step).
    let (sampler, schedule, negative) = match job.model.family() {
        // Flux samples at cfg 1 — its guidance, which CFG scale records, goes
        // through FluxGuidance — and cfg 1 skips the negative entirely.
        GenFamily::Flux => ("Euler", "Simple", None),
        GenFamily::ZImage => ("Euler", "Simple", Some(neg_with(job, ""))),
        GenFamily::Sdxl => ("DPM++ 2M", "Karras", Some(neg_with(job, SDXL_NEG))),
        GenFamily::Anima => ("er_sde", "Simple", Some(neg_with(job, ANIMA_NEG))),
        // Krea 2 zeroes its negative conditioning (ConditioningZeroOut).
        GenFamily::Krea2 => ("Euler", "Simple", None),
        // Video is saved via SaveWEBM and never reaches this PNG path.
        GenFamily::Ltx => ("Euler", "Simple", None),
        GenFamily::Wan => ("UniPC", "Simple", None),
        GenFamily::MiniMax => ("res_multistep", "Simple", None),
    };
    // Each latent cell is 8 px, so the image comes out at the size rounded down
    // to a multiple of 8 (the SDXL / Anima / Krea 2 builders round it explicitly).
    let (w, h) = ((job.width / 8).max(8) * 8, (job.height / 8).max(8) * 8);
    let mut prompt = with_embeds(&job.prompt, &job.pos_embeds);
    // Surface selected LoRAs as A1111 tags so they show up too.
    use std::fmt::Write as _;
    for (file, strength) in &job.loras {
        let name = file.trim_end_matches(".safetensors");
        let _ = write!(prompt, " <lora:{name}:{strength}>");
    }
    if let Some(neg) = negative.filter(|n| !n.is_empty()) {
        let _ = write!(prompt, "\nNegative prompt: {neg}");
    }
    format!(
        "{prompt}\nSteps: {}, Sampler: {sampler}, Schedule type: {schedule}, CFG scale: {}, Seed: {}, Size: {w}x{h}, Model: {model}, {version}",
        job.steps, job.guidance, job.seed,
    )
}

/// Insert a PNG `tEXt` chunk (keyword + text) right after IHDR, preserving every
/// existing chunk (e.g. ComfyUI's own `prompt`/`workflow` metadata).
fn add_png_text(png: &[u8], keyword: &str, text: &str) -> Vec<u8> {
    // Bail unless this is a real PNG (8-byte signature + at least the IHDR chunk).
    if png.len() < 33 || &png[..8] != b"\x89PNG\r\n\x1a\n" {
        return png.to_vec();
    }
    let mut data = Vec::with_capacity(keyword.len() + 1 + text.len());
    data.extend_from_slice(keyword.as_bytes());
    data.push(0);
    data.extend_from_slice(text.as_bytes());

    let mut crc = flate2::Crc::new();
    crc.update(b"tEXt");
    crc.update(&data);

    let mut chunk = Vec::with_capacity(12 + data.len());
    chunk.extend_from_slice(&(data.len() as u32).to_be_bytes());
    chunk.extend_from_slice(b"tEXt");
    chunk.extend_from_slice(&data);
    chunk.extend_from_slice(&crc.sum().to_be_bytes());

    // After the signature (8) + IHDR chunk (4 len + 4 type + 13 data + 4 crc = 25).
    let at = 33;
    let mut out = Vec::with_capacity(png.len() + chunk.len());
    out.extend_from_slice(&png[..at]);
    out.extend_from_slice(&chunk);
    out.extend_from_slice(&png[at..]);
    out
}

/// Build the ComfyUI API workflow for the job's model family. `image_name` is the
/// server-side filename of an uploaded source image (LTX image-to-video only).
fn build_workflow(job: &GenJob, image_name: Option<&str>) -> serde_json::Value {
    match job.model {
        GenModel::Ltx2Distilled => ltx2_workflow(job, image_name),
        _ => match job.model.family() {
            GenFamily::Flux => flux_workflow(job),
            GenFamily::ZImage => zimage_workflow(job),
            GenFamily::Ltx => ltx_workflow(job, image_name),
            GenFamily::Wan => wan_workflow(job, image_name),
            GenFamily::MiniMax => minimax_workflow(job, image_name),
            GenFamily::Sdxl => sdxl_workflow(job),
            GenFamily::Anima => anima_workflow(job),
            GenFamily::Krea2 => krea2_workflow(job),
        },
    }
}

/// Anima's built-in negative: a light anime-oriented one (cfg 4 uses the
/// negative conditioning). Also recorded in the PNG metadata (build_params).
const ANIMA_NEG: &str = "lowres, worst quality, low quality, bad anatomy, bad hands, text, watermark, jpeg artifacts, signature";

/// Anima Base v1.0 text-to-image (CircleStone Labs / Comfy Org, NVIDIA Cosmos 2):
/// UNETLoader + CLIPLoader(qwen3, type "stable_diffusion") + VAELoader(qwen image) +
/// dual CLIPTextEncode + EmptyLatentImage + KSampler (er_sde/simple) + VAEDecode +
/// SaveImage, with any selected LoRAs chained in model+clip. Mirrors ComfyUI's
/// official `image_anima_base_v1` template.
fn anima_workflow(job: &GenJob) -> serde_json::Value {
    use serde_json::json;
    let width = (job.width / 8).max(8) * 8;
    let height = (job.height / 8).max(8) * 8;

    // An auto-detected installed Anima model overrides the built-in base.
    let unet = job.checkpoint.as_deref().unwrap_or("anima-base-v1.0.safetensors");
    let mut wf = json!({
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
    });
    let obj = wf.as_object_mut().unwrap();

    // Chain LoraLoader nodes (model + clip thread through), starting at the loaders.
    let mut model_ref = json!(["1", 0]);
    let mut clip_ref = json!(["2", 0]);
    for (id, (file, strength)) in (100..).zip(&job.loras) {
        let node = id.to_string();
        obj.insert(
            node.clone(),
            json!({"class_type": "LoraLoader", "inputs": {
                "model": model_ref, "clip": clip_ref, "lora_name": file,
                "strength_model": strength, "strength_clip": strength
            }}),
        );
        model_ref = json!([node, 0]);
        clip_ref = json!([node, 1]);
    }

    obj.insert("4".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": with_embeds(&job.prompt, &job.pos_embeds), "clip": clip_ref}}));
    obj.insert("6".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": neg_with(job, ANIMA_NEG), "clip": clip_ref}}));
    obj.insert("7".into(), json!({"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}));
    obj.insert("8".into(), json!({"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": ["4", 0], "negative": ["6", 0], "latent_image": ["7", 0],
        "seed": job.seed, "steps": job.steps, "cfg": job.guidance,
        "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1.0
    }}));
    obj.insert("9".into(), json!({"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}}));
    obj.insert("10".into(), json!({"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "ClarityAnima"}}));
    wf
}

/// Krea 2 Turbo text-to-image (Krea / Comfy Org, 12B dense DiT): UNETLoader +
/// CLIPLoader(qwen3vl, type "krea2") + VAELoader(qwen image) + CLIPTextEncode
/// with a ConditioningZeroOut negative (the distilled model runs at cfg 1) +
/// EmptyLatentImage + KSampler (euler/simple, 8 steps) + VAEDecode + SaveImage,
/// with any selected LoRAs chained in model+clip. Mirrors ComfyUI's official
/// `image_krea2_turbo_t2i` template (needs ComfyUI 0.26+ for the krea2 CLIP type).
fn krea2_workflow(job: &GenJob) -> serde_json::Value {
    use serde_json::json;
    let width = (job.width / 8).max(8) * 8;
    let height = (job.height / 8).max(8) * 8;

    // An auto-detected installed Krea 2 model overrides the built-in Turbo.
    let unet = job.checkpoint.as_deref().unwrap_or("krea2_turbo_fp8_scaled.safetensors");
    let mut wf = json!({
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_fp8_scaled.safetensors", "type": "krea2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
    });
    let obj = wf.as_object_mut().unwrap();

    // Chain LoraLoader nodes (model + clip thread through), starting at the loaders.
    let mut model_ref = json!(["1", 0]);
    let mut clip_ref = json!(["2", 0]);
    for (id, (file, strength)) in (100..).zip(&job.loras) {
        let node = id.to_string();
        obj.insert(
            node.clone(),
            json!({"class_type": "LoraLoader", "inputs": {
                "model": model_ref, "clip": clip_ref, "lora_name": file,
                "strength_model": strength, "strength_clip": strength
            }}),
        );
        model_ref = json!([node, 0]);
        clip_ref = json!([node, 1]);
    }

    // The official template zeroes the negative conditioning (cfg 1 ignores it
    // anyway); a user negative would need cfg > 1 to have any effect, so the
    // zeroed path matches the distilled model's intended use.
    obj.insert("4".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": with_embeds(&job.prompt, &job.pos_embeds), "clip": clip_ref}}));
    obj.insert("6".into(), json!({"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}}));
    obj.insert("7".into(), json!({"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}));
    obj.insert("8".into(), json!({"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": ["4", 0], "negative": ["6", 0], "latent_image": ["7", 0],
        "seed": job.seed, "steps": job.steps, "cfg": job.guidance,
        "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0
    }}));
    obj.insert("9".into(), json!({"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}}));
    obj.insert("10".into(), json!({"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "ClarityKrea2"}}));
    wf
}

/// SDXL's built-in negative: a standard quality one. Also recorded in the PNG
/// metadata (build_params).
const SDXL_NEG: &str = "ugly, low quality, worst quality, blurry, jpeg artifacts, watermark, text, deformed, bad anatomy";

/// SDXL Base 1.0 text-to-image: CheckpointLoaderSimple (UNet + dual CLIP + VAE) +
/// CLIPTextEncode ×2 + EmptyLatentImage + KSampler + VAEDecode + SaveImage, with
/// any selected LoRAs chained in model+clip via LoraLoader nodes.
fn sdxl_workflow(job: &GenJob) -> serde_json::Value {
    use serde_json::json;
    // SDXL is trained at ~1 MP; width/height should be multiples of 8.
    let width = (job.width / 8).max(8) * 8;
    let height = (job.height / 8).max(8) * 8;

    // An auto-detected installed checkpoint overrides the built-in base.
    let ckpt = job.checkpoint.as_deref().unwrap_or("sd_xl_base_1.0.safetensors");
    let mut wf = json!({
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
    });
    let obj = wf.as_object_mut().unwrap();

    // Chain LoraLoader nodes (model + clip thread through), starting at the ckpt.
    let mut model_ref = json!(["1", 0]);
    let mut clip_ref = json!(["1", 1]);
    for (id, (file, strength)) in (100..).zip(&job.loras) {
        let node = id.to_string();
        obj.insert(
            node.clone(),
            json!({"class_type": "LoraLoader", "inputs": {
                "model": model_ref, "clip": clip_ref, "lora_name": file,
                "strength_model": strength, "strength_clip": strength
            }}),
        );
        model_ref = json!([node, 0]);
        clip_ref = json!([node, 1]);
    }

    let vae_ref = json!(["1", 2]);
    obj.insert("3".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": with_embeds(&job.prompt, &job.pos_embeds), "clip": clip_ref}}));
    obj.insert("4".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": neg_with(job, SDXL_NEG), "clip": clip_ref}}));
    obj.insert("5".into(), json!({"class_type": "EmptyLatentImage", "inputs": {
        "width": width, "height": height, "batch_size": 1
    }}));
    obj.insert("6".into(), json!({"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": ["3", 0], "negative": ["4", 0], "latent_image": ["5", 0],
        "seed": job.seed, "steps": job.steps, "cfg": job.guidance,
        "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0
    }}));
    obj.insert("7".into(), json!({"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": vae_ref}}));
    obj.insert("8".into(), json!({"class_type": "SaveImage", "inputs": {
        "images": ["7", 0], "filename_prefix": "ClaritySDXL"
    }}));
    wf
}

/// LTX-2.3 22B distilled (video **with audio**). This pipeline is far more
/// involved than 0.9.x (two-stage AV sampling + spatial latent upscaler + tiled
/// decode), so rather than hand-build it we embed the validated 35-node graph
/// (exported from ComfyUI's bundled LTX-2.3 blueprint, see assets/ltx2_workflow
/// .json) and patch the few user-controlled fields by node id. Stage-1 renders at
/// half resolution and the upscaler ×2 brings it to 1280×704. The graph is a
/// unified t2v/i2v graph: `LTXVImgToVideoInplace.bypass` controls whether the
/// LoadImage source is used (t2v bypasses it but still needs *a* valid image).
/// Selected LoRAs chain in model-only (nodes 600+) ahead of both CFGGuiders.
fn ltx2_workflow(job: &GenJob, image_name: Option<&str>) -> serde_json::Value {
    let mut wf: serde_json::Value =
        serde_json::from_str(include_str!("../assets/ltx2_workflow.json")).expect("valid ltx2 template");
    let obj = wf.as_object_mut().unwrap();
    let frames = (((job.frames - 1).max(8) / 8) * 8) + 1;
    let fps = job.fps;
    let set = |obj: &mut serde_json::Map<String, serde_json::Value>, node: &str, key: &str, val: serde_json::Value| {
        if let Some(inputs) = obj.get_mut(node).and_then(|n| n.get_mut("inputs")).and_then(|i| i.as_object_mut()) {
            inputs.insert(key.to_string(), val);
        }
    };
    use serde_json::json;
    // Resolution from the job (orientation + Size). The template baked landscape into
    // two nodes — node 297 (EmptyLTXVLatentVideo, the half-res base latent) and node
    // 292 (ResizeImageMaskNode, the i2v source-image working size) — so Portrait /
    // Square tiles were ignored and every render came out landscape. Derive both from
    // job.width/height instead: the base latent is half resolution and the ×2 spatial
    // upscaler brings it to the full size, so full == 2×base keeps them aligned. All
    // multiples of 32 (LTX's latent grid). 1280×704 maps back to the original 640×352
    // / 1280×704, so landscape is unchanged.
    let base_w = (job.width / 2 / 32).max(4) * 32;
    let base_h = (job.height / 2 / 32).max(4) * 32;
    let (full_w, full_h) = (base_w * 2, base_h * 2);
    set(obj, "297", "width", json!(base_w)); // base latent (half res)
    set(obj, "297", "height", json!(base_h));
    set(obj, "292", "resize_type.width", json!(full_w)); // i2v image working size
    set(obj, "292", "resize_type.height", json!(full_h));
    set(obj, "305", "text", json!(with_embeds(&job.prompt, &job.pos_embeds))); // positive prompt
    set(obj, "278", "noise_seed", json!(job.seed)); // stage-1 noise
    set(obj, "279", "noise_seed", json!(job.seed)); // stage-2 noise
    set(obj, "297", "length", json!(frames)); // base video latent
    set(obj, "307", "frames_number", json!(frames)); // audio latent length
    set(obj, "306", "frame_rate", json!(fps));
    set(obj, "307", "frame_rate", json!(fps));
    set(obj, "312", "fps", json!(fps)); // CreateVideo
    // Image source: image-to-video uses the uploaded frame (bypass off); text-to
    // -video keeps the bypass on (the uploaded blank is ignored).
    if let Some(name) = image_name {
        set(obj, "322", "image", json!(name));
    }
    let bypass = !job.i2v;
    set(obj, "290", "bypass", json!(bypass));
    set(obj, "298", "bypass", json!(bypass));
    // Model-only LoRA chain between the checkpoint (318) and both sampling stages.
    // Only the CFGGuider model inputs move to the end of the chain — the VAE and
    // text-encoder taps on 318 stay pointed at the raw checkpoint.
    let mut model_ref = json!(["318", 0]);
    for (id, (file, strength)) in (600..).zip(&job.loras) {
        let node = id.to_string();
        obj.insert(
            node.clone(),
            json!({"class_type": "LoraLoaderModelOnly", "inputs": {
                "model": model_ref, "lora_name": file, "strength_model": strength
            }}),
        );
        model_ref = json!([node, 0]);
    }
    set(obj, "316", "model", model_ref.clone()); // stage 1 (base AV sampling)
    set(obj, "284", "model", model_ref); // stage 2 (upscaled refine)
    wf
}

/// LTX-Video 0.9.6 distilled text/image-to-video workflow, all native ComfyUI
/// nodes. Stage 1: CheckpointLoaderSimple (transformer + VAE) + CLIPLoader(ltxv,
/// t5xxl) → CLIPTextEncode; latent is EmptyLTXVLatentVideo (t2v) or LTXVImgToVideo
/// from the uploaded image (i2v); LTXVConditioning sets frame rate; LTXVScheduler +
/// KSamplerSelect drive SamplerCustom. Stage 2 (the key to sharp output):
/// LTXVLatentUpsampler ×2 + a short refine SamplerCustom, then VAEDecode →
/// SaveWEBM (.webm). Selected LoRAs chain in model-only.
fn ltx_workflow(job: &GenJob, image_name: Option<&str>) -> serde_json::Value {
    use serde_json::json;
    // LTX constraints: latent length must be 8k+1; width/height multiples of 32.
    let length = (((job.frames - 1).max(8) / 8) * 8) + 1;
    let width = (job.width / 32).max(8) * 32;
    let height = (job.height / 32).max(8) * 32;
    let fps = job.fps;
    // An auto-detected installed checkpoint overrides the built-in 0.9.6 transformer;
    // the shared t5xxl encoder and spatial upscaler are reused as-is (LTX-Video 0.9.x
    // finetunes keep the same encoder/VAE/upscaler layout).
    let ckpt = job.checkpoint.as_deref().unwrap_or("ltxv-2b-0.9.6-distilled-04-25.safetensors");

    let mut wf = json!({
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "t5xxl_fp8_e4m3fn.safetensors", "type": "ltxv"}},
    });
    let obj = wf.as_object_mut().unwrap();

    // Model-only LoRA chain (LTX has no CLIP-side LoRA path), starting at the ckpt.
    let mut model_ref = json!(["1", 0]);
    for (id, (file, strength)) in (100..).zip(&job.loras) {
        let node = id.to_string();
        obj.insert(
            node.clone(),
            json!({"class_type": "LoraLoaderModelOnly", "inputs": {
                "model": model_ref, "lora_name": file, "strength_model": strength
            }}),
        );
        model_ref = json!([node, 0]);
    }

    let clip_ref = json!(["2", 0]);
    let vae_ref = json!(["1", 2]);
    // A standard video negative (used because LTX runs with a little CFG here).
    const LTX_NEG: &str = "worst quality, inconsistent motion, blurry, jittery, distorted, washed out, overexposed";
    obj.insert("3".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": with_embeds(&job.prompt, &job.pos_embeds), "clip": clip_ref}}));
    obj.insert("4".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": neg_with(job, LTX_NEG), "clip": clip_ref}}));

    // Conditioning + latent: image-to-video seeds the latent from the uploaded
    // image (LTXVImgToVideo also rewrites the conditioning); text-to-video uses an
    // empty latent.
    let (pos_in, neg_in, latent_ref) = if job.i2v {
        let img = image_name.unwrap_or("");
        obj.insert("5".into(), json!({"class_type": "LoadImage", "inputs": {"image": img}}));
        obj.insert("6".into(), json!({"class_type": "LTXVImgToVideo", "inputs": {
            "positive": ["3", 0], "negative": ["4", 0], "vae": vae_ref, "image": ["5", 0],
            "width": width, "height": height, "length": length, "batch_size": 1, "strength": 1.0
        }}));
        (json!(["6", 0]), json!(["6", 1]), json!(["6", 2]))
    } else {
        obj.insert("5".into(), json!({"class_type": "EmptyLTXVLatentVideo", "inputs": {
            "width": width, "height": height, "length": length, "batch_size": 1
        }}));
        (json!(["3", 0]), json!(["4", 0]), json!(["5", 0]))
    };

    obj.insert("7".into(), json!({"class_type": "LTXVConditioning", "inputs": {
        "positive": pos_in, "negative": neg_in, "frame_rate": fps
    }}));
    // Stage 1: sample at the base resolution.
    obj.insert("8".into(), json!({"class_type": "LTXVScheduler", "inputs": {
        "steps": job.steps, "max_shift": 2.05, "base_shift": 0.95, "stretch": true,
        "terminal": 0.1, "latent": latent_ref
    }}));
    obj.insert("9".into(), json!({"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}));
    obj.insert("11".into(), json!({"class_type": "SamplerCustom", "inputs": {
        "model": model_ref, "add_noise": true, "noise_seed": job.seed, "cfg": job.guidance,
        "positive": ["7", 0], "negative": ["7", 1], "sampler": ["9", 0], "sigmas": ["8", 0],
        "latent_image": latent_ref
    }}));

    // Stage 2: LTX spatial latent upscaler (×2) + a short refine pass. This is the
    // key to sharp video — single-pass LTX is soft/blurry. The refine pass denoises
    // only the tail of a fresh schedule (SplitSigmasDenoise) so stage-1 motion is
    // preserved while spatial detail is added at 2× resolution.
    obj.insert("20".into(), json!({"class_type": "LatentUpscaleModelLoader", "inputs": {
        "model_name": "ltxv-spatial-upscaler-0.9.7.safetensors"
    }}));
    obj.insert("21".into(), json!({"class_type": "LTXVLatentUpsampler", "inputs": {
        "samples": ["11", 0], "upscale_model": ["20", 0], "vae": vae_ref
    }}));
    obj.insert("22".into(), json!({"class_type": "LTXVScheduler", "inputs": {
        "steps": job.steps, "max_shift": 2.05, "base_shift": 0.95, "stretch": true,
        "terminal": 0.1, "latent": ["21", 0]
    }}));
    obj.insert("23".into(), json!({"class_type": "SplitSigmasDenoise", "inputs": {"sigmas": ["22", 0], "denoise": 0.4}}));
    obj.insert("24".into(), json!({"class_type": "SamplerCustom", "inputs": {
        "model": model_ref, "add_noise": true, "noise_seed": job.seed, "cfg": job.guidance,
        "positive": ["7", 0], "negative": ["7", 1], "sampler": ["9", 0], "sigmas": ["23", 1],
        "latent_image": ["21", 0]
    }}));
    obj.insert("12".into(), json!({"class_type": "VAEDecode", "inputs": {"samples": ["24", 0], "vae": vae_ref}}));
    // Native ComfyUI SaveWEBM (vp9 .webm) — no custom node needed; the app plays
    // webm via its existing video support. crf 18 keeps the upscaled detail.
    obj.insert("10".into(), json!({"class_type": "SaveWEBM", "inputs": {
        "images": ["12", 0], "filename_prefix": "ClarityLTX", "codec": "vp9", "fps": fps, "crf": 18.0
    }}));
    wf
}

/// Wan 2.2 TI2V 5B text/image-to-video workflow, all native ComfyUI nodes.
/// UNETLoader (the 5B model; weight_dtype picks fp8-load vs fp16) + CLIPLoader
/// (umt5, type "wan") + VAELoader (Wan VAE) → CLIPTextEncode ×2; the model passes
/// through any model-only LoRAs and then ModelSamplingSD3 (shift 8). The latent
/// comes from Wan22ImageToVideoLatent — its optional `start_image` makes the SAME
/// node do text-to-video (omitted) or image-to-video (the uploaded frame). A
/// single KSampler (uni_pc / simple, 20 steps, cfg 5) → VAEDecode → SaveWEBM.
fn wan_workflow(job: &GenJob, image_name: Option<&str>) -> serde_json::Value {
    use serde_json::json;
    // Wan constraints: latent length must be 4k+1; width/height multiples of 32.
    let length = (((job.frames - 1).max(4) / 4) * 4) + 1;
    let width = (job.width / 32).max(8) * 32;
    let height = (job.height / 32).max(8) * 32;
    let fps = job.fps;

    // A custom installed model (from the picker) is treated as a Wan 2.2 14B I2V
    // finetune — a different architecture from the built-in 5B TI2V: it uses the
    // Wan 2.1 VAE and the WanImageToVideo latent node (which folds the start frame
    // into the conditioning) instead of the 5B's wan2.2_vae + Wan22ImageToVideoLatent.
    if let Some(ckpt) = job.checkpoint.as_deref() {
        return wan14b_workflow(job, image_name, ckpt, width, height, length, fps);
    }

    let mut wf = json!({
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors", "weight_dtype": job.model.wan_weight_dtype()}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
    });
    let obj = wf.as_object_mut().unwrap();

    // Model-only LoRA chain (Wan LoRAs are model-side), starting at the UNet.
    let mut model_ref = json!(["1", 0]);
    for (id, (file, strength)) in (100..).zip(&job.loras) {
        let node = id.to_string();
        obj.insert(
            node.clone(),
            json!({"class_type": "LoraLoaderModelOnly", "inputs": {
                "model": model_ref, "lora_name": file, "strength_model": strength
            }}),
        );
        model_ref = json!([node, 0]);
    }

    let clip_ref = json!(["2", 0]);
    let vae_ref = json!(["3", 0]);
    obj.insert("4".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": with_embeds(&job.prompt, &job.pos_embeds), "clip": clip_ref}}));
    obj.insert("5".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": neg_with(job, WAN_NEG), "clip": clip_ref}}));

    // ModelSamplingSD3 (shift 8) — Wan's sampling-shift node.
    obj.insert("6".into(), json!({"class_type": "ModelSamplingSD3", "inputs": {"model": model_ref, "shift": 8.0}}));

    // Latent: the one node does both modes — image-to-video seeds it from the
    // uploaded frame (start_image), text-to-video omits it.
    let mut latent_inputs = json!({
        "vae": vae_ref, "width": width, "height": height, "length": length, "batch_size": 1
    });
    if job.i2v
        && let Some(name) = image_name {
            obj.insert("8".into(), json!({"class_type": "LoadImage", "inputs": {"image": name}}));
            latent_inputs["start_image"] = json!(["8", 0]);
        }
    obj.insert("7".into(), json!({"class_type": "Wan22ImageToVideoLatent", "inputs": latent_inputs}));

    obj.insert("9".into(), json!({"class_type": "KSampler", "inputs": {
        "model": ["6", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["7", 0],
        "seed": job.seed, "steps": job.steps, "cfg": job.guidance,
        "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0
    }}));
    obj.insert("10".into(), json!({"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": vae_ref}}));
    // Native ComfyUI SaveWEBM (vp9 .webm) — same as LTX; the app plays webm.
    obj.insert("11".into(), json!({"class_type": "SaveWEBM", "inputs": {
        "images": ["10", 0], "filename_prefix": "ClarityWan", "codec": "vp9", "fps": fps, "crf": 18.0
    }}));
    wf
}

/// MiniMax H3's frame count for a clip of `frames`: the next one up on the
/// model's grid of 17k+5 (5, 22, 39 … 73 … 124), which is what its node
/// would snap to itself.
fn h3_length(frames: i32) -> i32 {
    let n = frames.max(5);
    n + (5 - n % 17).rem_euclid(17)
}

/// MiniMax H3's canvas for the size asked for: multiples of 32, and no more
/// pixels than the open weights were trained for (1344×768) — a bigger one
/// is scaled down, its shape kept.
fn h3_canvas(width: i32, height: i32) -> (i32, i32) {
    let (mut w, mut h) = (width.max(64) as f64, height.max(64) as f64);
    let over = (w * h) / H3_MAX_PIXELS as f64;
    if over > 1.0 {
        let k = over.sqrt();
        (w, h) = (w / k, h / k);
    }
    let snap = |v: f64| ((v / 32.0).floor() as i32).max(2) * 32;
    (snap(w), snap(h))
}

/// MiniMax H3 text/image-to-video workflow with sound, all native ComfyUI
/// nodes (0.30+) — ComfyUI's own `video_minimax_h3_t2v` / `_i2v` template,
/// flattened. UNETLoader (the built-in transformer, or a build of it picked
/// from the installed models; + the Lightning LoRA for Turbo, then any picked
/// LoRAs, model-only) + CLIPLoader (Qwen3-VL 32B, type "minimax") + the video
/// and audio VAEs. `MiniMaxH3ImageToVideo` encodes the prompt and makes the
/// joint video+sound latent in one node; its optional `first_frame` makes it
/// image-to-video. No negative prompt and no CFG: a BasicGuider on the prompt
/// alone, sampled by SamplerCustomAdvanced (res_multistep / simple). The one
/// latent is decoded twice — pictures and sound — and CreateVideo + SaveVideo
/// write an .mp4 at the model's 24 fps.
fn minimax_workflow(job: &GenJob, image_name: Option<&str>) -> serde_json::Value {
    use serde_json::json;
    let (width, height) = h3_canvas(job.width, job.height);
    let length = h3_length(job.frames);
    // A build of the transformer picked from the installed models (the 16 GB
    // w6a8, the fp8, a finetune) loads in place of the built-in one; the
    // encoder and the VAEs stay.
    let unet = job.checkpoint.as_deref().unwrap_or(H3_UNET);
    let mut wf = json!({
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": H3_TE, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": H3_VAE}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": H3_AUDIO_VAE}},
    });
    let obj = wf.as_object_mut().unwrap();

    // Model-only LoRA chain from the UNet: Turbo's Lightning LoRA, then the
    // user's own.
    let mut model_ref = json!(["1", 0]);
    if job.model == GenModel::MiniMaxH3Turbo {
        obj.insert("20".into(), json!({"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model_ref, "lora_name": H3_TURBO_LORA, "strength_model": 1.0
        }}));
        model_ref = json!(["20", 0]);
    }
    for (id, (file, strength)) in (100..).zip(&job.loras) {
        let node = id.to_string();
        obj.insert(
            node.clone(),
            json!({"class_type": "LoraLoaderModelOnly", "inputs": {
                "model": model_ref, "lora_name": file, "strength_model": strength
            }}),
        );
        model_ref = json!([node, 0]);
    }

    // The prompt and the latent, from the one node; image-to-video hands it
    // the uploaded picture as the first frame (stretched to the canvas).
    let mut h3 = json!({
        "clip": ["2", 0], "vae": ["3", 0], "prompt": with_embeds(&job.prompt, &job.pos_embeds),
        "width": width, "height": height, "length": length
    });
    if job.i2v
        && let Some(name) = image_name
    {
        obj.insert("6".into(), json!({"class_type": "LoadImage", "inputs": {"image": name}}));
        h3["first_frame"] = json!(["6", 0]);
    }
    obj.insert("5".into(), json!({"class_type": "MiniMaxH3ImageToVideo", "inputs": h3}));

    obj.insert("7".into(), json!({"class_type": "RandomNoise", "inputs": {"noise_seed": job.seed}}));
    obj.insert("8".into(), json!({"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}}));
    obj.insert("9".into(), json!({"class_type": "BasicScheduler", "inputs": {
        "model": model_ref, "scheduler": "simple", "steps": job.steps, "denoise": 1.0
    }}));
    obj.insert("10".into(), json!({"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["5", 0]}}));
    obj.insert("11".into(), json!({"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["7", 0], "guider": ["10", 0], "sampler": ["8", 0], "sigmas": ["9", 0], "latent_image": ["5", 1]
    }}));
    obj.insert("12".into(), json!({"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}}));
    obj.insert("13".into(), json!({"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}}));
    obj.insert("14".into(), json!({"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "audio": ["13", 0], "fps": H3_FPS}}));
    obj.insert("15".into(), json!({"class_type": "SaveVideo", "inputs": {
        "video": ["14", 0], "filename_prefix": "ClarityH3", "format": "mp4", "codec": "h264"
    }}));
    wf
}

/// Wan 2.2 *14B* I2V workflow for a custom installed model (picked from the model
/// dropdown). Architecture differs from the built-in 5B TI2V: UNETLoader (the
/// custom file; weight_dtype "default" since these single-file 14B builds ship as
/// scaled-fp8) + CLIPLoader (umt5, type "wan") + VAELoader (the **Wan 2.1** VAE)
/// → CLIPTextEncode ×2 → WanImageToVideo. That node folds the start frame into the
/// conditioning AND emits the empty latent (so it does both t2v — no start_image —
/// and i2v), returning [positive, negative, latent]; a single KSampler
/// (uni_pc / simple) → VAEDecode → SaveWEBM. Model-side LoRAs chain in as for 5B.
fn wan14b_workflow(
    job: &GenJob,
    image_name: Option<&str>,
    ckpt: &str,
    width: i32,
    height: i32,
    length: i32,
    fps: i32,
) -> serde_json::Value {
    use serde_json::json;
    let mut wf = json!({
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": ckpt, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
    });
    let obj = wf.as_object_mut().unwrap();

    // Model-only LoRA chain (Wan LoRAs are model-side), starting at the UNet.
    let mut model_ref = json!(["1", 0]);
    for (id, (file, strength)) in (100..).zip(&job.loras) {
        let node = id.to_string();
        obj.insert(
            node.clone(),
            json!({"class_type": "LoraLoaderModelOnly", "inputs": {
                "model": model_ref, "lora_name": file, "strength_model": strength
            }}),
        );
        model_ref = json!([node, 0]);
    }

    let clip_ref = json!(["2", 0]);
    let vae_ref = json!(["3", 0]);
    obj.insert("4".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": with_embeds(&job.prompt, &job.pos_embeds), "clip": clip_ref}}));
    obj.insert("5".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": neg_with(job, WAN_NEG), "clip": clip_ref}}));

    // ModelSamplingSD3 (shift 8) — Wan's sampling-shift node.
    obj.insert("6".into(), json!({"class_type": "ModelSamplingSD3", "inputs": {"model": model_ref, "shift": 8.0}}));

    // WanImageToVideo: bakes the start frame into the conditioning (i2v) or builds a
    // bare latent (t2v when start_image is omitted). Outputs [positive, negative,
    // latent]. No clip_vision — Wan 2.2 14B I2V doesn't use it.
    let mut wi2v = json!({
        "positive": ["4", 0], "negative": ["5", 0], "vae": vae_ref,
        "width": width, "height": height, "length": length, "batch_size": 1
    });
    if job.i2v
        && let Some(name) = image_name {
            obj.insert("8".into(), json!({"class_type": "LoadImage", "inputs": {"image": name}}));
            wi2v["start_image"] = json!(["8", 0]);
        }
    obj.insert("7".into(), json!({"class_type": "WanImageToVideo", "inputs": wi2v}));

    obj.insert("9".into(), json!({"class_type": "KSampler", "inputs": {
        "model": ["6", 0], "positive": ["7", 0], "negative": ["7", 1], "latent_image": ["7", 2],
        "seed": job.seed, "steps": job.steps, "cfg": job.guidance,
        "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0
    }}));
    obj.insert("10".into(), json!({"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": vae_ref}}));
    obj.insert("11".into(), json!({"class_type": "SaveWEBM", "inputs": {
        "images": ["10", 0], "filename_prefix": "ClarityWan", "codec": "vp9", "fps": fps, "crf": 18.0
    }}));
    wf
}

/// Z-Image Turbo: UNETLoader + CLIPLoader(lumina2, Qwen) + VAELoader + KSampler,
/// with any selected LoRAs chained in via LoraLoader nodes.
fn zimage_workflow(job: &GenJob) -> serde_json::Value {
    use serde_json::json;
    let mut wf = json!({
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": job.model.zimage_te_file(), "type": "lumina2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae_zimage.safetensors"}},
    });
    let obj = wf.as_object_mut().unwrap();

    // Chain LoraLoader nodes; model/clip start at the loaders and thread through.
    let mut model_ref = json!(["1", 0]);
    let mut clip_ref = json!(["2", 0]);
    for (id, (file, strength)) in (100..).zip(&job.loras) {
        let node = id.to_string();
        obj.insert(
            node.clone(),
            json!({"class_type": "LoraLoader", "inputs": {
                "model": model_ref, "clip": clip_ref,
                "lora_name": file, "strength_model": strength, "strength_clip": strength
            }}),
        );
        model_ref = json!([node, 0]);
        clip_ref = json!([node, 1]);
    }

    obj.insert("4".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": with_embeds(&job.prompt, &job.pos_embeds), "clip": clip_ref}}));
    obj.insert("6".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": neg_with(job, ""), "clip": clip_ref}}));
    obj.insert("7".into(), json!({"class_type": "EmptySD3LatentImage", "inputs": {"width": job.width, "height": job.height, "batch_size": 1}}));
    obj.insert("8".into(), json!({"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": ["4", 0], "negative": ["6", 0], "latent_image": ["7", 0],
        "seed": job.seed, "steps": job.steps, "cfg": job.guidance,
        "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0
    }}));
    obj.insert("9".into(), json!({"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}}));
    obj.insert("10".into(), json!({"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "ClarityZImage"}}));
    wf
}

/// Flux GGUF text-to-image workflow as a ComfyUI API prompt, with any selected
/// LoRAs chained in via LoraLoader nodes (same pattern as Z-Image).
fn flux_workflow(job: &GenJob) -> serde_json::Value {
    use serde_json::json;
    let mut wf = json!({
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": job.model.unet_file()}},
        "2": {"class_type": "DualCLIPLoader", "inputs": {
            "clip_name1": "t5xxl_fp8_e4m3fn.safetensors",
            "clip_name2": "clip_l.safetensors",
            "type": "flux"
        }},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
    });
    let obj = wf.as_object_mut().unwrap();

    // Chain LoraLoader nodes; model/clip start at the loaders and thread through.
    let mut model_ref = json!(["1", 0]);
    let mut clip_ref = json!(["2", 0]);
    for (id, (file, strength)) in (100..).zip(&job.loras) {
        let node = id.to_string();
        obj.insert(
            node.clone(),
            json!({"class_type": "LoraLoader", "inputs": {
                "model": model_ref, "clip": clip_ref,
                "lora_name": file, "strength_model": strength, "strength_clip": strength
            }}),
        );
        model_ref = json!([node, 0]);
        clip_ref = json!([node, 1]);
    }

    obj.insert("4".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": with_embeds(&job.prompt, &job.pos_embeds), "clip": clip_ref}}));
    obj.insert("5".into(), json!({"class_type": "FluxGuidance", "inputs": {"conditioning": ["4", 0], "guidance": job.guidance}}));
    obj.insert("6".into(), json!({"class_type": "CLIPTextEncode", "inputs": {"text": neg_with(job, ""), "clip": clip_ref}}));
    obj.insert("7".into(), json!({"class_type": "EmptySD3LatentImage", "inputs": {"width": job.width, "height": job.height, "batch_size": 1}}));
    obj.insert("8".into(), json!({"class_type": "KSampler", "inputs": {
        "model": model_ref, "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
        "seed": job.seed, "steps": job.steps, "cfg": 1.0,
        "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0
    }}));
    obj.insert("9".into(), json!({"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}}));
    obj.insert("10".into(), json!({"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "ClarityFlux"}}));
    wf
}

/// Is the ComfyUI server answering on its port?
fn ping() -> bool {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(2)))
        .build()
        .into();
    agent.get(&format!("{SERVER_URL}/system_stats")).call().is_ok()
}

/// A debugging build (compiled with `CTF_DIAG` set — never a release): each
/// run starts its log with what decides where it runs.
const DIAG: bool = option_env!("CTF_DIAG").is_some();

/// See [`DIAG`]: where a debugging build posts each finished job's log (a
/// listener on the developer's PC) — addresses given at build time in
/// `CTF_DIAG_URLS`, comma-separated, tried in turn.
const DIAG_URLS: Option<&str> = option_env!("CTF_DIAG_URLS");

/// See [`DIAG`]: how much graphics memory is in use right now — per adapter
/// and per program (Windows' own counters, the same on every vendor; an
/// integrated GPU's is its "shared" memory) — and how much RAM is free. One
/// line; takes a second or two, so never on the UI thread.
#[cfg(windows)]
fn diag_vram() -> String {
    const SCRIPT: &str = "$ErrorActionPreference='SilentlyContinue';\
        $n={param($s) $s.Path.Substring($s.Path.LastIndexOf([char]92)+1)};\
        $a=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage','\\GPU Adapter Memory(*)\\Shared Usage').CounterSamples|\
        Where-Object{$_.CookedValue -gt 20MB}|ForEach-Object{'{0} {1:N0} MB' -f (& $n $_),($_.CookedValue/1MB)};\
        $p=(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage').CounterSamples|\
        Where-Object{$_.CookedValue -gt 100MB}|Sort-Object CookedValue -Descending|Select-Object -First 8|\
        ForEach-Object{$id=[int](($_.InstanceName -split '_')[1]);'{0}({1}) {2} {3:N0} MB' -f (Get-Process -Id $id).ProcessName,$id,(& $n $_),($_.CookedValue/1MB)};\
        $m=Get-CimInstance Win32_OperatingSystem;\
        'graphics memory in use: '+($a -join '; ')+' | by program: '+($p -join '; ')+(' | RAM free {0:N0} of {1:N0} MB' -f ($m.FreePhysicalMemory/1KB),($m.TotalVisibleMemorySize/1KB))";
    let mut cmd = std::process::Command::new("powershell");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", SCRIPT]);
    crate::pixal3d::hide_window(&mut cmd);
    match cmd.output() {
        Ok(out) => String::from_utf8_lossy(&out.stdout).trim().to_string(),
        Err(e) => format!("graphics memory: couldn't ask ({e})"),
    }
}

#[cfg(not(windows))]
fn diag_vram() -> String {
    "graphics memory: not read on this system".to_string()
}

/// See [`DIAG`]: the files `model` loads, with their sizes on disk — about
/// what it takes of the graphics card's memory.
fn diag_model_files(model: GenModel, custom_ckpt: Option<&str>) -> String {
    let models = comfy_base().join("ComfyUI").join("models");
    let model_sub = model.family().model_subdir();
    let mut total = 0u64;
    let mut parts = Vec::new();
    for (sub, file) in required_files(model) {
        // (A picked checkpoint stands in for the family's own model file.)
        let (dirs, file): (Vec<&str>, String) = match custom_ckpt {
            Some(c) if sub == model_sub => (CKPT_DIRS.to_vec(), c.to_string()),
            _ => (vec![sub], file),
        };
        if file.is_empty() {
            continue;
        }
        match dirs.iter().find_map(|d| std::fs::metadata(models.join(d).join(&file)).ok()) {
            Some(meta) => {
                total += meta.len();
                parts.push(format!("{file} {:.1} GB", meta.len() as f64 / 1e9));
            }
            None => parts.push(format!("{file} (missing)")),
        }
    }
    format!("{} loads {:.1} GB of model files: {}", model.label(), total as f64 / 1e9, parts.join(", "))
}

/// See [`DIAG`]: post something else a debugging build wants seen (the work
/// assistant's replies as the model wrote them). Nothing in a release.
pub(crate) fn diag_post(what: &str, body: String) {
    let Some(urls) = DIAG_URLS.filter(|_| DIAG) else { return };
    let body = format!(
        "Clarity TagFlow {} debug build {} — {what}\n\n{body}\n",
        env!("CARGO_PKG_VERSION"),
        option_env!("CTF_DIAG").unwrap_or("")
    );
    std::thread::spawn(move || {
        let body = format!("{body}
[debug] when this was sent — {}
", diag_vram());
        let agent: ureq::Agent =
            ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(6))).build().into();
        for url in urls.split(',').map(str::trim).filter(|u| !u.is_empty()) {
            if agent.post(url).header("Content-Type", "text/plain; charset=utf-8").send(body.as_bytes()).is_ok() {
                break;
            }
        }
    });
}

/// See [`DIAG`]: post a finished job's log, with the end of ComfyUI's own.
fn diag_send_log(family: &str, ok: bool, status: &str, log: &[String]) {
    let Some(urls) = DIAG_URLS else { return };
    let mut body = format!(
        "Clarity TagFlow {} debug build — {family} — {} — status: {status}

{}
",
        env!("CARGO_PKG_VERSION"),
        if ok { "finished OK" } else { "FAILED" },
        log.join("
")
    );
    if let Ok(server) = std::fs::read(comfy_base().join("comfyui-server.log")) {
        let from = server.len().saturating_sub(48 * 1024);
        body.push_str("

===== end of comfyui-server.log =====
");
        body.push_str(&String::from_utf8_lossy(&server[from..]));
    }
    std::thread::spawn(move || {
        let body = format!("{body}
[debug] when this was sent — {}
", diag_vram());
        let agent: ureq::Agent =
            ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(6))).build().into();
        for url in urls.split(',').map(str::trim).filter(|u| !u.is_empty()) {
            if agent.post(url).header("Content-Type", "text/plain; charset=utf-8").send(body.as_bytes()).is_ok() {
                break;
            }
        }
    });
}

/// See [`DIAG`]: the graphics cards, Link, what's on ComfyUI's port, and the
/// PyTorch the app's own ComfyUI has.
fn diag_report(host: Option<&str>, job: &GenJob, tx: &mpsc::Sender<RunnerMsg>) {
    let say = |s: String| {
        let _ = tx.send(RunnerMsg::Line(format!("[debug] {s}")));
    };
    say(diag_model_files(job.model, job.checkpoint.as_deref()));
    say(format!("at the start of the run — {}", diag_vram()));
    say(format!(
        "DEBUG BUILD {} of {} — for testing only",
        option_env!("CTF_DIAG").unwrap_or(""),
        env!("CARGO_PKG_VERSION")
    ));
    let cards = crate::voice::detect_adapters();
    say(format!("graphics cards: {}", if cards.is_empty() { "(couldn't list)".to_string() } else { cards.join(" | ") }));
    say(format!("chat model loaded={}", crate::llm::worker_loaded()));
    say(match host {
        Some(name) => format!("this run goes to the Link host {name}"),
        None => "this run is local (no Link host for it)".to_string(),
    });
    let ours = SERVER.lock().map(|s| s.is_some()).unwrap_or(false);
    say(format!("port 8188: listening={} answers_as_comfyui={} started_by_this_app={ours}", port_taken(), ping()));
    let agent: ureq::Agent =
        ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(10))).build().into();
    match agent.get(&format!("{SERVER_URL}/system_stats")).call() {
        Ok(reply) => match read_json(reply) {
            Ok(stats) => say(format!("system_stats: {}", stats.to_string().chars().take(900).collect::<String>())),
            Err(e) => say(format!("system_stats unreadable: {e}")),
        },
        Err(e) => say(format!("system_stats (10 s allowed): {e}")),
    }
    let base = comfy_base();
    say(format!("app's ComfyUI: {} (installed={}, version={:?})", base.display(), is_installed(), comfyui_installed_version()));
    let site = if cfg!(windows) { base.join("python").join("Lib").join("site-packages") } else { base.join("python").join("lib") };
    match std::fs::read_to_string(site.join("torch").join("version.py")) {
        Ok(text) => say(format!("its torch/version.py: {}", text.lines().filter(|l| l.contains('=')).collect::<Vec<_>>().join("; "))),
        Err(e) => say(format!("its torch/version.py: {e}")),
    }
    let mut torch: Vec<String> = std::fs::read_dir(&site)
        .map(|d| d.flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect())
        .unwrap_or_default();
    torch.retain(|n| {
        let n = n.to_ascii_lowercase();
        n.starts_with("torch") || n.contains("zluda") || n.contains("directml") || n.contains("rocm")
    });
    torch.sort();
    say(format!("its torch packages: {}", torch.join(", ")));
}

/// Put AMD's PyTorch (ROCm 7.2.1) in the app's ComfyUI Python, in place of
/// whatever build is there. As AMD's guide has it: the ROCm runtime first,
/// then PyTorch built on it (--no-cache-dir: gigabytes of wheels otherwise
/// stay behind in pip's cache).
fn install_amd_torch(base: &Path, py: &str, send: &dyn Fn(String)) -> bool {
    let pip = ["-m", "pip", "install", "--no-cache-dir"];
    let sdk: Vec<&str> = pip.into_iter().chain(crate::voice::ROCM_SDK).collect();
    let torch: Vec<&str> = pip.into_iter().chain(crate::voice::ROCM_TORCH_COMFY).collect();
    if !pip_retry(base, py, &sdk, send) {
        send("ERROR: AMD's ROCm runtime didn't install".into());
        return false;
    }
    if !pip_retry(base, py, &torch, send) {
        send("ERROR: AMD's PyTorch didn't install".into());
        return false;
    }
    if !torch_is_rocm(base) {
        send("ERROR: AMD's PyTorch was installed, but the NVIDIA build is still the one in place".into());
        return false;
    }
    true
}

/// Have the running ComfyUI drop the models it has loaded (and its cached
/// results), so the next run loads them afresh.
fn free_server_models() {
    let agent: ureq::Agent =
        ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(10))).build().into();
    let _ = agent
        .post(&format!("{SERVER_URL}/free"))
        .header("Content-Type", "application/json")
        .send(serde_json::json!({ "unload_models": true, "free_memory": true }).to_string().as_str());
}

/// This PC's ComfyUI runs on AMD's PyTorch, where the chat model and the
/// image model take turns on the graphics card whatever the setting says
/// (see `run_generate`).
pub(crate) fn amd_takes_turns() -> bool {
    torch_is_rocm(&comfy_base())
}

/// The PyTorch in the app's ComfyUI Python (under `base`) is AMD's ROCm build.
fn torch_is_rocm(base: &Path) -> bool {
    let site = if cfg!(windows) { base.join("python").join("Lib").join("site-packages") } else { base.join("python").join("lib") };
    std::fs::read_to_string(site.join("torch").join("version.py"))
        .is_ok_and(|text| text.lines().any(|l| l.trim_start().starts_with("__version__") && l.contains("rocm")))
}

/// Something is listening on ComfyUI's port (whether or not it answers yet).
fn port_taken() -> bool {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], 8188));
    std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_secs(2)).is_ok()
}

/// A ComfyUI this app didn't launch holds the port but didn't answer in time
/// (busy loading a model, or the graphics card is full — the chat model was
/// just on it): wait for it, up to a minute, rather than take it for absent.
/// `Some(true)` once it answers; `Some(false)` when nothing of someone else's
/// is there, or it never answered; `None` on Stop.
fn wait_for_foreign_server(cancel: &AtomicBool, status: &dyn Fn(&str)) -> Option<bool> {
    let ours = SERVER.lock().map(|s| s.is_some()).unwrap_or(false);
    if ours || !port_taken() {
        return Some(false);
    }
    status("Waiting for ComfyUI to answer…");
    for _ in 0..30 {
        if ping() {
            return Some(true);
        }
        if cancel.load(Ordering::SeqCst) {
            return None;
        }
        if !port_taken() {
            return Some(false);
        }
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
    Some(ping())
}

/// Launch ComfyUI (server output to a log file) and wait until it answers.
/// `Ok(false)`: Stop was pressed while waiting — the server is left to finish
/// starting, since it's shared and the next job will use it.
fn start_server(comfy: &Path, py: &Path, send: &dyn Fn(String), cancel: &AtomicBool) -> Result<bool, String> {
    use std::process::{Command, Stdio};

    let mut lock = SERVER.lock().unwrap();
    if ping() {
        return Ok(true);
    }
    // A server we launched that's still running is just not up yet (another
    // tab started it moments ago) — wait for it instead of launching a second
    // copy that can't bind the port. One that has exited is reaped here, so a
    // crashed server doesn't linger as a zombie once it's replaced.
    let starting = matches!(lock.as_mut().map(|c| c.try_wait()), Some(Ok(None)));
    if starting {
        send("== Waiting for ComfyUI to finish starting…".into());
    } else {
        if let Some(mut old) = lock.take() {
            let _ = old.kill();
            let _ = old.wait();
        }
        send("== Launching ComfyUI server (first run takes ~30-60s)…".into());
        #[cfg(windows)]
        crate::pixal3d::ensure_kill_on_exit_job();

        let logf = std::fs::File::create(comfy.parent().unwrap_or(comfy).join("comfyui-server.log"))
            .map_err(|e| e.to_string())?;
        let logf2 = logf.try_clone().map_err(|e| e.to_string())?;

        let mut cmd = Command::new(py);
        cmd.arg("main.py")
            .arg("--port")
            .arg("8188")
            .current_dir(comfy)
            // Force UTF-8 I/O: stdout is a file here, so Python would otherwise use the
            // Windows locale (cp1252) and crash when tqdm writes Unicode progress bars.
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUTF8", "1")
            .stdout(Stdio::from(logf))
            .stderr(Stdio::from(logf2));
        crate::pixal3d::hide_window(&mut cmd);

        // Not spawned from this thread: on Linux the kill-on-exit signal is tied
        // to the spawning *thread*, and this job thread ends with the job — which
        // killed the shared server after every generation (see spawn_app_lifetime).
        let child = crate::pixal3d::spawn_app_lifetime(cmd).map_err(|e| format!("could not start ComfyUI: {e}"))?;
        *lock = Some(child);
        // A fresh process loads the current custom nodes + model folders.
        SERVER_RESTART_PENDING.store(false, Ordering::SeqCst);
    }
    drop(lock);

    // Wait for readiness — but give up as soon as the process dies (a Python
    // import error, a missing DLL…) instead of waiting out the full 3 minutes,
    // and let Stop end the wait.
    for waited in 0..180 {
        std::thread::sleep(std::time::Duration::from_millis(1000));
        if ping() {
            send("== ComfyUI server ready".into());
            if DIAG {
                send(format!("[debug] ComfyUI is up — {}", diag_vram()));
            }
            return Ok(true);
        }
        if DIAG && waited % 30 == 29 {
            send(format!("[debug] still waiting — {}", diag_vram()));
        }
        if DIAG && waited % 10 == 9 {
            send(format!(
                "[debug] {} s waiting for ComfyUI — chat model loaded={} port listening={}",
                waited + 1,
                crate::llm::worker_loaded(),
                port_taken()
            ));
        }
        if let Some(st) = server_exit_status() {
            return Err(format!("ComfyUI exited while starting ({st})"));
        }
        if cancel.load(Ordering::SeqCst) {
            return Ok(false);
        }
    }
    Err("ComfyUI server did not become ready within 3 minutes".into())
}

/// How the ComfyUI server this app launched ended, once it has (crashed, or
/// was killed by the OS) — `None` while it runs, or when the server on the
/// port isn't ours.
fn server_exit_status() -> Option<std::process::ExitStatus> {
    SERVER.lock().ok()?.as_mut()?.try_wait().ok().flatten()
}

/// ComfyUI's `GET /queue`: `{"queue_running": [...], "queue_pending": [...]}`,
/// each item `[number, prompt_id, …]`. `None` if the server can't be asked.
fn server_queue() -> Option<serde_json::Value> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(5)))
        .build()
        .into();
    read_json(agent.get(&format!("{SERVER_URL}/queue")).call().ok()?).ok()
}

/// Whether `prompt_id` is among the `key` ("queue_running" / "queue_pending")
/// items of a `GET /queue` reply.
fn queue_has(queue: &serde_json::Value, key: &str, prompt_id: &str) -> bool {
    queue
        .get(key)
        .and_then(|v| v.as_array())
        .is_some_and(|items| items.iter().any(|it| it.get(1).and_then(|id| id.as_str()) == Some(prompt_id)))
}

/// Nothing running or waiting in a `GET /queue` reply.
fn queue_is_idle(queue: &serde_json::Value) -> bool {
    ["queue_running", "queue_pending"]
        .iter()
        .all(|k| queue.get(k).and_then(|v| v.as_array()).is_none_or(|a| a.is_empty()))
}

/// Block until the shared server has nothing running or queued, so a restart
/// can't kill another tab's job. `false` when Stop was pressed meanwhile. An
/// unreadable queue counts as idle (nothing is known to be running).
fn wait_until_idle(cancel: &AtomicBool, status: &dyn Fn(&str)) -> bool {
    let mut told = false;
    loop {
        if cancel.load(Ordering::SeqCst) {
            return false;
        }
        match server_queue() {
            Some(q) if !queue_is_idle(&q) => {
                if !told {
                    status("Waiting for the running job to finish before restarting ComfyUI…");
                    told = true;
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
            _ => return true,
        }
    }
}

/// Copy the end of `comfyui-server.log` into the Log: when the server fails,
/// that's where the reason is (a Python traceback, CUDA out of memory…), and
/// the app shows nothing else of that file.
fn send_server_log_tail(send: &dyn Fn(String)) {
    use std::io::{Read, Seek, SeekFrom};
    let path = comfy_base().join("comfyui-server.log");
    let Ok(mut f) = std::fs::File::open(&path) else { return };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let start = len.saturating_sub(16 * 1024);
    let mut buf = Vec::new();
    if f.seek(SeekFrom::Start(start)).is_err() || f.read_to_end(&mut buf).is_err() {
        return;
    }
    let text = String::from_utf8_lossy(&buf);
    // Reading from mid-file: drop the cut-off first line.
    let text = if start > 0 { text.split_once('\n').map_or("", |(_, rest)| rest) } else { &text };
    let lines = log_tail(text, 25);
    if !lines.is_empty() {
        send(format!("== Last lines of {}:", path.display()));
        for line in lines {
            send(format!("   {line}"));
        }
    }
    // The app's own ComfyUI is the NVIDIA build: on another card it ends
    // here, and the traceback alone reads as if images needed NVIDIA.
    if text.contains("Found no NVIDIA driver") {
        send(match crate::voice::rocm_card() {
            Some(card) => format!(
                "== ComfyUI here has the NVIDIA build of PyTorch, which can't run on the {card}. Click Setup \
                 Requirements: it installs AMD's PyTorch for this card (a few GB, one time), then generate again."
            ),
            None => "== This PC has no NVIDIA card, and its graphics card isn't one AMD's PyTorch supports, so \
                     the ComfyUI the app installs can't run here. Generate on another PC with Settings → Link."
                .to_string(),
        });
    }
}

/// The last `n` non-blank lines of a log as a terminal shows them: tqdm redraws
/// its bar in place with `\r`, so each line's last non-blank segment wins.
fn log_tail(text: &str, n: usize) -> Vec<String> {
    let lines: Vec<&str> = text
        .lines()
        .filter_map(|l| l.split('\r').rev().find(|seg| !seg.trim().is_empty()))
        .map(str::trim_end)
        .collect();
    lines[lines.len().saturating_sub(n)..].iter().map(|s| s.to_string()).collect()
}

fn read_json(resp: ureq::http::Response<ureq::Body>) -> Result<serde_json::Value, String> {
    let bytes = read_bytes(resp)?;
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

fn read_bytes(resp: ureq::http::Response<ureq::Body>) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut buf = Vec::new();
    resp.into_body().into_reader().read_to_end(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

/// Read the newest step-percentage from the ComfyUI server's tqdm output, looking
/// only at log written since `offset` (this run). Returns e.g. 75 for "75%|…".
fn read_progress(path: &Path, offset: u64) -> Option<u32> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    if len <= offset {
        return None;
    }
    // Only the tail of this run's output — the latest progress line is at the end.
    let start = offset.max(len.saturating_sub(8192));
    f.seek(SeekFrom::Start(start)).ok()?;
    let mut s = String::new();
    f.take(len - start).read_to_string(&mut s).ok()?;
    parse_progress(&s)
}

/// The last `NN%|` (tqdm bar) percentage in `s`, if any.
fn parse_progress(s: &str) -> Option<u32> {
    let mut last = None;
    let mut i = 0;
    while let Some(pos) = s[i..].find("%|") {
        let abs = i + pos;
        let mut start = abs;
        let b = s.as_bytes();
        while start > 0 && b[start - 1].is_ascii_digit() {
            start -= 1;
        }
        if start < abs
            && let Ok(n) = s[start..abs].parse::<u32>() {
                last = Some(n);
            }
        i = abs + 2;
    }
    last
}

/// Minimal percent-encoding for the /view query params.
fn urlencode(s: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            _ => {
                let _ = write!(out, "%{b:02X}");
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Provisioning helpers (self-contained; log via a closure)
// ---------------------------------------------------------------------------

/// Run a pip command with retries. PyPI/CDN connections drop mid-download
/// often enough ("Connection broken: IncompleteRead…") that a single attempt
/// can't be trusted for multi-hundred-MB wheels — and pip keeps completed
/// downloads in its wheel cache, so a retry only re-fetches what was cut off.
fn pip_retry(cwd: &Path, py: &str, args: &[&str], send: &dyn Fn(String)) -> bool {
    const ATTEMPTS: u32 = 3;
    for attempt in 1..=ATTEMPTS {
        if run_streamed(cwd, py, args, send) {
            return true;
        }
        if attempt < ATTEMPTS {
            send(format!(
                "== Install hiccup (usually a dropped connection) — retrying, attempt {}/{ATTEMPTS}…",
                attempt + 1
            ));
            std::thread::sleep(std::time::Duration::from_secs(5));
        }
    }
    false
}

fn run_streamed(cwd: &Path, program: &str, args: &[&str], send: &dyn Fn(String)) -> bool {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    send(format!("$ {program} {}", args.join(" ")));
    #[cfg(windows)]
    crate::pixal3d::ensure_kill_on_exit_job();

    let mut cmd = Command::new(program);
    cmd.args(args).current_dir(cwd).stdout(Stdio::piped()).stderr(Stdio::piped());
    crate::pixal3d::hide_window(&mut cmd);
    crate::pixal3d::kill_on_parent_exit(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            send(format!("ERROR: cannot run {program}: {e}"));
            return false;
        }
    };
    let stderr = child.stderr.take();
    let err_handle = stderr.map(|err| {
        // stderr lines are funnelled back through a channel into `send` on the
        // main reader thread to keep `send` single-threaded.
        let (etx, erx) = mpsc::channel::<String>();
        let h = std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                let _ = etx.send(line);
            }
        });
        (erx, h)
    });
    if let Some(out) = child.stdout.take() {
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            send(line);
        }
    }
    if let Some((erx, h)) = err_handle {
        let _ = h.join();
        while let Ok(line) = erx.try_recv() {
            send(line);
        }
    }
    matches!(child.wait(), Ok(s) if s.success())
}

fn download(url: &str, dest: &Path, send: &dyn Fn(String)) -> Result<(), String> {
    download_auth(url, dest, "", send)
}

/// Stream `url` to `dest` through the shared resumable downloader (net.rs:
/// `.part` temp, retry with backoff, Range resume); `bearer` adds an HF token.
fn download_auth(url: &str, dest: &Path, bearer: &str, send: &dyn Fn(String)) -> Result<(), String> {
    let mut last_pct = 0u64;
    crate::net::download(url, dest, bearer, &mut |note| match note {
        crate::net::Note::Progress { got, total } => {
            if let Some(pct) = (got * 100).checked_div(total)
                && pct >= last_pct + 5
            {
                last_pct = pct;
                send(format!("   {pct}%  ({:.1}/{:.1} MB)", got as f64 / 1e6, total as f64 / 1e6));
            }
        }
        crate::net::Note::Retry { attempt, of, err } => {
            send(format!("   connection dropped ({err}) — retry {}/{}", attempt - 1, of - 1));
        }
    })
}

fn unzip(zip_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let file = std::fs::File::open(zip_path).map_err(|e| e.to_string())?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let Some(rel) = entry.enclosed_name() else { continue };
        let out = dest_dir.join(rel);
        if entry.is_dir() {
            let _ = std::fs::create_dir_all(&out);
        } else {
            if let Some(parent) = out.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let mut f = std::fs::File::create(&out).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut f).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod imported_workflow_tests {
    use super::*;

    /// The imported-graph prompt substitution must find the right CLIPTextEncode
    /// nodes (the ones feeding the sampler), so Generate can swap the prompt/seed
    /// into the dropped image's own workflow. Uses a ComfyUI-saved sample from
    /// the local tests/example/ folder; skips when none is present.
    #[test]
    fn traces_sampler_encode_nodes() {
        let Some(p) = crate::sd_metadata::drop_import_tests::example_comfy_png() else { return };
        let meta = crate::sd_metadata::read_generation(&p).expect("metadata");
        let graph = meta.workflow_api.expect("runnable api graph");
        let v: serde_json::Value = serde_json::from_str(&graph).unwrap();
        let map = v.as_object().unwrap();

        // Any sampler (KSampler / KSamplerAdvanced / …).
        let ks = map
            .values()
            .find(|n| {
                n.get("class_type").and_then(|c| c.as_str()).is_some_and(|c| c.starts_with("KSampler"))
            })
            .expect("a sampler node");
        let inputs = ks.get("inputs").unwrap();

        let pos = trace_encode_id(map, inputs.get("positive"), 0).expect("positive encode");
        let neg = trace_encode_id(map, inputs.get("negative"), 0).expect("negative encode");
        assert_ne!(pos, neg, "positive and negative trace to different nodes");
    }
}

#[cfg(test)]
mod ltx2_resolution_tests {
    use super::*;

    fn job(width: i32, height: i32, i2v: bool) -> GenJob {
        GenJob {
            model: GenModel::Ltx2Distilled,
            prompt: "a cat".into(),
            steps: 8,
            guidance: 1.0,
            width,
            height,
            seed: 1,
            checkpoint: None,
            loras: Vec::new(),
            pos_embeds: String::new(),
            neg_embeds: String::new(),
            negative: String::new(),
            frames: 49,
            fps: 24,
            i2v,
            src_image: None,
            imported_workflow: None,
            out_dir: None,
            remote: false,
        }
    }

    fn dims(wf: &serde_json::Value, node: &str, wkey: &str, hkey: &str) -> (i64, i64) {
        let inputs = wf[node]["inputs"].as_object().unwrap();
        (inputs[wkey].as_i64().unwrap(), inputs[hkey].as_i64().unwrap())
    }

    /// The reported bug: selecting Portrait still rendered landscape because the
    /// LTX-2.3 template baked landscape into the base latent (297) and image-resize
    /// (292). A portrait job — like the 1024×1536 tests/example image — must now
    /// produce a taller-than-wide latent and matching image-resize.
    #[test]
    fn portrait_job_yields_portrait_latent() {
        let wf = ltx2_workflow(&job(704, 1280, true), Some("example.png"));
        let (bw, bh) = dims(&wf, "297", "width", "height");
        assert!(bh > bw, "base latent should be portrait, got {bw}x{bh}");
        let (fw, fh) = dims(&wf, "292", "resize_type.width", "resize_type.height");
        assert!(fh > fw, "image resize should be portrait, got {fw}x{fh}");
        // full == 2×base keeps the ×2 upscaler target aligned with the base latent.
        assert_eq!((fw, fh), (bw * 2, bh * 2));
    }

    /// Landscape must be byte-for-byte the template's original values, so the fix
    /// doesn't regress the (default) landscape render.
    #[test]
    fn landscape_job_matches_native_template() {
        let wf = ltx2_workflow(&job(1280, 704, false), None);
        assert_eq!(dims(&wf, "297", "width", "height"), (640, 352));
        assert_eq!(dims(&wf, "292", "resize_type.width", "resize_type.height"), (1280, 704));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A card's click area lies under what's on it: the weight slider's pill
    /// opens and its track's double-click resets, without (de)selecting the
    /// card, and a click elsewhere on the card is the card's.
    #[test]
    fn card_controls_get_their_own_clicks() {
        use crate::slider::rig::{self, Rig};

        struct Card {
            weight: f32,
            card_clicks: u32,
            slider: egui::Rect,
            label: egui::Rect,
        }
        fn scene(ui: &mut egui::Ui, s: &mut Card) {
            let card = lora_card(ui, true, |ui| {
                ui.horizontal(|ui| {
                    ui.set_min_height(crate::slider::HEIGHT);
                    s.label = ui.label("Weight").rect;
                    ui.spacing_mut().slider_width = 120.0;
                    s.slider = ui.add(PillSlider::new(&mut s.weight, 0.0..=2.0).default_value(1.0)).rect;
                });
            });
            s.card_clicks += card.clicked() as u32;
        }
        let none = egui::Rect::NOTHING;
        let mut rig = Rig::new(Card { weight: 0.5, card_clicks: 0, slider: none, label: none }, scene);
        rig.type_in_pill(rig.state.slider, "1.5", egui::Key::Enter);
        assert_eq!(rig.state.weight, 1.5, "the pill opened and took the typed weight");
        rig.double_click(rig::track(rig.state.slider, 120.0, 0.2));
        rig.idle();
        assert_eq!(rig.state.weight, 1.0, "a double-click on the track reset it");
        assert_eq!(rig.state.card_clicks, 0, "none of that was the card's");
        rig.click(rig.state.label.center());
        rig.idle();
        assert_eq!(rig.state.card_clicks, 1, "a click on the card's label is the card's");
    }

    fn job(model: GenModel) -> GenJob {
        GenJob {
            model,
            prompt: "a cat".into(),
            steps: 20,
            guidance: 5.5,
            width: 1024,
            height: 772, // not a multiple of 8: the image comes out 768 tall
            seed: 7,
            checkpoint: None,
            loras: vec![("detail.safetensors".into(), 0.8)],
            pos_embeds: "embedding:good".into(),
            neg_embeds: "embedding:bad".into(),
            negative: "blurry".into(),
            frames: 49,
            fps: 24,
            i2v: false,
            src_image: None,
            imported_workflow: None,
            out_dir: None,
            remote: false,
        }
    }

    /// MiniMax H3's graph is ComfyUI's own template, flattened: the prompt
    /// and the joint video+sound latent from one node, no negative and no
    /// CFG, decoded twice (pictures, sound) into an .mp4 at 24 fps.
    #[test]
    fn minimax_h3_workflow_follows_the_official_template() {
        let mut j = job(GenModel::MiniMaxH3);
        (j.width, j.height, j.frames, j.fps) = (1344, 768, 73, 30);
        let wf = build_workflow(&j, None);
        let of = |class: &str| -> Vec<&serde_json::Value> {
            wf.as_object().unwrap().values().filter(|n| n["class_type"] == class).collect()
        };
        let one = |class: &str| {
            let found = of(class);
            assert_eq!(found.len(), 1, "one {class}");
            &found[0]["inputs"]
        };
        assert_eq!(one("UNETLoader")["unet_name"], H3_UNET);
        assert_eq!((&one("CLIPLoader")["clip_name"], &one("CLIPLoader")["type"]), (&json!(H3_TE), &json!("minimax")));
        let vaes: Vec<&str> = of("VAELoader").iter().map(|n| n["inputs"]["vae_name"].as_str().unwrap()).collect();
        assert!(vaes.len() == 2 && vaes.contains(&H3_VAE) && vaes.contains(&H3_AUDIO_VAE), "{vaes:?}");

        let h3 = one("MiniMaxH3ImageToVideo");
        assert_eq!(h3["prompt"], "a cat embedding:good");
        assert_eq!((&h3["width"], &h3["height"], &h3["length"]), (&json!(1344), &json!(768), &json!(73)));
        assert!(h3.get("first_frame").is_none() && of("LoadImage").is_empty(), "text to video");
        assert_eq!(linked(&wf, &h3["clip"])["class_type"], "CLIPLoader");
        assert_eq!(linked(&wf, &h3["vae"])["inputs"]["vae_name"], H3_VAE);

        // The user's LoRA sits between the UNet and both the scheduler and
        // the guider; no Lightning LoRA without Turbo.
        let loras = of("LoraLoaderModelOnly");
        assert_eq!(loras.len(), 1);
        assert_eq!(loras[0]["inputs"]["lora_name"], "detail.safetensors");
        assert_eq!(linked(&wf, &loras[0]["inputs"]["model"])["class_type"], "UNETLoader");
        let (sched, guider) = (one("BasicScheduler"), one("BasicGuider"));
        assert_eq!(sched["model"], guider["model"]);
        assert_eq!(linked(&wf, &sched["model"])["inputs"]["lora_name"], "detail.safetensors");
        assert_eq!((&sched["steps"], &sched["scheduler"]), (&json!(20), &json!("simple")));
        assert_eq!(linked(&wf, &guider["conditioning"])["class_type"], "MiniMaxH3ImageToVideo");
        assert_eq!(one("KSamplerSelect")["sampler_name"], "res_multistep");
        assert_eq!(one("RandomNoise")["noise_seed"], 7);
        assert!(of("KSampler").is_empty() && of("CLIPTextEncode").is_empty(), "no CFG, no negative");

        // One latent, decoded as pictures and as sound.
        let sampled = one("SamplerCustomAdvanced");
        assert_eq!(sampled["latent_image"], json!([h3_node(&wf), 1]));
        let (pictures, sound) = (one("VAEDecode"), one("VAEDecodeAudio"));
        assert_eq!(pictures["samples"], sound["samples"]);
        assert_eq!(linked(&wf, &pictures["samples"])["class_type"], "SamplerCustomAdvanced");
        assert_eq!(linked(&wf, &pictures["vae"])["inputs"]["vae_name"], H3_VAE);
        assert_eq!(linked(&wf, &sound["vae"])["inputs"]["vae_name"], H3_AUDIO_VAE);
        let video = one("CreateVideo");
        assert_eq!(video["fps"], 24, "the model's own rate, whatever the slider was left at");
        assert_eq!(linked(&wf, &video["audio"])["class_type"], "VAEDecodeAudio");
        let saved = one("SaveVideo");
        assert_eq!((&saved["format"], &saved["filename_prefix"]), (&json!("mp4"), &json!("ClarityH3")));
        // Every link points at a node that's there.
        for node in wf.as_object().unwrap().values() {
            for input in node["inputs"].as_object().unwrap().values() {
                if let Some(link) = input.as_array().filter(|a| a.len() == 2 && a[0].is_string()) {
                    assert!(wf.get(link[0].as_str().unwrap()).is_some(), "{node}");
                }
            }
        }

        // Turbo: the Lightning LoRA first, then the user's; its own steps.
        let mut turbo = job(GenModel::MiniMaxH3Turbo);
        turbo.steps = GenModel::MiniMaxH3Turbo.default_steps();
        let wf = build_workflow(&turbo, None);
        let sched = &wf.as_object().unwrap().values().find(|n| n["class_type"] == "BasicScheduler").unwrap()["inputs"];
        assert_eq!(sched["steps"], 8);
        let user = linked(&wf, &sched["model"]);
        assert_eq!(user["inputs"]["lora_name"], "detail.safetensors");
        let lightning = linked(&wf, &user["inputs"]["model"]);
        assert_eq!(lightning["inputs"]["lora_name"], H3_TURBO_LORA);
        assert_eq!(linked(&wf, &lightning["inputs"]["model"])["class_type"], "UNETLoader");

        // Image to video: the uploaded picture is the first frame.
        let mut i2v = job(GenModel::MiniMaxH3);
        i2v.i2v = true;
        let wf = build_workflow(&i2v, Some("frame.png"));
        let h3 = &wf[h3_node(&wf).as_str()]["inputs"];
        let first = linked(&wf, &h3["first_frame"]);
        assert_eq!((&first["class_type"], &first["inputs"]["image"]), (&json!("LoadImage"), &json!("frame.png")));
    }

    /// Another build of H3's transformer can be picked in its place — told
    /// from the other families' models by its tensors (the official files
    /// carry no metadata), and a Ref2VA build, which this graph can't drive,
    /// by its name. H3's LoRAs are told by what they're stamped with, or by
    /// the same tensors.
    #[test]
    fn minimax_h3_builds_and_loras_are_recognised() {
        use super::lora_sniff_tests::fake_safetensors;
        let t = || json!({"dtype": "F16", "shape": [1], "data_offsets": [0, 0]});
        // Keys verbatim from Comfy-Org/MiniMax-H3's int8 and w6a8 builds.
        let int8 = json!({
            "adaln_t_table": t(), "audio_patch_proj.weight": t(),
            "blocks.0.attn.out_proj.weight_scale": t(), "blocks.0.attn.qkv_proj.weight_scale": t(),
        });
        let w6a8 = json!({
            "adaln_t_table": t(), "blocks.0.attn.qkv_proj.weight_s_channel": t(), "token_refiner.blocks.0.x": t(),
        });
        for (name, header) in [("minimax_h3_fl2va_pruned_w6a8", &w6a8), ("some_h3_finetune", &int8)] {
            let p = fake_safetensors(name, header.clone());
            assert!(matches!(sniff_checkpoint_base(&p), LoraBase::MiniMax), "{name}");
        }
        let p = fake_safetensors("minimax_h3_ref2va_pruned_int8_convrot", int8.clone());
        assert!(matches!(sniff_checkpoint_base(&p), LoraBase::Other), "a Ref2VA build isn't offered");
        // Wan's and Krea 2's models still read as themselves.
        let wan = fake_safetensors("h3_not_wan", json!({"model.diffusion_model.blocks.0.cross_attn.k.weight": t()}));
        assert!(matches!(sniff_checkpoint_base(&wan), LoraBase::Wan));
        let krea = fake_safetensors("h3_not_krea", json!({"blocks.0.attn.wq.weight": t()}));
        assert!(matches!(sniff_checkpoint_base(&krea), LoraBase::Krea2));

        // The family's picker lists them, without the built-in one twice.
        assert!(GenFamily::MiniMax.uses_checkpoint_picker());
        assert_eq!(GenFamily::MiniMax.model_subdir(), "diffusion_models");
        assert_eq!(GenFamily::MiniMax.builtin_ckpt_files(), [H3_UNET]);
        // Picked, it loads in place of the built-in transformer — and only
        // that changes.
        let mut j = job(GenModel::MiniMaxH3);
        let built_in = build_workflow(&j, None);
        j.checkpoint = Some("minimax_h3_fl2va_pruned_w6a8.safetensors".into());
        let mut picked = build_workflow(&j, None);
        let unet = h3_loader(&picked);
        assert_eq!(picked[unet.as_str()]["inputs"]["unet_name"], "minimax_h3_fl2va_pruned_w6a8.safetensors");
        picked[unet.as_str()]["inputs"]["unet_name"] = json!(H3_UNET);
        assert_eq!(picked, built_in);

        // LoRAs: the official Lightning LoRA's stamp, Pika's, and bare tensors.
        let lightning = fake_safetensors(
            "h3_lightning",
            json!({
                "__metadata__": {"base_model": "Comfy-Org/MiniMax-H3 minimax_h3_fl2va_bf16.safetensors", "training_rank": "128"},
                "diffusion_model.blocks.0.attn.qkv_proj.alpha": t(),
            }),
        );
        assert!(matches!(sniff_lora_base(&lightning), LoraBase::MiniMax));
        let pika = fake_safetensors("h3_pika", json!({"__metadata__": {"base_model": "MiniMaxAI/MiniMax-H3"}}));
        assert!(matches!(sniff_lora_base(&pika), LoraBase::MiniMax));
        let bare = fake_safetensors(
            "h3_bare",
            json!({
                "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": t(),
                "diffusion_model.blocks.0.mlp.fc1.lora_A.weight": t(),
            }),
        );
        assert!(matches!(sniff_lora_base(&bare), LoraBase::MiniMax));
        let kohya = fake_safetensors("h3_kohya", json!({"lora_unet_blocks_0_attn_qkv_proj.lora_down.weight": t()}));
        assert!(matches!(sniff_lora_base(&kohya), LoraBase::MiniMax));
        // A `base_model` stamp names the other families too.
        let flux = fake_safetensors("h3_base_flux", json!({"__metadata__": {"base_model": "black-forest-labs/FLUX.1-dev"}}));
        assert!(matches!(sniff_lora_base(&flux), LoraBase::Flux));
    }

    /// The id of the graph's UNETLoader node.
    fn h3_loader(wf: &serde_json::Value) -> String {
        wf.as_object().unwrap().iter().find(|(_, n)| n["class_type"] == "UNETLoader").unwrap().0.clone()
    }

    /// The id of the graph's MiniMaxH3ImageToVideo node.
    fn h3_node(wf: &serde_json::Value) -> String {
        wf.as_object().unwrap().iter().find(|(_, n)| n["class_type"] == "MiniMaxH3ImageToVideo").unwrap().0.clone()
    }

    /// H3's clip lengths sit on a grid of 17k+5 frames, and its canvas on
    /// multiples of 32 within the 1344×768 it was trained for.
    #[test]
    fn minimax_h3_snaps_length_and_canvas() {
        for (frames, length) in [(1, 5), (5, 5), (6, 22), (25, 39), (73, 73), (74, 90), (97, 107), (124, 124), (257, 260)] {
            assert_eq!(h3_length(frames), length, "{frames} frames");
        }
        assert_eq!(h3_canvas(1344, 768), (1344, 768));
        assert_eq!(h3_canvas(768, 1344), (768, 1344));
        assert_eq!(h3_canvas(864, 480), (864, 480));
        assert_eq!(h3_canvas(870, 500), (864, 480));
        // Bigger than it was trained for: scaled down, its shape kept.
        for (w, h) in [(2688, 1536), (2048, 2048), (1536, 2688), (1408, 800)] {
            let (cw, ch) = h3_canvas(w, h);
            assert!(cw % 32 == 0 && ch % 32 == 0 && (cw as i64) * (ch as i64) <= H3_MAX_PIXELS, "{w}x{h} -> {cw}x{ch}");
            let (asked, got) = (w as f64 / h as f64, cw as f64 / ch as f64);
            assert!((asked / got - 1.0).abs() < 0.08, "{w}x{h} -> {cw}x{ch}");
        }
        assert_eq!(h3_canvas(2688, 1536), (1344, 768));
        // The tab opens on the model's own 768p, three seconds long.
        let state = GenerateState::new(GenFamily::MiniMax);
        assert_eq!((state.width, state.height, state.frames), (1344, 768, 73));
        assert_eq!(aspect_dims(GenFamily::MiniMax, 1, DEFAULT_SIZE), (1344, 768));
        assert_eq!(h3_canvas(1344, 768), aspect_dims(GenFamily::MiniMax, 1, DEFAULT_SIZE));
    }

    /// MiniMax H3 is a video family with its own files; Turbo also needs
    /// the Lightning LoRA. An old ComfyUI is told apart from a new one.
    #[test]
    fn minimax_h3_is_a_video_family() {
        assert!(GenFamily::MiniMax.is_video() && GenFamily::VIDEO.contains(&GenFamily::MiniMax));
        assert!(!GenFamily::MiniMax.has_guidance() && GenFamily::Wan.has_guidance());
        assert_eq!((GenFamily::MiniMax.fixed_fps(), GenFamily::Ltx.fixed_fps()), (Some(24), None));
        assert_eq!(GenModel::all_for(GenFamily::MiniMax), [GenModel::MiniMaxH3, GenModel::MiniMaxH3Turbo]);
        for m in GenModel::all_for(GenFamily::MiniMax) {
            assert!(m.family() == GenFamily::MiniMax);
        }
        let files = |m| required_files(m).into_iter().map(|(sub, f)| format!("{sub}/{f}")).collect::<Vec<_>>();
        let base = files(GenModel::MiniMaxH3);
        assert_eq!(
            base,
            [
                format!("diffusion_models/{H3_UNET}"),
                format!("text_encoders/{H3_TE}"),
                format!("vae/{H3_VAE}"),
                format!("vae/{H3_AUDIO_VAE}"),
            ]
        );
        let turbo = files(GenModel::MiniMaxH3Turbo);
        assert_eq!(turbo[..4], base[..]);
        assert_eq!(turbo[4], format!("loras/{H3_TURBO_LORA}"));
        assert!(LoraBase::MiniMax.matches(GenFamily::MiniMax) && !LoraBase::MiniMax.matches(GenFamily::Wan));

        for (version, old) in [("0.29.9", true), ("0.3.75", true), ("0.30.0", false), ("0.45.0", false), ("1.0.0", false), ("v0.29.0", true), ("nightly", false), ("", false)] {
            assert_eq!(comfy_older_than(version, H3_MIN_COMFY), old, "{version:?}");
        }
    }

    /// MiniMax H3's graph, checked by a running ComfyUI (`CTF_COMFY_URL`,
    /// e.g. http://127.0.0.1:8188): it knows every node and input — the only
    /// thing it may turn down is a model file that isn't downloaded. (With
    /// the files there, this queues a real 5-frame job.)
    #[test]
    #[ignore]
    fn minimax_h3_workflow_validates_on_comfyui() {
        let url = std::env::var("CTF_COMFY_URL").expect("set CTF_COMFY_URL");
        for model in [GenModel::MiniMaxH3, GenModel::MiniMaxH3Turbo] {
            let mut j = job(model);
            (j.width, j.height, j.frames, j.loras) = (352, 352, 5, vec![]);
            let wf = build_workflow(&j, None);
            let agent: ureq::Agent = ureq::Agent::config_builder().http_status_as_error(false).build().into();
            let mut resp = agent
                .post(format!("{url}/prompt"))
                .header("Content-Type", "application/json")
                .send(json!({"prompt": wf}).to_string())
                .expect("ComfyUI answers");
            let status = resp.status().as_u16();
            let body: serde_json::Value =
                serde_json::from_str(&resp.body_mut().read_to_string().expect("a body")).expect("json");
            eprintln!("[{model:?}] {status}: {body}");
            if status == 200 {
                continue;
            }
            let errors = body["node_errors"].as_object().expect("node errors");
            assert!(!errors.is_empty(), "{body}");
            for (node, e) in errors {
                for err in e["errors"].as_array().unwrap() {
                    let input = err["extra_info"]["input_name"].as_str().unwrap_or("");
                    assert_eq!(err["type"], "value_not_in_list", "node {node}: {err}");
                    assert!(["unet_name", "clip_name", "vae_name", "lora_name"].contains(&input), "node {node}: {err}");
                }
            }
        }
    }

    /// The node a `[id, slot]` link input points at.
    fn linked<'a>(wf: &'a serde_json::Value, link: &serde_json::Value) -> &'a serde_json::Value {
        &wf[link[0].as_str().unwrap()]
    }

    /// The PNG metadata must state what each built-in graph really runs — its
    /// KSampler's sampler/scheduler/steps, the negative encoder's text (none
    /// when the graph ignores it) and the latent size — not a fixed "Euler" and
    /// an empty negative.
    #[test]
    fn params_match_each_builtin_workflow() {
        let a1111 = |s: &str| match s {
            "euler" => "Euler",
            "dpmpp_2m" => "DPM++ 2M",
            "er_sde" => "er_sde",
            "simple" => "Simple",
            "karras" => "Karras",
            other => panic!("no metadata name for {other}"),
        };
        for model in [GenModel::SchnellQ4, GenModel::ZImageFast, GenModel::SdxlBase, GenModel::AnimaBase, GenModel::Krea2Turbo] {
            let j = job(model);
            let wf = build_workflow(&j, None);
            let params = build_params(&j, ImportedOverrides::default());
            let ks = wf.as_object().unwrap().values().find(|n| n["class_type"] == "KSampler").unwrap();
            let inputs = &ks["inputs"];
            let sampler = a1111(inputs["sampler_name"].as_str().unwrap());
            let schedule = a1111(inputs["scheduler"].as_str().unwrap());
            assert!(params.contains(&format!("Sampler: {sampler}, Schedule type: {schedule},")), "{params}");
            assert!(params.contains(&format!("Steps: {},", inputs["steps"])), "{params}");

            let neg = linked(&wf, &inputs["negative"]);
            // cfg 1 skips the negative; a ConditioningZeroOut has no text.
            if neg["class_type"] == "CLIPTextEncode" && inputs["cfg"].as_f64() != Some(1.0) {
                let text = neg["inputs"]["text"].as_str().unwrap();
                assert!(params.contains(&format!("\nNegative prompt: {text}\n")), "{params}");
            } else {
                assert!(!params.contains("Negative prompt"), "{params}");
            }

            let latent = &linked(&wf, &inputs["latent_image"])["inputs"];
            let (w, h) = (latent["width"].as_i64().unwrap() / 8 * 8, latent["height"].as_i64().unwrap() / 8 * 8);
            assert!(params.contains(&format!("Size: {w}x{h},")), "{params}");
            assert!(params.starts_with("a cat embedding:good <lora:detail:0.8>"), "{params}");
        }
    }

    #[test]
    fn params_name_a_picked_checkpoint() {
        let mut j = job(GenModel::SdxlBase);
        j.checkpoint = Some("juggernautXL_v9.safetensors".into());
        assert!(build_params(&j, ImportedOverrides::default()).contains("Model: juggernautXL_v9,"));
    }

    /// An imported graph runs its own model/steps/CFG/size/LoRAs — only what was
    /// swapped into it may be recorded.
    #[test]
    fn imported_params_record_only_what_was_swapped_in() {
        let mut j = job(GenModel::SdxlBase);
        j.imported_workflow = Some("{}".into());
        let version = format!("Version: Clarity TagFlow v{}", env!("CARGO_PKG_VERSION"));

        let all = ImportedOverrides { prompt: true, negative: true, seed: true };
        let params = build_params(&j, all);
        assert_eq!(params, format!("a cat embedding:good\nNegative prompt: blurry embedding:bad\nSeed: 7, {version}"));
        for absent in ["Steps:", "Model:", "CFG scale:", "Size:", "Sampler:", "<lora:"] {
            assert!(!params.contains(absent), "{absent} in {params}");
        }
        assert_eq!(build_params(&j, ImportedOverrides::default()), version);
    }

    #[test]
    fn override_imported_reports_what_it_replaced() {
        let j = job(GenModel::SdxlBase);
        let graph = json!({
            "3": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 30, "cfg": 7.0,
                "positive": ["6", 0], "negative": ["7", 0], "model": ["4", 0], "latent_image": ["5", 0]}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "old positive", "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "old negative", "clip": ["4", 1]}}
        })
        .to_string();
        let (wf, applied) = override_imported(&graph, &j).unwrap();
        assert!(applied.prompt && applied.negative && applied.seed);
        assert_eq!(wf["6"]["inputs"]["text"], "a cat embedding:good");
        assert_eq!(wf["3"]["inputs"]["seed"], 7);
        assert_eq!(wf["3"]["inputs"]["steps"], 30, "the graph keeps its own steps");

        // A custom sampler this can't trace: nothing swapped, nothing claimed.
        let custom = json!({
            "1": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["2", 0]}},
            "2": {"class_type": "RandomNoise", "inputs": {"noise_seed": 3}}
        })
        .to_string();
        let (_, applied) = override_imported(&custom, &j).unwrap();
        assert!(!applied.prompt && !applied.negative && !applied.seed);
    }

    /// Stop must only touch this tab's prompt: find it in GET /queue.
    #[test]
    fn queue_lookup() {
        let q = json!({
            "queue_running": [[5, "abc", {}, {}, []]],
            "queue_pending": [[6, "def", {}, {}, []]]
        });
        assert!(queue_has(&q, "queue_running", "abc"));
        assert!(!queue_has(&q, "queue_running", "def"));
        assert!(queue_has(&q, "queue_pending", "def"));
        assert!(!queue_has(&q, "queue_pending", "zzz"));
        assert!(!queue_is_idle(&q));
        assert!(!queue_is_idle(&json!({"queue_running": [], "queue_pending": [[1, "x"]]})));
        assert!(queue_is_idle(&json!({"queue_running": [], "queue_pending": []})));
    }

    /// The server log tail as a terminal shows it: tqdm's `\r` redraws keep
    /// only the latest bar, blank lines are dropped, the newest `n` lines kept.
    #[test]
    fn log_tail_reads_like_a_terminal() {
        let log = "boot\n\nTraceback (most recent call last):\r\n  File \"main.py\", line 9\n \
                   10%|#   | 1/10\r 50%|#####   | 5/10\r\nImportError: no module named torch\n";
        assert_eq!(
            log_tail(log, 3),
            ["  File \"main.py\", line 9", " 50%|#####   | 5/10", "ImportError: no module named torch"]
        );
        assert_eq!(log_tail(log, 50).len(), 5);
        assert!(log_tail("", 5).is_empty());
    }

    /// An embedding picked from "Show for other models" is used, not dropped.
    #[test]
    fn other_family_embedding_selection_is_applied() {
        let mut state = GenerateState::new(GenFamily::Flux);
        state.embeddings = vec![EmbeddingEntry {
            file: "sdxl_style.safetensors".into(),
            base: LoraBase::Sdxl,
            sniffed: true,
            selected: true,
            negative: false,
            strength: 1.0,
            thumb: None,
            thumb_missing: false,
        }];
        assert_eq!(embed_tokens(&state, false), "embedding:sdxl_style");
        assert_eq!(embed_tokens(&state, true), "");
    }
}

// ---------------------------------------------------------------------------
// Link: generating on another PC's GPU (Settings → Link).
//
// A receiver's job travels as its settings (`WireJob`) — never a workflow —
// and the host builds the workflow itself with its built-in pipelines, runs
// it on its own ComfyUI, and streams the result back; the receiver saves it
// in its outputs folder like a job of its own. The receiver's pickers list
// the host's models, LoRAs and embeddings (`Catalog`), and the host's LoRA
// thumbnails are cached per host.
// ---------------------------------------------------------------------------

/// A generation job as it travels over Link: the settings of `GenJob`, with
/// the start image as the call's file (`src`: its name).
#[derive(serde::Serialize, serde::Deserialize)]
struct WireJob {
    model: GenModel,
    prompt: String,
    steps: i32,
    guidance: f32,
    width: i32,
    height: i32,
    seed: i64,
    checkpoint: Option<String>,
    loras: Vec<(String, f32)>,
    pos_embeds: String,
    neg_embeds: String,
    negative: String,
    frames: i32,
    fps: i32,
    i2v: bool,
    src: Option<String>,
}

/// What a host has ready to generate with.
#[derive(serde::Serialize, serde::Deserialize, Default, Clone)]
struct Catalog {
    /// ComfyUI is set up on the host.
    installed: bool,
    /// The built-in variants with every file in place.
    ready: Vec<GenModel>,
    checkpoints: Vec<(String, LoraBase)>,
    loras: Vec<(String, LoraBase)>,
    embeddings: Vec<(String, LoraBase)>,
}

/// A plain file name (a model / LoRA / embedding in the host's folders) —
/// nothing that could reach outside them.
fn plain_model_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && name != "."
        && name != ".."
        && !name.contains(['/', '\\', ':'])
        && !name.chars().any(char::is_control)
}

/// The host this tab's jobs run on: linked to one that shares this kind of
/// generation (and the owner wants that). (Peer, host name.)
fn remote(family: GenFamily) -> Option<(Arc<crate::link::Peer>, String)> {
    crate::link::remote_gen(family.is_video())
}

/// Each frame: follow Link — the host this tab runs on (if any) and its
/// catalog, which the pickers list instead of this PC's files.
fn sync_remote(state: &mut GenerateState, ctx: &egui::Context) {
    match remote(state.family) {
        Some((peer, name)) => {
            let cache = crate::link::host_cache_dir(&peer.key);
            *PICKER_HOST.lock().unwrap_or_else(|e| e.into_inner()) = Some((peer.clone(), cache));
            state.remote_host = Some(name);
            let cat = host_catalog(&peer, ctx);
            let generation = CATALOG_GEN.load(Ordering::SeqCst);
            if cat.is_some() && (state.remote_catalog.is_none() || generation != state.catalog_seen) {
                state.remote_catalog = cat;
                state.catalog_seen = generation;
                refresh_loras(state, ctx);
                refresh_embeddings(state, ctx);
                refresh_checkpoints(state);
            }
        }
        None => {
            *PICKER_HOST.lock().unwrap_or_else(|e| e.into_inner()) = None;
            if state.remote_host.take().is_some() || state.remote_catalog.take().is_some() {
                // Back to this PC's own files (listed again when a picker opens).
                state.loras.clear();
                state.embeddings.clear();
                state.checkpoints.clear();
                state.checkpoint = None;
            }
        }
    }
}

/// Can the host run this tab's job? `Err` says why not.
fn remote_ready(state: &GenerateState, host: &str) -> Result<(), String> {
    let Some(cat) = &state.remote_catalog else {
        return Err(match catalog_error() {
            Some(e) => format!("Couldn't get {host}'s models: {e}"),
            None => format!("Checking {host}'s models…"),
        });
    };
    if !cat.installed {
        return Err(format!("{host} hasn't set up generation (Setup Requirements there)"));
    }
    match &state.checkpoint {
        Some(f) if !cat.checkpoints.iter().any(|(c, _)| c == f) => Err(format!("{host} doesn't have {f}")),
        Some(_) => Ok(()),
        None if cat.ready.contains(&state.model) => Ok(()),
        None => Err(format!("{} isn't set up on {host}", state.model.label())),
    }
}

/// Host side: is this job a video one? (`None`: not a job.)
pub(crate) fn remote_is_video(body: &serde_json::Value) -> Option<bool> {
    let job: WireJob = serde_json::from_value(body.get("job")?.clone()).ok()?;
    Some(job.model.family().is_video())
}

/// Host side: what's set up here.
pub(crate) fn remote_catalog() -> Result<serde_json::Value, String> {
    let families =
        [GenFamily::Flux, GenFamily::ZImage, GenFamily::Ltx, GenFamily::Wan, GenFamily::MiniMax, GenFamily::Sdxl, GenFamily::Anima, GenFamily::Krea2];
    let ready = families
        .iter()
        .flat_map(|f| GenModel::all_for(*f).iter().copied())
        .filter(|m| missing_files(*m, None).is_empty())
        .collect();
    let base_of = |path: &Path, sniff: fn(&Path) -> LoraBase| -> LoraBase {
        if let Some(b) = SNIFF_CACHE.lock().unwrap_or_else(|e| e.into_inner()).get(path) {
            return *b;
        }
        let b = sniff(path);
        SNIFF_CACHE.lock().unwrap_or_else(|e| e.into_inner()).insert(path.to_path_buf(), b);
        b
    };
    let loras_dir = comfy_base().join("ComfyUI").join("models").join("loras");
    let catalog = Catalog {
        installed: is_installed(),
        ready,
        checkpoints: scan_checkpoints().into_iter().map(|(f, p)| (f, base_of(&p, sniff_checkpoint_base))).collect(),
        loras: scan_loras()
            .into_iter()
            .map(|f| {
                let b = base_of(&loras_dir.join(&f), sniff_lora_base);
                (f, b)
            })
            .collect(),
        embeddings: scan_embeddings().into_iter().map(|(f, p)| (f, base_of(&p, sniff_embedding_base))).collect(),
    };
    serde_json::to_value(catalog).map_err(|e| e.to_string())
}

/// Host side: run a Link device's job with this PC's ComfyUI and models,
/// streaming its log and progress, then the result.
pub(crate) fn remote_run(call: &crate::link::Incoming, ctx: &egui::Context) -> Result<serde_json::Value, String> {
    use serde_json::json;
    let wire: WireJob = serde_json::from_value(call.body.get("job").cloned().unwrap_or_default())
        .map_err(|_| "Bad generation job".to_string())?;
    // Only what the built-in pipelines take, within sane bounds.
    let names_ok = wire.checkpoint.iter().all(|c| plain_model_name(c))
        && wire.loras.len() <= 32
        && wire.loras.iter().all(|(f, w)| plain_model_name(f) && w.is_finite() && w.abs() <= 10.0)
        && [&wire.pos_embeds, &wire.neg_embeds].iter().all(|t| t.len() <= 4096 && !t.contains(['/', '\\']));
    let sizes_ok = (64..=4096).contains(&wire.width)
        && (64..=4096).contains(&wire.height)
        && (1..=200).contains(&wire.steps)
        && (1..=1000).contains(&wire.frames)
        && (1..=120).contains(&wire.fps)
        && wire.guidance.is_finite()
        && (0.0..=50.0).contains(&wire.guidance)
        && wire.prompt.len() <= 32_000
        && wire.negative.len() <= 32_000;
    if !names_ok || !sizes_ok {
        return Err("That job's settings aren't allowed".into());
    }
    let dir = crate::link::job_dir("gen");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let job_name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    // The start image, under its own extension.
    let src_image = match (&wire.src, call.blobs.first()) {
        (Some(name), Some((_, path))) if wire.i2v => {
            let ext = Path::new(name)
                .extension()
                .and_then(|e| e.to_str())
                .filter(|e| e.len() <= 5 && e.chars().all(|c| c.is_ascii_alphanumeric()))
                .unwrap_or("png")
                .to_ascii_lowercase();
            // Its name in ComfyUI's input folder too: unique to this job.
            let dest = dir.join(format!("link-{}-{job_name}.{ext}", std::process::id()));
            std::fs::rename(path, &dest).map_err(|e| e.to_string())?;
            Some(dest)
        }
        (_, _) if wire.i2v => {
            let _ = std::fs::remove_dir_all(&dir);
            return Err("Image-to-video needs a start image".into());
        }
        _ => None,
    };
    let out = dir.join("out");
    let job = GenJob {
        model: wire.model,
        prompt: wire.prompt,
        steps: wire.steps,
        guidance: wire.guidance,
        width: wire.width,
        height: wire.height,
        seed: wire.seed,
        checkpoint: wire.checkpoint,
        loras: wire.loras,
        pos_embeds: wire.pos_embeds,
        neg_embeds: wire.neg_embeds,
        negative: wire.negative,
        frames: wire.frames,
        fps: wire.fps,
        i2v: wire.i2v,
        src_image,
        imported_workflow: None,
        out_dir: Some(out),
        remote: true,
    };
    let (tx, rx) = mpsc::channel();
    let cancel = call.cancel_flag();
    let ctx = ctx.clone();
    let runner = std::thread::Builder::new()
        .name("link-generate".into())
        .spawn(move || {
            let ok = run_generate(job, &tx, &ctx, &cancel);
            let _ = tx.send(RunnerMsg::Done(ok));
        })
        .map_err(|e| e.to_string())?;
    let mut ok = false;
    while let Ok(msg) = rx.recv() {
        match msg {
            RunnerMsg::Line(text) => {
                call.event(json!({ "kind": "line", "text": text }));
            }
            RunnerMsg::Status(text) => {
                call.event(json!({ "kind": "status", "text": text }));
            }
            RunnerMsg::Output(path) => {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                if let Err(e) = call.blob(&name, &path) {
                    call.event(json!({ "kind": "line", "text": format!("ERROR: sending the result failed: {e}") }));
                }
                let _ = std::fs::remove_file(&path);
            }
            RunnerMsg::Done(done) => {
                ok = done;
                break;
            }
            RunnerMsg::Nodes(_) => {}
        }
    }
    let _ = runner.join();
    let _ = std::fs::remove_dir_all(&dir);
    Ok(json!({ "ok": ok }))
}

/// Host side: the cached Civitai previews of LoRAs / embeddings a device's
/// picker shows. Ones not fetched yet are fetched here for next time.
pub(crate) fn remote_thumbs(call: &crate::link::Incoming, ctx: &egui::Context) -> Result<serde_json::Value, String> {
    use serde_json::json;
    let embeddings = call.body.get("kind").and_then(serde_json::Value::as_str) == Some("embedding");
    let files: Vec<String> = serde_json::from_value(call.body.get("files").cloned().unwrap_or_default())
        .map_err(|_| "Bad request".to_string())?;
    let files: Vec<String> = files.into_iter().filter(|f| plain_model_name(f)).take(2000).collect();
    let dir = if embeddings { local_embedding_thumbs_dir() } else { local_lora_thumbs_dir() };
    let mut none = Vec::new();
    let mut missing = Vec::new();
    for f in &files {
        let stem = if embeddings { embed_stem(f) } else { f.trim_end_matches(".safetensors") };
        let img = dir.join(format!("{stem}.img"));
        if img.is_file() {
            if call.blob(&format!("{stem}.img"), &img).is_err() {
                break;
            }
            let gif = dir.join(format!("{stem}.gif"));
            if gif.is_file() && call.blob(&format!("{stem}.gif"), &gif).is_err() {
                break;
            }
        } else if dir.join(format!("{stem}.none")).exists() {
            none.push(stem.to_string());
        } else {
            missing.push(f.clone());
        }
    }
    if !missing.is_empty() {
        if embeddings {
            spawn_embedding_thumb_fetch(missing, ctx.clone(), false);
        } else {
            spawn_lora_thumb_fetch(missing, ctx.clone(), false);
        }
    }
    Ok(json!({ "none": none }))
}

/// Host side: a LoRA's trigger words and training facts.
pub(crate) fn remote_lora_info(call: &crate::link::Incoming) -> Result<serde_json::Value, String> {
    let file = call.body.get("file").and_then(serde_json::Value::as_str).unwrap_or_default();
    if !plain_model_name(file) {
        return Err("Bad request".into());
    }
    let path = comfy_base().join("ComfyUI").join("models").join("loras").join(file);
    let info = read_lora_info(&path);
    Ok(serde_json::json!({ "triggers": info.triggers, "facts": info.facts }))
}

/// The ComfyUI server this process started has work queued or running (the
/// app closing waits for it: the server stops with the process).
pub(crate) fn server_busy_if_ours() -> bool {
    let ours = SERVER.lock().map(|s| s.is_some()).unwrap_or(false);
    ours && server_queue().is_some_and(|q| !queue_is_idle(&q))
}

/// Background host: stop the ComfyUI server this process started (to give
/// its GPU memory back while nobody's generating).
pub(crate) fn stop_server_if_ours() {
    let ours = SERVER.lock().map(|s| s.is_some()).unwrap_or(false);
    if ours && server_queue().is_none_or(|q| queue_is_idle(&q)) {
        stop_server();
    }
}

/// Receiver side: run `job` on the host, relaying its log and progress, and
/// save the result in this PC's outputs folder.
fn run_on_host(
    job: GenJob,
    peer: &Arc<crate::link::Peer>,
    host: &str,
    tx: &mpsc::Sender<RunnerMsg>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
) -> bool {
    use crate::link::{BlobSrc, CallEvent};
    use serde_json::Value;
    let send = |s: String| {
        let _ = tx.send(RunnerMsg::Line(s));
        ctx.request_repaint();
    };
    let status = |s: String| {
        let _ = tx.send(RunnerMsg::Status(s));
        ctx.request_repaint();
    };
    if job.imported_workflow.is_some() {
        send(format!(
            "ERROR: imported workflows run on this PC only — clear it from the + menu to generate on {host}, \
             or turn off \"Image and video generation\" in Settings → Link to run it here."
        ));
        return false;
    }
    let mut blobs = Vec::new();
    let mut src = None;
    if job.i2v {
        let Some(path) = &job.src_image else {
            send("ERROR: select an image to animate first".into());
            return false;
        };
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "start.png".into());
        let blob = if crate::archive::is_entry(path) {
            match crate::archive::read(path) {
                Ok(data) => BlobSrc::Bytes { name: name.clone(), data },
                Err(e) => {
                    send(format!("ERROR: couldn't read the start image: {e}"));
                    return false;
                }
            }
        } else {
            BlobSrc::File { name: name.clone(), path: path.clone() }
        };
        blobs.push(blob);
        src = Some(name);
    }
    let family = job.model.family();
    let wire = WireJob {
        model: job.model,
        prompt: job.prompt,
        steps: job.steps,
        guidance: job.guidance,
        width: job.width,
        height: job.height,
        seed: job.seed,
        checkpoint: job.checkpoint,
        loras: job.loras,
        pos_embeds: job.pos_embeds,
        neg_embeds: job.neg_embeds,
        negative: job.negative,
        frames: job.frames,
        fps: job.fps,
        i2v: job.i2v,
        src,
    };
    send(format!("== Generating on {host}"));
    status(format!("Sending to {host}…"));
    let body = serde_json::json!({ "job": wire });
    let mut call = match peer.call("gen.run", body, blobs, &crate::link::temp_dir()) {
        Ok(c) => c,
        Err(e) => {
            send(format!("ERROR: {host}: {e}"));
            return false;
        }
    };
    let outdir = comfy_base().join("outputs").join(family.out_dir());
    let result = crate::link::finish_call(&mut call, &|| cancel.load(Ordering::SeqCst), &mut |ev| match ev {
        CallEvent::Event(v) => {
            let text = v.get("text").and_then(Value::as_str).unwrap_or_default().to_string();
            match v.get("kind").and_then(Value::as_str) {
                Some("status") => status(text),
                Some("line") => send(text),
                _ => {}
            }
        }
        CallEvent::Blob { name, path } => {
            let _ = std::fs::create_dir_all(&outdir);
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let ext = Path::new(&name)
                .extension()
                .and_then(|e| e.to_str())
                .filter(|e| e.len() <= 5 && e.chars().all(|c| c.is_ascii_alphanumeric()))
                .unwrap_or("png")
                .to_ascii_lowercase();
            let dest = (0..1000)
                .map(|n| outdir.join(if n == 0 { format!("gen_{stamp}.{ext}") } else { format!("gen_{stamp}_{n}.{ext}") }))
                .find(|p| !p.exists())
                .unwrap_or_else(|| outdir.join(format!("gen_{stamp}.{ext}")));
            match crate::move_file(&path, &dest) {
                Ok(()) => {
                    send(format!("== Saved {}", dest.display()));
                    let _ = tx.send(RunnerMsg::Output(dest));
                    ctx.request_repaint();
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&path);
                    send(format!("ERROR: could not save the result: {e}"));
                }
            }
        }
        _ => {}
    });
    match result {
        Ok(v) => v.get("ok").and_then(Value::as_bool).unwrap_or(false),
        Err(e) => {
            send(format!("ERROR: {host}: {e}"));
            false
        }
    }
}

/// The host's catalog as last fetched, with the host it's from and when.
static CATALOG: std::sync::Mutex<Option<(Vec<u8>, std::time::Instant, Catalog)>> = std::sync::Mutex::new(None);
static CATALOG_FETCHING: AtomicBool = AtomicBool::new(false);
/// Bumped whenever a catalog arrives (a tab showing an older one refreshes).
static CATALOG_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The last failed fetch: from which host, when, and why (tried again after
/// a while — not every frame).
static CATALOG_ERR: std::sync::Mutex<Option<(Vec<u8>, std::time::Instant, String)>> = std::sync::Mutex::new(None);

/// Why the open tab's host has no catalog, if fetching it failed.
fn catalog_error() -> Option<String> {
    let (peer, _) = picker_host()?;
    CATALOG_ERR.lock().unwrap_or_else(|e| e.into_inner()).as_ref().filter(|(k, _, _)| *k == peer.key).map(|(_, _, e)| e.clone())
}

/// A catalog as the host sent it, read leniently: a model or base this
/// version doesn't know is left out (or its base unknown) rather than the
/// whole list failing, and a name that isn't a plain file name is dropped
/// (it names a file in this PC's preview cache).
fn parse_catalog(v: &serde_json::Value) -> Catalog {
    let list = |k: &str| v.get(k).and_then(serde_json::Value::as_array).cloned().unwrap_or_default();
    let named = |k: &str| -> Vec<(String, LoraBase)> {
        list(k)
            .into_iter()
            .filter_map(|e| {
                let (name, base) = serde_json::from_value::<(String, serde_json::Value)>(e).ok()?;
                plain_model_name(&name).then(|| (name, serde_json::from_value(base).unwrap_or(LoraBase::Unknown)))
            })
            .collect()
    };
    Catalog {
        installed: v.get("installed").and_then(serde_json::Value::as_bool).unwrap_or(false),
        ready: list("ready").into_iter().filter_map(|m| serde_json::from_value(m).ok()).collect(),
        checkpoints: named("checkpoints"),
        loras: named("loras"),
        embeddings: named("embeddings"),
    }
}

/// The host's catalog (fetched again in the background when it's a minute
/// old, or from another host; `None` until the first one arrives). A failed
/// fetch is tried again after 30 seconds, or on Refresh.
fn host_catalog(peer: &Arc<crate::link::Peer>, ctx: &egui::Context) -> Option<Catalog> {
    let cached = CATALOG
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .filter(|(k, _, _)| *k == peer.key)
        .map(|(_, t, c)| (t.elapsed(), c.clone()));
    let failed_lately = CATALOG_ERR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|(k, t, _)| *k == peer.key && t.elapsed() < std::time::Duration::from_secs(30));
    let stale = CATALOG_STALE.load(Ordering::SeqCst)
        || (!failed_lately && cached.as_ref().is_none_or(|(age, _)| *age > std::time::Duration::from_secs(60)));
    if stale && !CATALOG_FETCHING.swap(true, Ordering::SeqCst) {
        CATALOG_STALE.store(false, Ordering::SeqCst);
        let peer = peer.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let fetched = peer
                .call("gen.catalog", serde_json::json!({}), Vec::new(), &crate::link::temp_dir())
                .and_then(|mut c| crate::link::finish_call(&mut c, &|| false, &mut |_| {}));
            match fetched {
                Ok(v) => {
                    *CATALOG.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((peer.key.clone(), std::time::Instant::now(), parse_catalog(&v)));
                    *CATALOG_ERR.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    CATALOG_GEN.fetch_add(1, Ordering::SeqCst);
                }
                Err(e) => {
                    *CATALOG_ERR.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((peer.key.clone(), std::time::Instant::now(), e));
                }
            }
            CATALOG_FETCHING.store(false, Ordering::SeqCst);
            ctx.request_repaint();
        });
    }
    cached.map(|(_, c)| c)
}

/// Fetch the catalog again on next use (a picker's Refresh).
static CATALOG_STALE: AtomicBool = AtomicBool::new(false);

fn refetch_catalog() {
    CATALOG_STALE.store(true, Ordering::SeqCst);
}

/// The host the open Generate tab's pickers list (set each frame by the
/// tab), with its thumbnail cache folder.
static PICKER_HOST: std::sync::Mutex<Option<(Arc<crate::link::Peer>, PathBuf)>> = std::sync::Mutex::new(None);

fn picker_host() -> Option<(Arc<crate::link::Peer>, PathBuf)> {
    PICKER_HOST.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Ask the host for the previews of `files` (LoRAs, or embeddings) missing
/// from its cache folder here. One request at a time per kind.
fn spawn_remote_thumbs(embeddings: bool, files: Vec<String>, ctx: egui::Context) {
    static BUSY: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
    let Some((peer, cache)) = picker_host() else { return };
    let dir = cache.join(if embeddings { "embedding_thumbs" } else { "lora_thumbs" });
    let want: Vec<String> = files
        .into_iter()
        .filter(|f| {
            let stem = if embeddings { embed_stem(f) } else { f.trim_end_matches(".safetensors") };
            !dir.join(format!("{stem}.img")).exists() && !dir.join(format!("{stem}.none")).exists()
        })
        .collect();
    let busy = &BUSY[embeddings as usize];
    if want.is_empty() || busy.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(move || {
        let _ = std::fs::create_dir_all(&dir);
        let body = serde_json::json!({ "kind": if embeddings { "embedding" } else { "lora" }, "files": want });
        if let Ok(mut call) = peer.call("gen.thumbs", body, Vec::new(), &crate::link::temp_dir()) {
            let done = crate::link::finish_call(&mut call, &|| false, &mut |ev| {
                if let crate::link::CallEvent::Blob { name, path } = ev {
                    if plain_model_name(&name) && (name.ends_with(".img") || name.ends_with(".gif")) {
                        let _ = crate::move_file(&path, &dir.join(&name)).or_else(|_| std::fs::remove_file(&path));
                    } else {
                        let _ = std::fs::remove_file(&path);
                    }
                    ctx.request_repaint();
                }
            });
            if let Ok(v) = done {
                for stem in v.get("none").and_then(|n| n.as_array()).into_iter().flatten().filter_map(|s| s.as_str()) {
                    if plain_model_name(stem) {
                        let _ = std::fs::write(dir.join(format!("{stem}.none")), b"");
                    }
                }
            }
        }
        busy.store(false, Ordering::SeqCst);
        ctx.request_repaint();
    });
}

/// LoRA details fetched from the host, by file (`None`: still on the way).
static REMOTE_INFO: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<String, Option<LoraInfo>>>> =
    std::sync::LazyLock::new(Default::default);

/// A host LoRA's details: cached, or fetched in the background (`None`
/// meanwhile).
fn remote_lora_info_cached(file: &str, ctx: &egui::Context) -> Option<LoraInfo> {
    let mut map = REMOTE_INFO.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(v) = map.get(file) {
        return v.clone();
    }
    let (peer, _) = picker_host()?;
    map.insert(file.to_string(), None);
    let file = file.to_string();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let info = peer
            .call("gen.lora_info", serde_json::json!({ "file": file }), Vec::new(), &crate::link::temp_dir())
            .and_then(|mut c| crate::link::finish_call(&mut c, &|| false, &mut |_| {}))
            .map(|v| LoraInfo {
                triggers: serde_json::from_value(v.get("triggers").cloned().unwrap_or_default()).unwrap_or_default(),
                facts: serde_json::from_value(v.get("facts").cloned().unwrap_or_default()).unwrap_or_default(),
            })
            .unwrap_or_else(|e| LoraInfo { triggers: Vec::new(), facts: vec![("Couldn't load".into(), e)] });
        REMOTE_INFO.lock().unwrap_or_else(|e| e.into_inner()).insert(file, Some(info));
        ctx.request_repaint();
    });
    None
}
