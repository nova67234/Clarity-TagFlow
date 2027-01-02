//! GPU & VRAM detection + automatic Krea 2 memory planning.
//!
//! Used both locally (Settings → AI Training) and over Link (hosts report their
//! GPU & VRAM in `HostInfo` and LAN discovery replies so a low-VRAM PC can
//! automatically offload training to whichever paired computer has the most VRAM).

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Minimum VRAM (GiB) required to train a Krea 2 (12.9B DiT) LoRA locally via
/// `musubi-tuner` with `--fp8_base --fp8_scaled` and block swapping.
///
/// This is the cut-off for "a 12 GB card", not 12.0 exactly: drivers report a
/// little less than the nominal size (an RTX 4070 says 12282 MiB = 11.99 GiB),
/// so a check against 12.0 turned real 12 GB cards away.
pub const MIN_KREA2_VRAM_GB: f32 = 11.5;

/// Of the memory a GPU built into the processor could take, what is left to
/// the rest of the PC: Windows, this app's own window and everything else
/// live in that same memory.
#[cfg(any(windows, test))]
const SHARED_LEFT_GB: f32 = 6.0;

/// How [`MIN_KREA2_VRAM_GB`] is written for people.
pub const MIN_KREA2_VRAM_LABEL: &str = "12 GB";

/// Compute backend available for PyTorch training on a machine.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum GpuBackend {
    #[default]
    None,
    Cuda,
    Rocm,
}

/// Snapshot of a machine's strongest trainable GPU.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LocalGpu {
    pub name: Option<String>,
    /// For a GPU that shares the PC's memory: what training may take of it
    /// (see [`shared_memory_gb`]).
    pub vram_total_gb: f32,
    pub vram_free_gb: f32,
    pub backend: GpuBackend,
}

impl LocalGpu {
    /// True when this PC has a supported GPU with enough VRAM to train Krea 2
    /// locally without offloading over Link.
    pub fn can_train_krea2(&self) -> bool {
        self.backend != GpuBackend::None && self.vram_total_gb >= MIN_KREA2_VRAM_GB
    }

    /// Whether it's built into the processor, without memory of its own.
    pub fn shares_memory(&self) -> bool {
        self.name.as_deref().is_some_and(shares_memory)
    }

    /// Short human label, e.g. `"RTX 4090 · 24 GB VRAM"` or `"No supported training GPU"`.
    pub fn label(&self) -> String {
        match self.name.as_deref() {
            Some(n) if self.vram_total_gb > 0.1 => {
                format!("{} · {}", short_gpu_name(n), memory_label(Some(n), self.vram_total_gb))
            }
            Some(n) => short_gpu_name(n).to_string(),
            None => "No supported training GPU".to_string(),
        }
    }
}

/// A GPU's memory for people: `16 GB VRAM`, or `18 GB shared memory`.
pub fn memory_label(gpu: Option<&str>, gb: f32) -> String {
    format!("{gb:.0} GB {}", if gpu.is_some_and(shares_memory) { "shared memory" } else { "VRAM" })
}

/// Whether the GPU of this name is one built into the processor that uses the
/// PC's own memory: of those AMD's PyTorch runs on (see `voice::rocm_card`),
/// the Ryzen AI Max and Ryzen AI 300 ones.
pub fn shares_memory(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.contains("radeon") && ["8060s", "8050s", "8040s", "890m", "880m"].iter().any(|m| name.contains(m))
}

/// What training may take on a GPU that shares the PC's memory, from what is
/// set aside for graphics (often only 512 MB, which used to be all that was
/// counted: "0 GB VRAM") and the `ram_gb` Windows has left.
///
/// PyTorch can use the part set aside and 3/8 of the rest: 110457 MB with
/// 96 GB set aside and 32407 MB of RAM, 89977 MB with 64 GB and 65175 MB
/// (ComfyUI's logs from two Radeon 8060S PCs, ComfyUI issue 18769 and
/// SeedVR2's 494).
#[cfg(any(windows, test))]
fn shared_memory_gb(set_aside_gb: f32, ram_gb: f32) -> f32 {
    (set_aside_gb + ram_gb * 0.375 - SHARED_LEFT_GB).max(0.0)
}

/// A GPU's name without its maker's prefix: `NVIDIA GeForce RTX 4090` →
/// `RTX 4090`, `AMD Radeon RX 7900 XTX` → `Radeon RX 7900 XTX`. Every card of
/// a maker starts with the same words, and in the Settings window (a few
/// hundred points wide) they pushed the part that tells cards apart, and the
/// VRAM after it, off the end of the line.
pub fn short_gpu_name(name: &str) -> &str {
    let name = name.trim();
    ["NVIDIA GeForce ", "NVIDIA ", "AMD "]
        .iter()
        .find_map(|maker| name.strip_prefix(maker).map(str::trim).filter(|rest| !rest.is_empty()))
        .unwrap_or(name)
}

/// Precision strategy selected automatically for Krea 2 RAW training.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PrecisionMode {
    /// Full bf16 base weights (40 GB+ GPUs — fastest & zero quantization noise).
    Bf16,
    /// Dynamic scaled FP8 (`--fp8_base --fp8_scaled`, 12–39 GB GPUs).
    Fp8Scaled,
}

/// How live sample previews are generated during training.
///
/// Per `kohya-ss/musubi-tuner`'s Krea 2 docs, `--turbo_dit` cannot be combined
/// with `--blocks_to_swap` (Turbo swaps base weights in-place). When block swap
/// is 0 (24 GB+ VRAM) and the full Turbo weights are installed, previews run
/// on Turbo itself. Everywhere else they run through the Turbo LoRA
/// (`--turbo_lora`: the raw→turbo difference applied on top of RAW only while
/// a preview is drawn), which block swap doesn't mind. Either way a preview is
/// 8 steps without CFG — what Generate will draw with the finished LoRA.
/// Without any Turbo file, previews fall back to the RAW model with CFG 5.5:
/// 24 steps, each one two passes, so about six times the work.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SamplePreviewMode {
    /// `--turbo_dit` + `--turbo_dit_cache` (40 GB+ VRAM, instant Turbo preview).
    TurboCached,
    /// `--turbo_dit` streaming from disk (24–39 GB VRAM, true Turbo preview).
    TurboStreaming,
    /// `--turbo_lora` on top of RAW (any VRAM, works with `--blocks_to_swap`).
    TurboLora,
    /// Sample directly on RAW DiT (CFG 5.5, 24 steps) — safe with `--blocks_to_swap`.
    RawCfg,
}

impl SamplePreviewMode {
    /// Whether previews are drawn the Turbo way (8 steps, no CFG).
    pub fn is_turbo(self) -> bool {
        self != SamplePreviewMode::RawCfg
    }

    /// What the previews are drawn with, for the tab.
    pub fn label(self) -> &'static str {
        match self {
            SamplePreviewMode::TurboCached | SamplePreviewMode::TurboStreaming => "Turbo previews",
            SamplePreviewMode::TurboLora => "Turbo previews (LoRA)",
            SamplePreviewMode::RawCfg => "RAW previews (slow)",
        }
    }
}

/// Which Turbo files are installed, and whether the job wants Turbo previews.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct TurboAssets {
    /// The full Turbo model (`krea2_turbo_bf16.safetensors`, 26 GB).
    pub dit: bool,
    /// The raw→turbo LoRA, in the trainer's own format.
    pub lora: bool,
}

impl TurboAssets {
    /// Neither: previews on the RAW model.
    pub const NONE: TurboAssets = TurboAssets { dit: false, lora: false };
}

/// Automatic memory/speed plan derived from the target GPU's VRAM.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct VramPlan {
    pub precision: PrecisionMode,
    pub blocks_to_swap: u8,
    /// Stream the swapped blocks to the card without copying each one back
    /// (`--block_swap_h2d_only`): they never change while a LoRA is trained.
    /// The trainer has it for NVIDIA cards only.
    pub stream_swap: bool,
    pub gradient_checkpointing: bool,
    pub cpu_offload_checkpointing: bool,
    pub preview_mode: SamplePreviewMode,
    pub te_cache_batch_size: u8,
    pub tier_label: &'static str,
}

/// A training plan for Z-Image (a 6-billion-parameter model, 12 GB in bf16 —
/// less than half of Krea 2). Previews run on the base model itself, with CFG.
///
/// These tiers follow the trainer's memory notes for Z-Image; unlike the
/// Krea 2 ones they have not been measured on real cards, so each leans
/// toward the slower, safer setting.
pub fn plan_for_zimage_vram(vram_gb: f32) -> VramPlan {
    let (precision, blocks_to_swap, cpu_offload_checkpointing, te_cache_batch_size, tier_label) = if vram_gb >= 23.0 {
        (PrecisionMode::Bf16, 0, false, 8, "24 GB class (BF16 · no block swap)")
    } else if vram_gb >= 15.5 {
        (PrecisionMode::Fp8Scaled, 0, false, 4, "16 GB class (FP8 scaled · no block swap)")
    } else {
        (PrecisionMode::Fp8Scaled, 12, true, 2, "12 GB class (FP8 scaled · 12-block swap)")
    };
    VramPlan {
        precision,
        blocks_to_swap,
        // (Not tried with this model on a real card yet.)
        stream_swap: false,
        gradient_checkpointing: true,
        cpu_offload_checkpointing,
        preview_mode: SamplePreviewMode::RawCfg,
        te_cache_batch_size,
        tier_label,
    }
}

/// Choose the highest-quality, OOM-safe Krea 2 training plan for `vram_gb`.
///
/// Streamed block swap keeps two buffers on the card for the blocks passing
/// through, so with it two blocks more are swapped: the same number is on the
/// card at any moment either way. Measured on a 16 GB RTX 5080 Laptop at 1024
/// px, rank 32: 11.0 s a step instead of 11.3, the same losses, and the same
/// memory (14.5 GB training, 15.4 while a 1024 px preview is drawn). Swapping
/// 24 gave no more room there. The 12 GB plan hasn't been tried with it.
pub fn plan_for_vram(vram_gb: f32, backend: GpuBackend, turbo: TurboAssets) -> VramPlan {
    let stream_swap = backend == GpuBackend::Cuda;
    // With block swap only the LoRA can stand in for Turbo.
    let swapped_preview = if turbo.lora { SamplePreviewMode::TurboLora } else { SamplePreviewMode::RawCfg };
    if vram_gb >= 40.0 {
        VramPlan {
            precision: PrecisionMode::Bf16,
            blocks_to_swap: 0,
            stream_swap: false,
            gradient_checkpointing: true,
            cpu_offload_checkpointing: false,
            preview_mode: if turbo.dit { SamplePreviewMode::TurboCached } else { swapped_preview },
            te_cache_batch_size: 4,
            tier_label: "High VRAM (BF16 · no offload)",
        }
    } else if vram_gb >= 23.0 {
        VramPlan {
            precision: PrecisionMode::Fp8Scaled,
            blocks_to_swap: 0,
            stream_swap: false,
            gradient_checkpointing: true,
            cpu_offload_checkpointing: false,
            preview_mode: if turbo.dit { SamplePreviewMode::TurboStreaming } else { swapped_preview },
            te_cache_batch_size: 2,
            tier_label: "24 GB class (FP8 scaled · no block swap)",
        }
    } else if vram_gb >= 15.5 {
        VramPlan {
            precision: PrecisionMode::Fp8Scaled,
            // 18, not 10: with 10 the model alone held 13 GB, decoding a
            // live preview took the card to its last megabyte, and the app's
            // own window (drawn by the same GPU) crashed in the graphics
            // driver — taking the training run with it.
            blocks_to_swap: if stream_swap { 20 } else { 18 },
            stream_swap,
            gradient_checkpointing: true,
            cpu_offload_checkpointing: false,
            preview_mode: swapped_preview,
            te_cache_batch_size: 1,
            tier_label: if stream_swap {
                "16 GB class (FP8 scaled · 20-block CPU swap)"
            } else {
                "16 GB class (FP8 scaled · 18-block CPU swap)"
            },
        }
    } else {
        VramPlan {
            precision: PrecisionMode::Fp8Scaled,
            blocks_to_swap: 22,
            stream_swap: false,
            gradient_checkpointing: true,
            cpu_offload_checkpointing: true,
            preview_mode: swapped_preview,
            te_cache_batch_size: 1,
            tier_label: "12 GB class (FP8 scaled · 22-block CPU swap + CPU grad ckpt)",
        }
    }
}

/// Cached local GPU snapshot (refreshed at most every 15 s, or immediately on
/// `detect_local_gpu_fresh`).
static CACHE: OnceLock<Mutex<Option<(Instant, LocalGpu)>>> = OnceLock::new();

/// Return the cached local GPU reading, refreshing synchronously only if no
/// reading exists yet or it is older than 15 seconds. Call off the UI thread
/// whenever possible; [`cached_local_gpu`] never blocks.
pub fn detect_local_gpu() -> LocalGpu {
    let lock = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = lock.lock()
        && let Some((at, gpu)) = guard.as_ref()
        && at.elapsed() < Duration::from_secs(15)
    {
        return gpu.clone();
    }
    detect_local_gpu_fresh()
}

/// Return the last known local GPU reading without ever blocking the caller
/// (the UI thread and Link's announcements use this). A reading that is
/// missing or older than 15 seconds is refreshed on a background thread, so
/// free VRAM doesn't stay at whatever it was when the app started.
pub fn cached_local_gpu() -> LocalGpu {
    let lock = CACHE.get_or_init(|| Mutex::new(None));
    let known = lock.lock().ok().and_then(|guard| guard.clone());
    if known.as_ref().is_none_or(|(at, _)| at.elapsed() >= Duration::from_secs(15)) {
        static PROBING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !PROBING.swap(true, std::sync::atomic::Ordering::SeqCst) {
            let started = std::thread::Builder::new().name("gpu-probe".into()).spawn(move || {
                let _ = detect_local_gpu_fresh();
                PROBING.store(false, std::sync::atomic::Ordering::SeqCst);
            });
            if started.is_err() {
                PROBING.store(false, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }
    known.map(|(_, gpu)| gpu).unwrap_or_default()
}

/// Whether a local GPU reading has been taken yet. Until it has,
/// [`cached_local_gpu`] answers with an empty one (no GPU, 0 GB).
pub fn local_gpu_probed() -> bool {
    CACHE.get().is_some_and(|lock| lock.lock().is_ok_and(|guard| guard.is_some()))
}

/// Probe local GPUs right now and update the shared cache.
pub fn detect_local_gpu_fresh() -> LocalGpu {
    let gpu = probe_local_gpu_impl();
    let lock = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        *guard = Some((Instant::now(), gpu.clone()));
    }
    gpu
}

fn probe_local_gpu_impl() -> LocalGpu {
    // macOS has no CUDA / ROCm support for musubi-tuner Krea 2 training.
    #[cfg(target_os = "macos")]
    {
        LocalGpu::default()
    }
    #[cfg(not(target_os = "macos"))]
    {
        if let Some(nv) = probe_nvidia() {
            return nv;
        }
        if let Some(amd) = probe_amd() {
            return amd;
        }
        LocalGpu::default()
    }
}

/// Query all NVIDIA GPUs via `nvidia-smi` and return the one with the most VRAM.
#[cfg(not(target_os = "macos"))]
fn probe_nvidia() -> Option<LocalGpu> {
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]);
    crate::pixal3d::hide_window(&mut cmd);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    parse_nvidia_smi_csv(&text)
}

/// Parse `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits`
/// output, returning the GPU with the largest total VRAM.
pub(crate) fn parse_nvidia_smi_csv(text: &str) -> Option<LocalGpu> {
    let mut best: Option<LocalGpu> = None;
    for line in text.lines() {
        let mut parts = line.split(',').map(|s| s.trim());
        let Some(name) = parts.next().filter(|s| !s.is_empty()) else { continue };
        let Some(total_mib) = parts.next().and_then(|s| s.parse::<f32>().ok()) else { continue };
        let free_mib = parts.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(total_mib * 0.85);
        let cand = LocalGpu {
            name: Some(name.to_string()),
            vram_total_gb: total_mib / 1024.0,
            vram_free_gb: free_mib / 1024.0,
            backend: GpuBackend::Cuda,
        };
        if best.as_ref().is_none_or(|b| cand.vram_total_gb > b.vram_total_gb) {
            best = Some(cand);
        }
    }
    best
}

/// Detect a supported AMD ROCm GPU and its VRAM (Linux sysfs / Windows 64-bit
/// display adapter registry key).
#[cfg(not(target_os = "macos"))]
fn probe_amd() -> Option<LocalGpu> {
    #[cfg(target_os = "linux")]
    {
        let mut best: Option<LocalGpu> = None;
        for entry in std::fs::read_dir("/sys/class/drm").into_iter().flatten().flatten() {
            let dev = entry.path().join("device");
            let vendor = std::fs::read_to_string(dev.join("vendor")).ok().unwrap_or_default();
            if vendor.trim() != "0x1002" {
                continue;
            }
            let total_bytes: u64 = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            if total_bytes == 0 {
                continue;
            }
            let used_bytes: u64 = std::fs::read_to_string(dev.join("mem_info_vram_used"))
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            let total_gb = total_bytes as f32 / (1024.0 * 1024.0 * 1024.0);
            let free_gb = total_bytes.saturating_sub(used_bytes) as f32 / (1024.0 * 1024.0 * 1024.0);
            let name = crate::voice::rocm_card().unwrap_or_else(|| "AMD Radeon GPU".to_string());
            let cand = LocalGpu {
                name: Some(name),
                vram_total_gb: total_gb,
                vram_free_gb: free_gb,
                backend: GpuBackend::Rocm,
            };
            if best.as_ref().is_none_or(|b| cand.vram_total_gb > b.vram_total_gb) {
                best = Some(cand);
            }
        }
        best
    }
    #[cfg(windows)]
    {
        let card = crate::voice::rocm_card()?;
        // WMI AdapterRAM is uint32 (caps at 4 GB); query the 64-bit registry
        // qwMemorySize value for true 16/24/32 GB VRAM on Radeon cards. (Some
        // drivers write it as eight bytes instead of a number.)
        let mut cmd = std::process::Command::new("powershell");
        cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-ItemProperty -Path 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | ForEach-Object { $m = $_.'HardwareInformation.qwMemorySize'; if ($m -is [byte[]]) { $m = [BitConverter]::ToUInt64($m, 0) }; [string]$_.DriverDesc + '|' + $m }",
        ]);
        crate::pixal3d::hide_window(&mut cmd);
        // (Its output whatever the exit code, which a key it may not read sets.)
        let listed = cmd.output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
        const GB: f32 = 1024.0 * 1024.0 * 1024.0;
        let own_gb = listed_memory(&listed, &card) as f32 / GB;
        let (total_gb, free_gb) = if shares_memory(&card) {
            let mut memory = sysinfo::System::new();
            memory.refresh_memory();
            let total_gb = shared_memory_gb(own_gb, memory.total_memory() as f32 / GB);
            (total_gb, total_gb.min(own_gb + memory.available_memory() as f32 / GB))
        } else {
            (own_gb, own_gb * 0.85)
        };
        Some(LocalGpu { name: Some(card), vram_total_gb: total_gb, vram_free_gb: free_gb, backend: GpuBackend::Rocm })
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

/// The memory of `card` in bytes, of the display adapters the registry lists
/// (`name|bytes` a line; 0 when it isn't there). Adapters no longer in the PC
/// stay listed: a graphics card under another name still counts, as before,
/// but never for a GPU that has no memory of its own.
#[cfg(any(windows, test))]
fn listed_memory(listed: &str, card: &str) -> u64 {
    let most = |own: bool| {
        listed
            .lines()
            .filter_map(|line| line.rsplit_once('|'))
            .filter(|(name, _)| !own || name.trim().eq_ignore_ascii_case(card.trim()))
            .filter_map(|(_, bytes)| bytes.trim().parse::<u64>().ok())
            .max()
    };
    most(true).or_else(|| most(false).filter(|_| !shares_memory(card))).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RADEON_8060S: &str = "AMD Radeon(TM) 8060S Graphics";

    /// A Radeon 8060S has only what's set aside for it in the registry: it
    /// was "0 GB VRAM" and couldn't train, with 64 GB in the PC.
    #[test]
    fn a_gpu_in_the_processor_counts_the_memory_it_shares() {
        // What PyTorch itself said on two such PCs, in MB.
        for (set_aside, ram, pytorch) in [(98304.0, 32407.0, 110457.0), (65536.0, 65175.0, 89977.0)] {
            let gb = shared_memory_gb(set_aside / 1024.0, ram / 1024.0) + SHARED_LEFT_GB;
            assert!((gb * 1024.0 - pytorch).abs() < 2.0, "{gb}");
        }
        let gpu = |set_aside: f32, ram: f32| LocalGpu {
            name: Some(RADEON_8060S.into()),
            vram_total_gb: shared_memory_gb(set_aside, ram),
            backend: GpuBackend::Rocm,
            ..Default::default()
        };
        // 64 GB with the smallest part set aside, or none found.
        for set_aside in [0.0, 0.5] {
            let small = gpu(set_aside, 63.4);
            assert!(small.can_train_krea2() && small.shares_memory());
            assert_eq!(small.label(), "Radeon(TM) 8060S Graphics · 18 GB shared memory");
            // (The plan with room to spare: 15.4 GB at its most.)
            let plan = plan_for_vram(small.vram_total_gb, small.backend, TurboAssets::NONE);
            assert_eq!((plan.blocks_to_swap, plan.stream_swap), (18, false));
        }
        // With more set aside, or 128 GB, nothing has to be swapped.
        for (set_aside, ram) in [(32.0, 31.4), (0.5, 127.0)] {
            assert_eq!(plan_for_vram(gpu(set_aside, ram).vram_total_gb, GpuBackend::Rocm, TurboAssets::NONE).blocks_to_swap, 0);
        }
        // A 32 GB laptop has too little for two.
        assert!(!gpu(0.5, 31.4).can_train_krea2());
        for name in ["AMD Radeon RX 7900 XTX", "NVIDIA GeForce RTX 5080 Laptop GPU", "Intel(R) Arc(TM) 140T GPU (16GB)"] {
            assert!(!shares_memory(name), "{name}");
        }
    }

    #[test]
    fn a_cards_memory_is_read_from_its_own_entry() {
        let listed = "AMD Radeon(TM) 8060S Graphics|536870912\r\nNVIDIA GeForce RTX 4090|25757220864\r\nParsec Display|\r\n";
        assert_eq!(listed_memory(listed, RADEON_8060S), 536870912);
        // Not listed: never the memory of a card that was taken out.
        assert_eq!(listed_memory("NVIDIA GeForce RTX 4090|25757220864", RADEON_8060S), 0);
        assert_eq!(listed_memory("AMD Radeon(TM) 8060S Graphics|\r\n", RADEON_8060S), 0);
        let card = "AMD Radeon RX 7900 XTX";
        assert_eq!(listed_memory("AMD Radeon RX 7900 XTX|25753026560\nAMD Radeon RX 7900 XTX|1", card), 25753026560);
        assert_eq!(listed_memory("AMD Radeon RX 7900 Series|25753026560", card), 25753026560);
        assert_eq!(listed_memory("", card), 0);
    }

    #[test]
    fn nvidia_csv_picks_largest_vram_gpu() {
        let csv = "\
NVIDIA GeForce RTX 3060, 12288, 11000
NVIDIA GeForce RTX 5090, 32768, 30720
";
        let gpu = parse_nvidia_smi_csv(csv).unwrap();
        assert_eq!(gpu.name.as_deref(), Some("NVIDIA GeForce RTX 5090"));
        assert!((gpu.vram_total_gb - 32.0).abs() < 0.01);
        assert!((gpu.vram_free_gb - 30.0).abs() < 0.01);
        assert_eq!(gpu.backend, GpuBackend::Cuda);
        assert!(gpu.can_train_krea2());
    }

    #[test]
    fn gpu_labels_drop_the_makers_prefix() {
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 4090"), "RTX 4090");
        assert_eq!(short_gpu_name(" NVIDIA RTX A6000 "), "RTX A6000");
        assert_eq!(short_gpu_name("AMD Radeon RX 7900 XTX"), "Radeon RX 7900 XTX");
        assert_eq!(short_gpu_name("Intel Arc A770"), "Intel Arc A770");
        // A name that is only the prefix stays as it is.
        assert_eq!(short_gpu_name("NVIDIA"), "NVIDIA");
        assert_eq!(short_gpu_name("AMD "), "AMD");
        let gpu = parse_nvidia_smi_csv("NVIDIA GeForce RTX 4070, 12282, 11500\n").unwrap();
        assert_eq!(gpu.label(), "RTX 4070 · 12 GB VRAM");
        assert_eq!(LocalGpu::default().label(), "No supported training GPU");
    }

    #[test]
    fn low_vram_gpu_flags_cannot_train_locally() {
        let gpu = parse_nvidia_smi_csv("NVIDIA GeForce RTX 4060, 8192, 7200\n").unwrap();
        assert!(!gpu.can_train_krea2());
    }

    #[test]
    fn a_12_gb_card_that_reports_a_little_under_12_can_train() {
        // What an RTX 4070 answers: 12282 MiB, which is 11.99 GiB.
        let gpu = parse_nvidia_smi_csv("NVIDIA GeForce RTX 4070, 12282, 11500\n").unwrap();
        assert!(gpu.vram_total_gb < 12.0);
        assert!(gpu.can_train_krea2());
        // The plan for it is the 12 GB one, not a smaller card's.
        assert_eq!(plan_for_vram(gpu.vram_total_gb, GpuBackend::Cuda, TurboAssets::NONE).blocks_to_swap, 22);
        // A 10 GB card still can't.
        let small = parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080, 10240, 9800\n").unwrap();
        assert!(!small.can_train_krea2());
    }

    #[test]
    fn vram_planner_picks_safe_tiers_and_turbo_only_without_block_swap() {
        let dit = TurboAssets { dit: true, lora: false };
        let p48 = plan_for_vram(48.0, GpuBackend::Cuda, dit);
        assert_eq!(p48.precision, PrecisionMode::Bf16);
        assert_eq!(p48.blocks_to_swap, 0);
        assert_eq!(p48.preview_mode, SamplePreviewMode::TurboCached);

        let p24 = plan_for_vram(24.0, GpuBackend::Cuda, dit);
        assert_eq!(p24.precision, PrecisionMode::Fp8Scaled);
        assert_eq!(p24.blocks_to_swap, 0);
        assert_eq!(p24.preview_mode, SamplePreviewMode::TurboStreaming);

        let p16 = plan_for_vram(16.0, GpuBackend::Cuda, dit);
        assert_eq!(p16.precision, PrecisionMode::Fp8Scaled);
        assert_eq!(p16.blocks_to_swap, 20);
        // Turbo DiT is incompatible with --blocks_to_swap in musubi-tuner.
        assert_eq!(p16.preview_mode, SamplePreviewMode::RawCfg);

        let p12 = plan_for_vram(12.0, GpuBackend::Cuda, dit);
        assert_eq!(p12.blocks_to_swap, 22);
        assert!(p12.cpu_offload_checkpointing);
        assert_eq!(p12.preview_mode, SamplePreviewMode::RawCfg);
    }

    #[test]
    fn a_16_gb_nvidia_card_streams_its_swapped_blocks() {
        let plan = |vram, backend| plan_for_vram(vram, backend, TurboAssets::NONE);
        let (nvidia, amd) = (plan(16.0, GpuBackend::Cuda), plan(16.0, GpuBackend::Rocm));
        assert_eq!((nvidia.blocks_to_swap, nvidia.stream_swap), (20, true));
        assert_eq!((amd.blocks_to_swap, amd.stream_swap), (18, false));
        for p in [nvidia, amd] {
            assert!(p.tier_label.contains(&format!("{}-block", p.blocks_to_swap)), "{}", p.tier_label);
        }
        // The trainer refuses to stream without it.
        assert!(nvidia.gradient_checkpointing);
        for vram in [12.0, 24.0, 48.0] {
            assert!(!plan(vram, GpuBackend::Cuda).stream_swap, "{vram} GB");
        }
    }

    #[test]
    fn the_turbo_lora_gives_every_tier_turbo_previews() {
        let lora = TurboAssets { dit: false, lora: true };
        for vram in [12.0, 16.0, 24.0, 48.0] {
            let plan = plan_for_vram(vram, GpuBackend::Cuda, lora);
            assert_eq!(plan.preview_mode, SamplePreviewMode::TurboLora, "{vram} GB");
            assert!(plan.preview_mode.is_turbo());
        }
        // The full Turbo model wins where it can be used: without block swap.
        let both = TurboAssets { dit: true, lora: true };
        assert_eq!(plan_for_vram(24.0, GpuBackend::Cuda, both).preview_mode, SamplePreviewMode::TurboStreaming);
        assert_eq!(plan_for_vram(16.0, GpuBackend::Cuda, both).preview_mode, SamplePreviewMode::TurboLora);
        // And with neither file, no tier claims Turbo previews.
        for vram in [12.0, 16.0, 24.0, 48.0] {
            let plan = plan_for_vram(vram, GpuBackend::Cuda, TurboAssets::NONE);
            assert_eq!(plan.preview_mode, SamplePreviewMode::RawCfg, "{vram} GB");
            assert!(!plan.tier_label.contains("Turbo"), "{}", plan.tier_label);
        }
    }
}
