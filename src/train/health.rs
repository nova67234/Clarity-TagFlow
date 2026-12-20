//! Live training health & preview quality evaluator.
//!
//! Combines two real quantitative signals while Krea 2 trains:
//! 1. **Loss trajectory** (EMA smoothing, trend, spike/NaN detection, collapse check).
//! 2. **Fixed-seed preview image telemetry** comparing each step's generated
//!    Subject, New Scene, and No-Trigger Control previews against Step 0
//!    (baseline): catches flat/under-learning runs, "crunchy" high-frequency
//!    overtraining artifacts, burnt highlights/saturation, and trigger bleed.

use image::DynamicImage;
use serde::{Deserialize, Serialize};

/// Overall training verdict shown as a clear status badge in the UI.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum HealthGrade {
    /// Early steps or caching — not enough signal yet to judge quality.
    #[default]
    WarmingUp,
    /// Loss is steady/falling, subject is clearly emerging, image stays clean.
    Great,
    /// Healthy early progress, or mild change so far — keep training.
    Learning,
    /// Early signs of overfitting, trigger bleed, or crunchy contrast.
    WatchOverfit,
    /// Loss instability (NaN/spike), blank/collapsed output, or heavy burn.
    NeedsAttention,
}

impl HealthGrade {
    pub fn label(self) -> &'static str {
        match self {
            HealthGrade::WarmingUp => "Warming up",
            HealthGrade::Great => "On track",
            HealthGrade::Learning => "Still learning",
            HealthGrade::WatchOverfit => "Watch — may be overfitting",
            HealthGrade::NeedsAttention => "Needs attention",
        }
    }
}

/// Which validation prompt a generated preview corresponds to.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum PromptRole {
    /// Trigger word in a close/clear subject composition.
    Subject,
    /// Trigger word in a fresh scene to test generalization.
    NewScene,
    /// Prompt WITHOUT the trigger word to catch base-model pollution / bleed.
    Control,
}

impl PromptRole {
    pub fn label(self) -> &'static str {
        match self {
            PromptRole::Subject => "Subject",
            PromptRole::NewScene => "New scene",
            PromptRole::Control => "Control (no trigger)",
        }
    }

    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => PromptRole::Subject,
            1 => PromptRole::NewScene,
            _ => PromptRole::Control,
        }
    }
}

/// Compact per-image metrics computed directly from a preview PNG's RGB pixels.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PreviewMetrics {
    /// Mean luminance (0..1).
    pub mean_luma: f32,
    /// Luminance standard deviation (0..0.5). Too low (< 0.04) = flat/collapsed.
    pub contrast: f32,
    /// Fraction of pixels clipped near pure black or pure white (0..1).
    pub clipped_pct: f32,
    /// Fraction of pixels with extreme HSV saturation & brightness (0..1).
    pub oversat_pct: f32,
    /// Mean normalized Laplacian high-frequency edge energy (0..1).
    pub edge_energy: f32,
    /// Mean absolute RGB difference against the Step 0 baseline of the same
    /// prompt & seed (`None` for Step 0 itself).
    pub delta_vs_baseline: Option<f32>,
}

/// Compact 64×64 RGB thumbnail kept purely for fast Step-N vs Step-0 diffing.
#[derive(Clone)]
pub struct BaselineStamp {
    pub rgb: Vec<u8>,
}

/// Combined health report surfaced to the user in Settings → AI Training.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HealthReport {
    pub grade: HealthGrade,
    /// 0..=100 confidence/quality indicator (None while warming up).
    pub score: Option<u8>,
    /// One-line plain-English summary of what's happening.
    pub summary: String,
    /// Practical next step (e.g. "Keep training" or "Consider stopping & keeping Step 750").
    pub advice: String,
    /// Smoothed current loss (EMA).
    pub ema_loss: Option<f32>,
    /// Percentage change from early steps to recent steps (negative = dropping).
    pub loss_trend_pct: Option<f32>,
    /// Latest Subject preview change vs Step 0 (0..100%).
    pub subject_shift_pct: Option<f32>,
    /// Latest Control (no-trigger) drift vs Step 0 (0..100%).
    pub control_drift_pct: Option<f32>,
    /// Edge energy ratio vs Step 0 (`1.0` = identical crispness, `> 1.65` = crunchy).
    pub crunch_ratio: Option<f32>,
}

/// Compute image quality metrics and a compact 64×64 comparison stamp from a
/// decoded preview image (plus optional Step 0 baseline stamp of the same prompt).
pub fn analyze_preview(img: &DynamicImage, baseline: Option<&BaselineStamp>) -> (PreviewMetrics, BaselineStamp) {
    // Downsample to max 256px for fast (<2 ms) edge & histogram analysis.
    let small = img.thumbnail(256, 256).to_rgb8();
    let (w, h) = small.dimensions();
    let n = (w as usize * h as usize).max(1);

    let mut luma = Vec::with_capacity(n);
    let mut sum_luma = 0.0_f64;
    let mut clipped = 0usize;
    let mut oversat = 0usize;

    for px in small.pixels() {
        let r = px[0] as f32 / 255.0;
        let g = px[1] as f32 / 255.0;
        let b = px[2] as f32 / 255.0;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        luma.push(y);
        sum_luma += y as f64;

        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        if max_c >= 0.992 || max_c <= 0.008 {
            clipped += 1;
        }
        let sat = if max_c > 1e-4 { (max_c - min_c) / max_c } else { 0.0 };
        if sat > 0.90 && max_c > 0.45 {
            oversat += 1;
        }
    }

    let mean_luma = (sum_luma / n as f64) as f32;
    let mut var = 0.0_f64;
    for &y in &luma {
        let d = (y - mean_luma) as f64;
        var += d * d;
    }
    let contrast = (var / n as f64).sqrt() as f32;

    // 4-neighbor discrete Laplacian energy on interior pixels.
    let mut lap_sum = 0.0_f64;
    let mut lap_n = 0usize;
    if w >= 3 && h >= 3 {
        let wu = w as usize;
        for y in 1..(h as usize - 1) {
            let row = y * wu;
            for x in 1..(wu - 1) {
                let c = luma[row + x];
                let lap = (4.0 * c - luma[row + x - 1] - luma[row + x + 1] - luma[row - wu + x] - luma[row + wu + x]).abs();
                lap_sum += lap as f64;
                lap_n += 1;
            }
        }
    }
    let edge_energy = if lap_n > 0 { (lap_sum / lap_n as f64) as f32 } else { 0.0 };

    // 64×64 stamp for fast Step-N vs Step-0 pixel divergence.
    let stamp_img = img.resize_exact(64, 64, image::imageops::FilterType::Triangle).to_rgb8();
    let stamp = BaselineStamp { rgb: stamp_img.into_raw() };

    let delta_vs_baseline = baseline.and_then(|base| {
        if base.rgb.len() != stamp.rgb.len() || base.rgb.is_empty() {
            return None;
        }
        let diff: f64 = stamp
            .rgb
            .iter()
            .zip(base.rgb.iter())
            .map(|(&a, &b)| (a as f64 - b as f64).abs() / 255.0)
            .sum();
        Some((diff / stamp.rgb.len() as f64) as f32)
    });

    let metrics = PreviewMetrics {
        mean_luma,
        contrast,
        clipped_pct: clipped as f32 / n as f32,
        oversat_pct: oversat as f32 / n as f32,
        edge_energy,
        delta_vs_baseline,
    };
    (metrics, stamp)
}

/// Evaluate overall training health from the step/loss history and the latest
/// baseline + live preview metrics.
pub fn evaluate(
    step: u32,
    total_steps: u32,
    losses: &[(u32, f32)],
    subject_base: Option<&PreviewMetrics>,
    subject_latest: Option<&PreviewMetrics>,
    control_latest: Option<&PreviewMetrics>,
) -> HealthReport {
    // 1. Loss statistics.
    let has_nan = losses.iter().any(|(_, l)| !l.is_finite());
    let valid: Vec<(u32, f32)> = losses.iter().copied().filter(|(_, l)| l.is_finite()).collect();

    let mut ema = None;
    for &(_, l) in &valid {
        ema = Some(match ema {
            None => l,
            Some(prev) => 0.90 * prev + 0.10 * l,
        });
    }

    let loss_trend_pct = if valid.len() >= 12 {
        let early_n = (valid.len() / 4).clamp(4, 25);
        let late_n = (valid.len() / 4).clamp(4, 25);
        let early_avg: f32 = valid[..early_n].iter().map(|(_, l)| *l).sum::<f32>() / early_n as f32;
        let late_avg: f32 = valid[valid.len() - late_n..].iter().map(|(_, l)| *l).sum::<f32>() / late_n as f32;
        if early_avg > 1e-5 {
            Some(((late_avg - early_avg) / early_avg) * 100.0)
        } else {
            None
        }
    } else {
        None
    };

    let recent_spike = if let (Some(e), Some(last)) = (ema, valid.last().map(|x| x.1)) {
        e > 1e-4 && last > (e * 2.6).max(1.2)
    } else {
        false
    };

    // 2. Preview visual signals.
    let subject_shift = subject_latest.and_then(|m| m.delta_vs_baseline);
    let control_drift = control_latest.and_then(|m| m.delta_vs_baseline);
    let crunch_ratio = match (subject_base, subject_latest) {
        (Some(b), Some(l)) if b.edge_energy > 0.005 => Some(l.edge_energy / b.edge_energy),
        _ => None,
    };

    let subject_shift_pct = subject_shift.map(|d| d * 100.0);
    let control_drift_pct = control_drift.map(|d| d * 100.0);

    // 3. Hard failure checks first.
    if has_nan || ema.is_some_and(|e| e > 4.0) {
        return HealthReport {
            grade: HealthGrade::NeedsAttention,
            score: Some(12),
            summary: "Loss went unstable (NaN or exploded).".into(),
            advice: "Stop this run, lower the learning rate to 5e-5, and double-check your dataset images.".into(),
            ema_loss: ema,
            loss_trend_pct,
            subject_shift_pct,
            control_drift_pct,
            crunch_ratio,
        };
    }

    if let Some(m) = subject_latest
        && m.contrast < 0.035
    {
        return HealthReport {
            grade: HealthGrade::NeedsAttention,
            score: Some(18),
            summary: "Latest preview looks blank or washed out.".into(),
            advice: "Stop training and keep an earlier checkpoint (or restart with learning rate 5e-5).".into(),
            ema_loss: ema,
            loss_trend_pct,
            subject_shift_pct,
            control_drift_pct,
            crunch_ratio,
        };
    }

    if let Some(m) = subject_latest
        && (m.clipped_pct > 0.35 || m.oversat_pct > 0.32)
    {
        return HealthReport {
            grade: HealthGrade::NeedsAttention,
            score: Some(28),
            summary: "Latest preview looks over-baked (harsh highlights or fried colours).".into(),
            advice: "Stop now and pick an earlier checkpoint from the preview strip — it will look much cleaner.".into(),
            ema_loss: ema,
            loss_trend_pct,
            subject_shift_pct,
            control_drift_pct,
            crunch_ratio,
        };
    }

    if recent_spike && step > 100 {
        return HealthReport {
            grade: HealthGrade::NeedsAttention,
            score: Some(40),
            summary: "Sudden loss spike detected.".into(),
            advice: "Watch the next preview closely; if quality drops, stop and try lr 5e-5.".into(),
            ema_loss: ema,
            loss_trend_pct,
            subject_shift_pct,
            control_drift_pct,
            crunch_ratio,
        };
    }

    // 4. Early warmup.
    if step < 40 && subject_latest.is_none() {
        return HealthReport {
            grade: HealthGrade::WarmingUp,
            score: None,
            summary: "Warming up — Step 0 baseline ready, waiting for first trained preview.".into(),
            advice: "Krea 2 likeness typically starts showing clearly around steps 400–800.".into(),
            ema_loss: ema,
            loss_trend_pct,
            subject_shift_pct,
            control_drift_pct,
            crunch_ratio,
        };
    }

    // 5. Overfitting / crunch / trigger-bleed watch.
    let mut warnings: Vec<&str> = Vec::new();
    if crunch_ratio.is_some_and(|r| r > 1.65) {
        warnings.push("edge crunch is rising");
    }
    if control_drift.is_some_and(|d| d > 0.22) {
        warnings.push("no-trigger control image is drifting (trigger bleed)");
    }
    if subject_latest.is_some_and(|m| m.clipped_pct > 0.22 || m.oversat_pct > 0.20) {
        warnings.push("contrast/saturation is getting strong");
    }
    if ema.is_some_and(|e| e < 0.035) && step >= 450 {
        warnings.push("loss dropped very low (possible memorization)");
    }
    if !warnings.is_empty() {
        return HealthReport {
            grade: HealthGrade::WatchOverfit,
            score: Some(62),
            summary: format!("Starting to look strong — {}.", warnings.join(" and ")),
            advice: "Compare the latest preview with the previous step; if the earlier one looks more natural, stop and keep that checkpoint.".into(),
            ema_loss: ema,
            loss_trend_pct,
            subject_shift_pct,
            control_drift_pct,
            crunch_ratio,
        };
    }

    // 6. Under-learning check (well into run with almost zero shift from Step 0).
    let progress = if total_steps > 0 { step as f32 / total_steps as f32 } else { 0.0 };
    if progress >= 0.35 && subject_shift.is_some_and(|d| d < 0.035) {
        return HealthReport {
            grade: HealthGrade::Learning,
            score: Some(55),
            summary: "Preview is still very close to the Step 0 baseline.".into(),
            advice: "Give it more steps, or double-check that your trigger word appears in your .txt captions.".into(),
            ema_loss: ema,
            loss_trend_pct,
            subject_shift_pct,
            control_drift_pct,
            crunch_ratio,
        };
    }

    // 7. Healthy learning vs turning out great!
    let learned_visibly = subject_shift.is_some_and(|d| d >= 0.06);
    let loss_dropping = loss_trend_pct.is_some_and(|t| t <= -3.0);
    if learned_visibly || (loss_dropping && step >= 150) {
        let mut score: i32 = 82;
        if learned_visibly {
            score += 8;
        }
        if loss_dropping {
            score += 5;
        }
        if control_drift.is_some_and(|d| d < 0.14) {
            score += 3;
        }
        let score = score.clamp(75, 98) as u8;
        let summary = match (subject_shift_pct, loss_trend_pct) {
            (Some(s), Some(t)) => format!("Looking clean — subject shifted {s:.0}% from baseline while loss moved {t:+.0}%."),
            (Some(s), None) => format!("Looking clean — subject preview shifted {s:.0}% from Step 0 with crisp detail."),
            (None, Some(t)) => format!("Loss is trending smoothly ({t:+.0}%) with stable gradients."),
            (None, None) => "Training cleanly with steady loss.".into(),
        };
        return HealthReport {
            grade: HealthGrade::Great,
            score: Some(score),
            summary,
            advice: "Keep going — check each new preview against Step 0 and stop as soon as it nails your target.".into(),
            ema_loss: ema,
            loss_trend_pct,
            subject_shift_pct,
            control_drift_pct,
            crunch_ratio,
        };
    }

    HealthReport {
        grade: HealthGrade::Learning,
        score: Some(72),
        summary: "Training steadily — building up subject details.".into(),
        advice: "Check the next preview snapshot to watch likeness and style lock in.".into(),
        ema_loss: ema,
        loss_trend_pct,
        subject_shift_pct,
        control_drift_pct,
        crunch_ratio,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    fn make_pattern_img(offset: u8, contrast: u8) -> DynamicImage {
        let mut img = RgbImage::new(64, 64);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let v = offset.saturating_add((((x + y) % 8) as u8).saturating_mul(contrast / 8));
            *px = Rgb([v, v.saturating_sub(10), v.saturating_add(5)]);
        }
        DynamicImage::ImageRgb8(img)
    }

    #[test]
    fn healthy_training_rates_great() {
        let base_img = make_pattern_img(80, 96);
        let (base_m, base_stamp) = analyze_preview(&base_img, None);
        let trained_img = make_pattern_img(115, 100);
        let (sub_m, _) = analyze_preview(&trained_img, Some(&base_stamp));
        let ctrl_img = make_pattern_img(84, 96);
        let (ctrl_m, _) = analyze_preview(&ctrl_img, Some(&base_stamp));

        let losses: Vec<(u32, f32)> = (1..=30).map(|i| (i * 20, 0.42 - i as f32 * 0.005)).collect();
        let report = evaluate(600, 1500, &losses, Some(&base_m), Some(&sub_m), Some(&ctrl_m));
        assert_eq!(report.grade, HealthGrade::Great);
        assert!(report.score.unwrap() >= 80);
    }

    #[test]
    fn nan_loss_triggers_needs_attention() {
        let losses = vec![(10, 0.4), (20, f32::NAN)];
        let report = evaluate(20, 1000, &losses, None, None, None);
        assert_eq!(report.grade, HealthGrade::NeedsAttention);
    }

    #[test]
    fn control_bleed_triggers_overfit_watch() {
        let base_img = make_pattern_img(40, 80);
        let (base_m, base_stamp) = analyze_preview(&base_img, None);
        let drifted_ctrl = make_pattern_img(160, 80);
        let (ctrl_m, _) = analyze_preview(&drifted_ctrl, Some(&base_stamp));

        let losses: Vec<(u32, f32)> = (1..=20).map(|i| (i * 25, 0.35 - i as f32 * 0.004)).collect();
        let report = evaluate(750, 1500, &losses, Some(&base_m), Some(&ctrl_m), Some(&ctrl_m));
        assert_eq!(report.grade, HealthGrade::WatchOverfit);
    }

    #[test]
    fn flat_blank_preview_triggers_needs_attention() {
        let blank = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 64, Rgb([128, 128, 128])));
        let (m, _) = analyze_preview(&blank, None);
        let losses = vec![(100, 0.30), (200, 0.28)];
        let report = evaluate(200, 1000, &losses, None, Some(&m), None);
        assert_eq!(report.grade, HealthGrade::NeedsAttention);
    }
}
