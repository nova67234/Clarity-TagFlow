//! Krea 2's half of the text box's pill, and the video models', where the
//! other families have Embeddings: Enhance. Krea 2 reads its prompt with a
//! language model (Qwen3-VL), and so do the video models, so there are no
//! textual-inversion embeddings for them — what they want instead is a long,
//! concrete prompt. A click has the chat model (Settings → AI Model) rewrite
//! what's in the text box as one: for Krea 2 with the brief the AI Chat's
//! Krea 2 prompt writer uses (src/krea_prompt.rs), for a video with
//! [`super::video::brief`]; the words arrive in the box as they're written. A click while it writes
//! stops it and puts the old words back; once it's done, a click undoes it
//! (until the prompt is edited).

use super::*;

/// The half, in `rect`.
pub(super) fn half(ui: &mut egui::Ui, rect: egui::Rect, state: &mut GenerateState) {
    take_in(state);

    let video = state.family.is_video();
    let kind = if video { "video" } else { "Krea 2" };
    let idea = state.prompt.trim().to_string();
    let writing = state.enhance.is_some();
    let undo = !writing && state.enhance_undo.is_some();
    let (value, hover): (String, String) = if let Some(job) = &state.enhance {
        let said = if job.wrote() { "Writing…" } else { job.status() };
        (said.to_string(), "Click to stop and keep your own words".to_string())
    } else if undo {
        ("Undo".to_string(), "Put back the prompt you wrote".to_string())
    } else if let Some(why) = &state.enhance_err {
        ("Try again".to_string(), why.clone())
    } else if idea.is_empty() {
        ("Expand prompt".to_string(), format!("Type an idea first: the chat model writes it out as a full {kind} prompt"))
    } else if video {
        (
            "Expand prompt".to_string(),
            "The chat model (Settings → AI Model) rewrites your words as a full video prompt: the scene, how it \
             moves and what the camera does"
                .to_string(),
        )
    } else {
        (
            "Expand prompt".to_string(),
            "The chat model (Settings → AI Model) rewrites your words as a full, detailed Krea 2 prompt".to_string(),
        )
    };

    let id = egui::Id::new("t2i_enhance");
    let resp = ui
        .interact(rect, id, egui::Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(hover);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, format!("Enhance: {value}")));
    if ui.is_rect_visible(rect) {
        let hot = resp.hovered() || resp.has_focus() || writing;
        if hot {
            ui.painter().rect_filled(rect, rect.height() / 2.0, TEXT().gamma_multiply(0.05));
        }
        let left = rect.left() + 14.0;
        let mut job = egui::text::LayoutJob::simple_singleline(value, semibold(13.0), TEXT());
        job.wrap = egui::text::TextWrapping::truncate_at_width((rect.right() - 34.0 - left).max(0.0));
        let (caption, text, caption_h, text_h) = ui.fonts_mut(|f| {
            (
                f.layout_no_wrap("Enhance".to_string(), semibold(10.5), faint()),
                f.layout_job(job),
                f.row_height(&semibold(10.5)),
                f.row_height(&semibold(13.0)),
            )
        });
        let top = rect.center().y - (caption_h + text_h) / 2.0;
        ui.painter().galley(egui::pos2(left, top), caption, faint());
        ui.painter().galley(egui::pos2(left, top + caption_h), text, TEXT());
        let icon = egui::Rect::from_center_size(egui::pos2(rect.right() - 19.0, rect.center().y), egui::vec2(15.0, 15.0));
        egui::Image::new(egui::include_image!("../../../icons/sparkle.svg"))
            .tint(crate::theme::icon_tint(if hot { TEXT() } else { MUTED() }))
            .paint_at(ui, icon);
    }

    if resp.clicked() {
        if writing {
            stop(state);
        } else if undo {
            if let Some((mine, _)) = state.enhance_undo.take() {
                state.prompt = mine;
            }
        } else if !idea.is_empty() {
            start(state, ui.ctx(), idea);
        }
    }
}

/// What the model has written since goes into the text box; when it's done,
/// the old words are kept for Undo.
fn take_in(state: &mut GenerateState) {
    let Some(job) = &mut state.enhance else {
        // An edit after it was done: nothing to undo any more.
        if state.enhance_undo.as_ref().is_some_and(|(_, written)| *written != state.prompt) {
            state.enhance_undo = None;
        }
        return;
    };
    match job.poll() {
        None => {
            let so_far = job.text();
            if !so_far.is_empty() {
                state.prompt = so_far;
            }
        }
        Some(Ok(written)) if !written.is_empty() => {
            state.prompt.clone_from(&written);
            if let Some((_, kept)) = &mut state.enhance_undo {
                *kept = written;
            }
            state.enhance = None;
        }
        Some(done) => {
            stop(state);
            state.enhance_err = Some(done.err().unwrap_or_else(|| "The chat model wrote nothing — try again.".to_string()));
        }
    }
}

/// Have the chat model write `idea` out.
fn start(state: &mut GenerateState, ctx: &egui::Context, idea: String) {
    state.enhance_err = None;
    // Krea 2's prompts run 90 to 200 words; answered straight away (a
    // thought first is most of the wait, for the same prompt).
    let params = crate::llm::GenParams {
        temperature: 0.8,
        max_tokens: 700,
        thinking: crate::llm::ThinkLevel::Off,
        ..Default::default()
    };
    let video = state.family.is_video();
    let kind = if video { "video" } else { "Krea 2" };
    let ask = format!(
        "Write this out as a {kind} prompt. Keep everything it asks for, and add the concrete detail it leaves \
         out:\n\n{idea}"
    );
    let (brief, ack) = if video {
        (super::video::brief(state), super::video::ACK)
    } else {
        let mut brief = crate::krea_prompt::brief(false, false);
        if state.depth_picture.is_some() && state.imported_workflow.is_none() {
            brief.push_str(super::depth::BRIEF);
        }
        (brief, crate::krea_prompt::ACK)
    };
    // The chat model is about to load, and on a graphics card the two share
    // an idle image model has it: that steps aside first.
    crate::llm::image_model_steps_aside(
        crate::generate::amd_takes_turns() && !crate::llm::worker_loaded() && !state.running,
    );
    match crate::llm::ask_once(ctx, brief, ack, ask, params) {
        Ok(job) => {
            state.enhance_undo = Some((state.prompt.clone(), String::new()));
            state.enhance = Some(job);
        }
        Err(why) => {
            crate::llm::image_model_steps_aside(false);
            state.enhance_err = Some(why);
        }
    }
}

/// Stop the writing (dropping the question stops the model) and put the old
/// words back.
fn stop(state: &mut GenerateState) {
    state.enhance = None;
    if let Some((mine, _)) = state.enhance_undo.take() {
        state.prompt = mine;
    }
}
