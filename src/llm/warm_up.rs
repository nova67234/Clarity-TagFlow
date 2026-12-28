//! Getting the graphics card ready for the chat model ahead of time.
//!
//! The first time a program computes something on the card, the driver has to
//! build the code for it. For a chat model that is about 40 pieces, a few of
//! them several seconds each, and llama.cpp asks for them one after another
//! as the first message needs them: 26-35 s of silence on an RTX 5080. (The
//! driver keeps what it built, by the program's name, until it's updated.)
//!
//! So the app asks for the slow ones itself, all at once and before they're
//! needed: tiny made-up jobs of the same kinds the models use, a few MB in
//! all, that need no model. A piece the driver still has costs next to
//! nothing, and one the model needs meanwhile is waited for, not built twice.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use llama_cpp_sys_2 as sys;

use super::GemmaModel;

/// The card's device, once it has been opened: llama.cpp opens it on first
/// use, which must not happen on two threads at once.
static CARD: Mutex<Option<Card>> = Mutex::new(None);

/// The models the card was got ready for, this run.
static STARTED: Mutex<Vec<GemmaModel>> = Mutex::new(Vec::new());

/// Jobs waiting or running.
static LEFT: AtomicUsize = AtomicUsize::new(0);

/// Free memory a card must have for the jobs: running out inside one would
/// end the app.
const ROOM: usize = 1 << 30;

#[derive(Clone, Copy)]
struct Card(sys::ggml_backend_dev_t);
// SAFETY: a handle to a device llama.cpp keeps for as long as the app runs.
unsafe impl Send for Card {}
unsafe impl Sync for Card {}

/// Open the card the model runs on. The worker does this before llama.cpp's
/// own first use of it, and so waits for one that's being opened here.
pub(super) fn open_card() -> Option<()> {
    card().map(|_| ())
}

fn card() -> Option<Card> {
    #[cfg(target_os = "windows")]
    if !super::vulkan_runtime_present() {
        return None;
    }
    let mut card = CARD.lock().unwrap_or_else(|e| e.into_inner());
    if card.is_none() {
        // SAFETY: plain llama.cpp calls; the backend is only made to have the
        // device opened, and freed again.
        unsafe {
            let mut dev = sys::ggml_backend_dev_by_type(sys::GGML_BACKEND_DEVICE_TYPE_GPU);
            if dev.is_null() {
                dev = sys::ggml_backend_dev_by_type(sys::GGML_BACKEND_DEVICE_TYPE_IGPU);
            }
            if dev.is_null() {
                return None;
            }
            let backend = sys::ggml_backend_dev_init(dev, std::ptr::null());
            if backend.is_null() {
                return None;
            }
            sys::ggml_backend_free(backend);
            *card = Some(Card(dev));
        }
    }
    *card
}

/// The card is still being got ready.
pub(super) fn running() -> bool {
    LEFT.load(Ordering::SeqCst) > 0
}

/// A made-up job that has the driver build one or two of the slow pieces.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Job {
    /// Weights of type `ty`, `k` wide and `m` high, times `n` tokens.
    Mul { ty: sys::ggml_type, k: i64, m: i64, n: i64 },
    /// Attention: heads `size` wide, `n` tokens looking back at `past`.
    Look { size: i64, past: i64, n: i64, masked: bool },
    /// A head's norm and position, as it's used and as it's kept for later.
    Place { size: i64 },
    /// The norm in front of a layer.
    Norm,
}

/// The jobs for `model`, slowest first. The app's models are all Q4_K_M
/// files: Q4_K and Q6_K weights, with an F16 vision projector.
fn jobs(model: GemmaModel) -> Vec<Job> {
    use GemmaModel as M;
    // How wide the attention heads are: Gemma 4 has two kinds of layers.
    let sizes: &[i64] = match model {
        M::E4B | M::D31B => &[512, 256],
        M::G27B | M::Qwen8B | M::Qwen30B | M::DeepSeek32B | M::DeepSeek8B => &[128],
    };
    let mut types = vec![sys::GGML_TYPE_Q6_K, sys::GGML_TYPE_Q4_K, sys::GGML_TYPE_F16];
    if model == M::E4B {
        // Its small per-layer inputs.
        types.extend([sys::GGML_TYPE_BF16, sys::GGML_TYPE_F32]);
    }
    let mut jobs = Vec::new();
    // Many tokens at once, some, and few: the driver has code for each.
    for (n, past) in [(400, 1024), (100, 256), (12, 256), (1, 1024)] {
        for &size in sizes {
            jobs.push(Job::Look { size, past, n, masked: true });
        }
        for &ty in &types {
            match n {
                400 | 100 => jobs.push(Job::Mul { ty, k: 256, m: 10240, n }),
                12 => jobs.push(Job::Mul { ty, k: 256, m: 10240, n: 40 }),
                // A token at a time, as a reply is written.
                _ => {
                    for (k, m) in [(2560, 10240), (10240, 2560), (2560, 512)] {
                        jobs.push(Job::Mul { ty, k, m, n });
                    }
                }
            }
        }
    }
    if model.mmproj_file().is_some() {
        jobs.push(Job::Look { size: 64, past: 1024, n: 1024, masked: false });
    }
    jobs.extend([Job::Place { size: sizes[0] }, Job::Norm]);
    jobs
}

/// Run one job on the card. `false` when the card can't do it, or has no
/// room for it: then the first message that needs that piece waits for it,
/// as it always did.
fn run(card: Card, job: Job) -> bool {
    // SAFETY: a graph of llama.cpp's own, made, computed and freed here.
    unsafe {
        let (mut free, mut total) = (0usize, 0usize);
        sys::ggml_backend_dev_memory(card.0, &mut free, &mut total);
        if free < ROOM {
            return false;
        }
        let ctx = sys::ggml_init(sys::ggml_init_params {
            mem_size: 1 << 20,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: true,
        });
        if ctx.is_null() {
            return false;
        }
        let graph = sys::ggml_new_graph(ctx);
        let out = match job {
            Job::Mul { ty, k, m, n } => {
                let weights = sys::ggml_new_tensor_2d(ctx, ty, k, m);
                sys::ggml_mul_mat(ctx, weights, sys::ggml_new_tensor_2d(ctx, sys::GGML_TYPE_F32, k, n))
            }
            Job::Look { size, past, n, masked } => {
                let q = sys::ggml_new_tensor_3d(ctx, sys::GGML_TYPE_F32, size, n, 4);
                let k = sys::ggml_new_tensor_3d(ctx, sys::GGML_TYPE_F16, size, past, 4);
                let v = sys::ggml_new_tensor_3d(ctx, sys::GGML_TYPE_F16, size, past, 4);
                let mask = if masked {
                    sys::ggml_new_tensor_2d(ctx, sys::GGML_TYPE_F16, past, n)
                } else {
                    std::ptr::null_mut()
                };
                let out = sys::ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0, 0.0, 0.0);
                sys::ggml_flash_attn_ext_set_prec(out, sys::GGML_PREC_F32);
                out
            }
            Job::Place { size } => {
                let (heads, n) = (4, 32);
                let place = || {
                    let x = sys::ggml_new_tensor_3d(ctx, sys::GGML_TYPE_F32, size, heads, n);
                    let scale = sys::ggml_new_tensor_1d(ctx, sys::GGML_TYPE_F32, size);
                    let norm = sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, x, 1e-6), scale);
                    let at = sys::ggml_new_tensor_1d(ctx, sys::GGML_TYPE_I32, n);
                    let none = std::ptr::null_mut();
                    sys::ggml_rope_ext(ctx, norm, at, none, size as i32, 0, 131_072, 1e6, 1.0, 0.0, 1.0, 32.0, 1.0)
                };
                sys::ggml_build_forward_expand(graph, place());
                let placed = place();
                let rows = sys::ggml_view_2d(ctx, placed, size * heads, n, (*placed).nb[2], 0);
                let kept = sys::ggml_new_tensor_2d(ctx, sys::GGML_TYPE_F16, size * heads, 64);
                sys::ggml_set_rows(ctx, kept, rows, sys::ggml_new_tensor_1d(ctx, sys::GGML_TYPE_I64, n))
            }
            Job::Norm => {
                let x = sys::ggml_new_tensor_2d(ctx, sys::GGML_TYPE_F32, 2560, 32);
                let scale = sys::ggml_new_tensor_1d(ctx, sys::GGML_TYPE_F32, 2560);
                sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, sys::ggml_scale(ctx, x, 2.0), 1e-6), scale)
            }
        };
        sys::ggml_build_forward_expand(graph, out);
        let able = (0..sys::ggml_graph_n_nodes(graph))
            .all(|i| sys::ggml_backend_dev_supports_op(card.0, sys::ggml_graph_node(graph, i)));
        let backend = if able { sys::ggml_backend_dev_init(card.0, std::ptr::null()) } else { std::ptr::null_mut() };
        let mut done = false;
        if !backend.is_null() {
            let room = sys::ggml_backend_alloc_ctx_tensors(ctx, backend);
            if !room.is_null() {
                // Zeros: some of it says where in the rest to write.
                sys::ggml_backend_buffer_clear(room, 0);
                done = sys::ggml_backend_graph_compute(backend, graph) == sys::GGML_STATUS_SUCCESS;
                sys::ggml_backend_buffer_free(room);
            }
            sys::ggml_backend_free(backend);
        }
        sys::ggml_free(ctx);
        done
    }
}

/// How many jobs run side by side: enough for the slow ones, with the rest
/// of the processor left to the app and to a model being loaded.
fn side_by_side(cores: usize) -> usize {
    (cores / 2).clamp(1, 10)
}

/// Get the card ready for `model` in the background, once per run of the app.
pub(super) fn start(model: GemmaModel) {
    {
        let mut started = STARTED.lock().unwrap_or_else(|e| e.into_inner());
        if started.contains(&model) {
            return;
        }
        started.push(model);
    }
    let jobs = jobs(model);
    LEFT.fetch_add(jobs.len(), Ordering::SeqCst);
    let threads = side_by_side(std::thread::available_parallelism().map_or(4, |n| n.get()));
    let queue = std::sync::Arc::new(Mutex::new(jobs.into_iter()));
    for i in 0..threads {
        let queue = queue.clone();
        let spawned = std::thread::Builder::new().name(format!("ai-warm-up-{i}")).spawn(move || {
            step_back();
            let card = card();
            loop {
                let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                let Some(job) = next else { return };
                if let Some(card) = card {
                    run(card, job);
                }
                LEFT.fetch_sub(1, Ordering::SeqCst);
            }
        });
        if spawned.is_err() && i == 0 {
            LEFT.store(0, Ordering::SeqCst); // nobody to do them
            return;
        }
    }
}

/// This thread gives way to the others: drawing the app comes first.
fn step_back() {
    #[cfg(target_os = "windows")]
    {
        unsafe extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        const BELOW_NORMAL: i32 = -1;
        // SAFETY: the pseudo-handle of the calling thread is always valid.
        unsafe { SetThreadPriority(GetCurrentThread(), BELOW_NORMAL) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [GemmaModel; 7] = [
        GemmaModel::E4B,
        GemmaModel::G27B,
        GemmaModel::D31B,
        GemmaModel::Qwen8B,
        GemmaModel::Qwen30B,
        GemmaModel::DeepSeek32B,
        GemmaModel::DeepSeek8B,
    ];

    /// Every model gets the pieces its messages need: long and short ones,
    /// and a token at a time — each once, the slow ones first.
    #[test]
    fn every_model_has_its_jobs() {
        for model in ALL {
            let (jobs, name) = (jobs(model), model.label());
            for (i, job) in jobs.iter().enumerate() {
                assert!(!jobs[..i].contains(job), "{name}: {job:?} twice");
            }
            for tokens in [400, 100, 40, 1] {
                for ty in [sys::GGML_TYPE_Q4_K, sys::GGML_TYPE_Q6_K] {
                    assert!(
                        jobs.iter().any(|j| matches!(j, Job::Mul { ty: t, n, .. } if *t == ty && *n == tokens)),
                        "{name}: type {ty}, {tokens} tokens"
                    );
                }
            }
            let sees = jobs.iter().any(|j| matches!(j, Job::Look { masked: false, .. }));
            assert_eq!(sees, model.mmproj_file().is_some(), "{name}");
            assert!(matches!(jobs[0], Job::Look { n: 400, .. }), "{name}");
        }
    }

    #[test]
    fn some_of_the_processor_is_left() {
        for cores in 1..=64 {
            let n = side_by_side(cores);
            assert!((1..=10).contains(&n) && (cores < 2 || n < cores), "{cores} cores: {n}");
        }
    }

    /// The jobs really run on this PC's card (needs one): all of them, for
    /// every model.
    #[test]
    #[ignore]
    fn the_card_does_every_job() {
        let card = card().expect("no graphics card");
        let start = std::time::Instant::now();
        for model in ALL {
            for job in jobs(model) {
                assert!(run(card, job), "{}: {job:?}", model.label());
            }
        }
        println!(">> every job done in {:.1}s", start.elapsed().as_secs_f32());
    }
}
