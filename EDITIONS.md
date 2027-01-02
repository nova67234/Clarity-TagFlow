# 🦀 Clarity TagFlow (Rust Edition) vs ☕ terminus2 (Java Edition)

**Clarity TagFlow** is a ground-up **Rust** rewrite of the original **terminus2** Java app — the same image-tagging workflow you know, rebuilt as a fast, native desktop application with a stack of new AI features on top. 🚀

---

## ⚡ Why the Rust Edition?

- 🏎️ **Native speed** — compiled to a single native binary; no JVM, no warm-up.
- 🪶 **Lean & light** — lower memory use and a fast, instant startup.
- 📦 **One file, zero setup** — ships as a standalone executable; no Java runtime to install.
- 🎨 **Modern UI** — six themes including frosted **Glass**, **Liquid Glass**, animated **Space**, and **Aurora**.
- 🧩 **Built-in AI** — ONNX models run in-process; one click downloads everything (no Hugging Face login needed).

---

## 📊 Feature Comparison

| Feature | ☕ Java (terminus2) | 🦀 Rust (Clarity TagFlow) |
|---|:---:|:---:|
| 🏷️ AI auto-tagging (PixAI · JoyTag · WD14 family) | ✅ | ✅ |
| 🖼️ Image viewer — zoom / pan / crop / copy | ✅ | ✅ |
| ⭐ Favorites & tag editing | ✅ | ✅ |
| ⬇️ Gelbooru downloader (tags + blacklist) | ✅ | ✅ *(plus Pexels, Pixabay, Safebooru, Danbooru and Wallhaven)* |
| 🔎 Civitai resource-info panel | ✅ | ✅ *(improved — parses model data more reliably than the Java version)* |
| 📝 Stable Diffusion metadata reader | ✅ | ✅ |
| 🔐 Encrypted credentials (DPAPI at rest) | — | ✅ |
| 🧹 Deep Scan — corrupt-image & duplicate finder | — | ✅ |
| 🎞️ Video to images — every frame saved as JPG or PNG | — | ✅ *(Settings → Advanced settings)* |
| 🔎 Find similar images — the folder's closest matches to the one on show | — | ✅ *(Settings → Advanced settings)* |
| ℹ️ How an image was made — its prompt and settings over the picture, with a Remake button | — | ✅ *(Settings → Advanced settings, in Text to Image)* |
| 🖌️ **Background removal** (BiRefNet, 1-click cutouts) | ❌ | ✅ |
| 🧊 **Pixal3D** — image → 3D model generation | ❌ | ✅ |
| 🪟 **Spatial Scene** — Apple-style depth parallax | ❌ | ✅ |
| 🎥 **Interactive 3D viewer** (orbit / zoom / PBR) | ❌ | ✅ |
| 🎬 In-app video playback (VLC) + thumbnails | ✅ | ✅ |
| 🧪 Extended formats — AVIF · HEIC · RAW (DNG/ARW/CR2/NEF) · HDR | — | ✅ |
| 🌈 Color-emoji & CJK / symbol font rendering | — | ✅ |
| 🎨 Themes (Dark · Light · Glass · Liquid Glass · Space · Aurora) | — | ✅ |
| 🤖 **LLM captioning** | ✅ | ✅ *(ask the AI chat, or do a whole training folder in AI Training; built into the Windows download)* |
| 💬 **AI chat** — Gemma, Qwen and DeepSeek on your own PC, with a work assistant, role play, memory and voice | — | ✅ *(built into the Windows download; through Link on Linux and Mac)* |
| 🔗 **Link** — use another PC's AI models and graphics card, and send files between the two | — | ✅ *(Settings → Link)* |
| 📡 FTP / FTPS — browse and tag images on a remote server | — | ✅ *(Settings → FTP / FTPS)* |
| 🪄 **Image generation** (Flux · Z-Image Turbo + LoRA) | ✅ | ✅ *(plus Krea 2, SDXL and Anima; self-installing ComfyUI backend)* |
| 🧍 **Depth control** — Krea 2 follows a picture's pose, shapes and camera angle | — | ✅ *(Depth bar in Text to Image)* |
| 🎬 **Video generation** (LTX · Wan · MiniMax H3) | — | ✅ *(same backend)* |
| 🏋️ **LoRA training** (Krea 2 · Z-Image experimental) — live previews, checkpoints, continue a run, Link hand-off | — | ✅ *(Settings → AI Training)* |
| 🎭 **Role play, Advanced mode** — the character changes app settings when asked, writes Krea 2 prompts once you turn that on, and can look after your regular memories if you let it | — | ✅ *(AI Settings → Role play)* |

> ✅ available · ❌ not present · — not applicable / N-A

---

## 🖥️ Requirements

- 🪟 **Windows** has every feature. 🐧 **Linux** has most of them: the built-in AI chat and video playback are missing, and the chat works there through Link.
- 🪄 **Image and video generation** needs an **NVIDIA** card, or on Windows a recent **AMD Radeon** (RX 7000 / 9000 series and the newest built-in ones).
- 🟢 **No extra runtime to install** — the Windows download bundles the Microsoft Visual C++ runtime DLLs right alongside the app, so there's nothing to install: unzip and run.
- 🧊 **Pixal3D** (image → 3D) needs an **NVIDIA GPU**. Its *Setup Requirements* button downloads everything else automatically, with **no Hugging Face login required** and nothing to compile.
- 🍎 **macOS** builds run the core app. Images, videos, 3D models, LoRA training and the AI chat work through Link, on a PC that has the card for it.

---

*Same workflow. Native speed. More AI.* 🦀✨
