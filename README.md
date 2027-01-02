# 🖼️ Clarity TagFlow

**A fast, native image viewer, tagger, and AI toolbox for your image library — built in Rust.**

Browse and tag thousands of images, auto-tag them with built-in AI models, chat with an AI that runs on your own PC, make new images and videos, turn photos into 3D models, train your own LoRAs, and more — all in one app, no Python environment or command line required.

[![Latest release](https://img.shields.io/github/v/release/nova67234/Clarity-TagFlow?include_prereleases&label=download)](https://github.com/nova67234/Clarity-TagFlow/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20macOS%20%7C%20Linux-blue)

![Clarity TagFlow: the image viewer with its tags and details](docs/showcase/01-clarity-tagflow.webp)

---

## 📸 See it in action

Click a picture to see it bigger.

<table>
<tr>
<td width="50%"><a href="docs/showcase/02-auto-tagging.webp"><img src="docs/showcase/02-auto-tagging.webp" alt="AI tags for a picture in the Tag Manager"></a></td>
<td width="50%"><a href="docs/showcase/03-gallery.webp"><img src="docs/showcase/03-gallery.webp" alt="The gallery"></a></td>
</tr>
<tr>
<td width="50%"><a href="docs/showcase/04-similar-images.webp"><img src="docs/showcase/04-similar-images.webp" alt="Finding similar images"></a></td>
<td width="50%"><a href="docs/showcase/05-text-to-image.webp"><img src="docs/showcase/05-text-to-image.webp" alt="Making a picture from a prompt"></a></td>
</tr>
<tr>
<td width="50%"><a href="docs/showcase/06-how-it-was-made.webp"><img src="docs/showcase/06-how-it-was-made.webp" alt="The card that shows how an image was made"></a></td>
<td width="50%"><a href="docs/showcase/07-ai-chat.webp"><img src="docs/showcase/07-ai-chat.webp" alt="The AI chat looking at a picture"></a></td>
</tr>
<tr>
<td width="50%"><a href="docs/showcase/08-work-assistant.webp"><img src="docs/showcase/08-work-assistant.webp" alt="The work assistant making a picture"></a></td>
<td width="50%"><a href="docs/showcase/09-role-play.webp"><img src="docs/showcase/09-role-play.webp" alt="Role play with a character"></a></td>
</tr>
<tr>
<td width="50%"><a href="docs/showcase/10-memory.webp"><img src="docs/showcase/10-memory.webp" alt="The memory map"></a></td>
<td width="50%"><a href="docs/showcase/11-lora-training.webp"><img src="docs/showcase/11-lora-training.webp" alt="Training a LoRA"></a></td>
</tr>
<tr>
<td width="50%"><a href="docs/showcase/13-find-issues.webp"><img src="docs/showcase/13-find-issues.webp" alt="Finding broken images and duplicates"></a></td>
<td width="50%"><a href="docs/showcase/14-background-removal.webp"><img src="docs/showcase/14-background-removal.webp" alt="Removing a background"></a></td>
</tr>
<tr>
<td width="50%"><a href="docs/showcase/15-link.webp"><img src="docs/showcase/15-link.webp" alt="Link: two PCs sharing models and a graphics card"></a></td>
<td width="50%"><a href="docs/showcase/12-themes.webp"><img src="docs/showcase/12-themes.webp" alt="The six themes"></a></td>
</tr>
</table>

---

## ✨ Features

### 🏷️ Tagging & organizing
- **AI auto-tagging** — PixAI, JoyTag, and the WD14 family run in-process (ONNX); one click downloads the models, no Hugging Face login needed.
- **Tag Manager** — edit, search, and batch-manage tags; favorites; tag-based filtering.
- **Stable Diffusion metadata reader** — see the prompt, seed, sampler, and model of generated images at a glance.
- **Deep Scan** — find corrupt images and duplicates in your library.
- **Video to images** — with *Settings → General → Advanced settings* on, *Find Issues* can save **every frame** of a video, or of every video in a folder, as JPG or PNG. Uses `ffmpeg`, downloaded the first time if you don't have it.
- **Find similar images** — the same switch adds a button to the picture on show, in the viewer and in the Gallery, that finds the ones in the folder most like it. Runs on your PC, offline once its model is downloaded (via fastembed). Two models to pick from on the same page: **CLIP** (352 MB) goes by what's in a picture, **DINOv2** (347 MB) by how it looks. Or use **both** together, for slightly better matches that take longer to find the first time in a folder.
- **See how an image was made** — the same switch gives the pictures in Text to Image an info button: the picture turns into a see-through card with its prompt, model, LoRAs and settings, and **Remake image** makes it again with a new seed.
- **Save location** — the same page moves everything the app keeps (AI models, ComfyUI, Pixal3D, chats, pictures, settings) to a folder on another drive, and saves it there from then on. It copies while you go on using the app, finishes with a restart, and only deletes the old files once the new ones work.

### 🖼️ Viewing
- **Fast viewer** — zoom, pan, crop, copy-to-clipboard (browser-paste friendly).
- **Gallery layout** with quick search and a detail popup.
- **Zip archives** — open a zip, password-protected or not, and look through it without unpacking it.
- **Find faces, hands and people** — right-click a picture and pick *Detect Regions* to have them outlined.
- **Wide format support** — JPG, PNG, WebP, **AVIF, HEIC, HDR**, and camera RAW (**DNG, ARW, CR2, NEF**) with proper color handling.
- **Video playback** via your system's VLC (Windows), with thumbnails.
- **Six themes** — Dark, Light, frosted **Glass**, **Liquid Glass**, animated **Space**, and **Aurora**. The glass themes can have a moving **black hole** behind them, drawn by your graphics card. Full CJK + color-emoji rendering.

### 🤖 AI tools
- **Image generation** — **Krea 2**, **Flux** (schnell/dev), **Z-Image Turbo**, **SDXL** and **Anima**, with LoRA support, driven by a self-installing ComfyUI backend. Click *Setup Requirements* and it downloads everything.
- **Depth control** — give **Krea 2** a picture to follow: the new one gets its pose, shapes and camera angle, with any look you describe. The *Depth* bar in Text to Image, one download.
- **Video generation** — **LTX**, **Wan** and **MiniMax H3** make short videos from a prompt, or from a picture to start with. LTX and MiniMax H3 make the sound too.
- **LoRA training** — train your own **Krea 2** LoRAs (and, experimentally, Z-Image) in *Settings → AI Training*:
  - one-click trainer setup, with a free-space check before the big downloads;
  - live previews beside Step 0 and a plain-words health verdict while it trains;
  - every checkpoint kept — save an earlier one as its own LoRA, continue a stopped run, or train a finished one further;
  - past runs listed after a restart, with their previews and loss curve;
  - captions written for you by the built-in chat model (saved as `.caption` files; your `.txt` tags are never touched);
  - AVIF / HEIC / RAW images and subfolders accepted, with warnings about tiny, unreadable or duplicate images;
  - a PC without enough VRAM hands the run to a paired **Link** PC, which streams previews and checkpoints back.
- **Background removal** — one-click subject cutouts (BiRefNet).
- **Pixal3D** — turn a single image into a textured **3D model** (GLB), with an interactive orbit/zoom viewer and Apple-style spatial depth parallax.
- **Prompt spell-check** — squiggles and right-click suggestions in the prompt boxes.

### 💬 AI chat
*Built into the Windows download. On Linux and Mac, the chat works through **Link** with a Windows PC that has it.*
- **Runs on your own PC** — Gemma, Qwen and DeepSeek models from about 5 to 20 GB, downloaded in the app. No account and no server. The Gemma and Qwen ones can see your pictures.
- **Work assistant** — a small chat in the top bar that does things for you while you work: make a picture or a video, fix one that came out wrong, tag, search, favorite, or open another part of the app.
- **Role play** — write your own character, with memories of its own.
- **Role play, Advanced mode** — with the switch on in *AI Settings → Role play*, your character can look through the app's settings to fix or change what you ask for, and write **Krea 2** prompts for you once you turn those on in the chat's *Tools*. Every change is listed under the reply with an **Undo** button, and the sensitive ones wait for your click. A switch of its own, **Regular memories** (off by default), lets the character read, add and remove what the regular AI remembers about you — asking first, or always allowed — while its own role play memories stay separate.
- **Memory** — if you turn it on, the AI remembers things across chats. See it all as a list or a 3D map, and change or delete any of it.
- **Voice** — talk instead of typing, and have replies read out loud. Both run on your PC.
- **Web research and PDFs** — let it look things up and show its sources, or give it a PDF to answer from.

### 🔗 Link: two PCs working together
- **Use your strong PC from your other one** — its AI chat, image and video making, 3D models and LoRA training run there, and the results come back to you. Your other one can be a Mac.
- **Send it your LoRAs** — right-click a LoRA of yours and pick *Upload*, and the strong PC can make images with it.
- **Send files between them** — images and videos along with their tags, and zip archives.
- **Private** — only on your own network, encrypted end to end, and paired with a one-time 6-digit code.
- **Works in the background** — the sharing PC can keep going with the app closed, or start with the computer.

### 🌐 Integrations
- **Downloader** — search and download from **Pexels, Pixabay, Gelbooru, Safebooru, Danbooru** and **Wallhaven**, with the tags or captions saved beside each picture where the site has them. Pexels, Pixabay and Gelbooru need your own API key, which is stored encrypted on Windows.
- **FTP / FTPS** — browse and tag a folder of images on a remote server. It works on copies on your PC, and nothing is sent back to the server.
- **Civitai panel** — resource info for the models behind your generated images, with your Buzz and what a paid model costs.
- **Backups** — archive your library and its tags in a couple of clicks.

---

## 📥 Download

Grab the latest version from the **[Releases page](https://github.com/nova67234/Clarity-TagFlow/releases)**:

| Platform | File | Notes |
|---|---|---|
| 🪟 Windows | `ClarityTagFlow-Setup.exe` | Installer (recommended), with every feature |
| 🪟 Windows | `ClarityTagFlow-windows.zip` | Portable — unzip and run |
| 🍎 macOS (Apple Silicon) | `ClarityTagFlow-macOS.dmg` | Not every release has one: take the newest that does. From v6.2.23 on, images, videos, 3D models, LoRA training and the AI chat work through a PC connected with Link |
| 🐧 Linux | `ClarityTagFlow-linux.tar.gz` | Built on Ubuntu 24.04. AI chat through Link only |

### Requirements
- **Just run it** — no Java, no Python, no runtimes to install.
- 🎬 **Video playback** (Windows): uses your installed [VLC](https://www.videolan.org/); the app offers an install link if it's missing.
- 🏋️ **LoRA training**: a graphics card with **12 GB of VRAM or more** (or a paired Link PC that has one) and roughly **40 GB of free disk** for the trainer and the Krea 2 models, which *Set up* downloads for you.
- 🤖 **Image and video generation**: an **NVIDIA** card, or on Windows a **recent AMD Radeon** (RX 7000 and 9000 series, and the newest built-in ones like the 8060S). *Setup Requirements* downloads everything else. No card like that? Use another PC's through **Link**.
- 🧊 **Pixal3D**: an **NVIDIA** card, or another PC's through **Link**. *Setup Requirements* downloads everything else.

---

## 🐞 Bugs & ideas

Found a bug or want a feature? **[Open an issue](https://github.com/nova67234/Clarity-TagFlow/issues/new/choose)** — there are short forms for both. Screenshots and the file type involved help a lot.

---

## 🛠️ Building from source

```bash
git clone https://github.com/nova67234/Clarity-TagFlow.git
cd Clarity-TagFlow
cargo build --release
```

Rust (2024 edition) is all you need; the first build pulls everything else via Cargo.

---

## 📜 History & license

Clarity TagFlow is a ground-up Rust rewrite of the Java app **terminus2** — same workflow, native speed, and a stack of new AI features on top. See [EDITIONS.md](EDITIONS.md) for the full comparison.

Licensed under the [MIT License](LICENSE).

Bold text in the AI chat uses **Ubuntu Medium** (© Canonical Ltd.), embedded under the [Ubuntu Font Licence 1.0](assets/fonts/UFL.txt), which ships with every download.

The Tag Manager is set in **Manrope** (© The Manrope Project Authors), embedded under the [SIL Open Font License 1.1](assets/fonts/OFL.txt), which ships with every download too.

*Same workflow. Native speed. More AI.* 🦀✨
