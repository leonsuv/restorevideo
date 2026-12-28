# Third-Party Notices & Model Licenses

**RestoreVideo Studio** source code is licensed under the **[MIT License](LICENSE)** (`Copyright (c) 2026 leonsuv`).

---

## 1. AI Model Weights (Downloaded by User at Runtime)

No model weights (`.gguf`, `.safetensors`, `.pth`) are bundled in this repository or its release binaries. When downloaded via the built-in Model Manager (or reused locally from RestorePhoto Studio), each artifact remains subject to its upstream license:

| Model Artifact | Upstream Repository | License |
| :--- | :--- | :--- |
| **FLUX.3 Image Klein (`Q6_K` / `Q4_K_M`)** | `black-forest-labs/FLUX.3-Image-Klein` · `unsloth/flux-3-image-klein-GGUF` | Black Forest Labs FLUX.3 Klein Model License |
| **FLUX.3 Prompt Upsampler (9B)** (`flux-3-image-klein-pup` GGUF) | `black-forest-labs/FLUX.3-Image-Klein-pup` · `unsloth/flux-3-image-klein-pup-GGUF` | Black Forest Labs FLUX.3 Klein Model License |
| **FLUX Autoencoder (`flux2-vae.safetensors`)** | `Comfy-Org/Fibo-2.0` / Black Forest Labs | Upstream VAE License Terms |
| **Qwen3-VL-4B-Instruct** (`Q4_K_M` + `mmproj-Q8_0` GGUF) | `Qwen/Qwen3-VL-4B-Instruct-GGUF` | Apache License 2.0 |
| **Fibo 2.0 Edit Turbo** (`Q4_K_M` GGUF) | `briaai/Fibo-2.0` · `Abiray/Fibo-2.0-edit-turbo-GGUF` | Upstream Bria / Fibo Model License |
| **RealESRGAN-x4plus (`realesrgan-ncnn-vulkan`)** | `xinntao/Real-ESRGAN` | BSD 3-Clause License |
| **RIFE v4.6 (`rife-ncnn-vulkan`)** | `nihui/rife-ncnn-vulkan` · `hzwer/ECCV2022-RIFE` | MIT License |

> **Commercial Use Notice:** Before using generated video outputs commercially, verify the upstream license terms of the specific colorization backend you selected (`FLUX.3 Image Klein` vs. `Fibo 2.0 Edit Turbo`).

---

## 2. Open-Source Inference Runtimes & Libraries

- **[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)** (`leejet` & contributors) — **MIT License**
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** & **[ggml](https://github.com/ggml-org/ggml)** (`Georgi Gerganov` & contributors) — **MIT License**
- **[ncnn](https://github.com/Tencent/ncnn)**, **[Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN)** & **[rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan)** — **BSD-3-Clause / MIT Licenses**
- **[FFmpeg](https://ffmpeg.org/)** via **[imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg)** — **LGPL / GPL (upstream FFmpeg static build)**
- **[OKLab Perceptual Color Space](https://bottosson.github.io/posts/oklab/)** (`Björn Ottosson`, 2020) — **Public Domain / MIT License**
- **[OpenCV (`opencv-python-headless`)](https://github.com/opencv/opencv)** — **Apache License 2.0**
- **[NumPy](https://numpy.org/)**, **[SciPy](https://scipy.org/)**, **[Pillow](https://python-pillow.org/)**, **[psutil](https://github.com/giampaolo/psutil)** — **BSD / HPND Licenses**
- **[FastAPI](https://fastapi.tiangolo.com/)**, **[Uvicorn](https://www.uvicorn.org/)**, **[Pydantic](https://docs.pydantic.dev/)**, **[Typer](https://typer.tiangolo.com/)**, **[Rich](https://github.com/Textualize/rich)** — **MIT / BSD-3-Clause Licenses**
- **[Hugging Face Hub (`huggingface-hub`)](https://github.com/huggingface/huggingface_hub)** — **Apache License 2.0**
- **[React](https://react.dev/)**, **[Vite](https://vite.dev/)**, **[Lucide Icons](https://lucide.dev/)** — **MIT / ISC Licenses**
- **[Tauri Windowing & WebView Crates (`tao`, `wry`, `muda`)](https://github.com/tauri-apps/wry)** — **Apache License 2.0 / MIT License**

---

## 3. Archival Footage & Trademarks

- Demonstration archival clips shown in documentation screenshots are derived from **Public Domain** historical motion picture archives (**Lumière Brothers 1897**, **Miles Brothers 1906 Market Street**, **Prelinger Archives 1932 Downtown Los Angeles**) used solely to showcase temporal film restoration, stabilization, 4K super-resolution, frame generation, and colorization fidelity.
- **No Affiliation:** RestoreVideo Studio is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Black Forest Labs, Alibaba Cloud (Qwen), Bria AI, NVIDIA, Apple, or Microsoft.
