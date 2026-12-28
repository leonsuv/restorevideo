# Contributing to RestoreVideo Studio

Thank you for your interest in contributing to **RestoreVideo Studio**!

## Development Setup

### Windows 11 (NVIDIA CUDA 12)
```powershell
git clone https://github.com/leonsuv/restorevideo.git
cd restorevideo
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
uv run pytest -v
```

### macOS (Apple Silicon Metal)
```bash
git clone https://github.com/leonsuv/restorevideo.git
cd restorevideo
bash scripts/setup_macos.sh
uv run pytest -v
```

## Architecture & Invariants

Before submitting a Pull Request, please read **[AGENTS.md](AGENTS.md)** and verify:

1. **Zero Hallucination Law (`SSIM(L_ok) >= 0.995`):** Never replace `L_mastered` with raw VAE RGB or Face-GANs. All chrominance fusion and bidirectional optical-flow propagation must preserve exact Ottosson OKLab luminance fidelity.
2. **25-Language Localization Parity:** If adding UI copy to `desktop-ui/src/`, add matching translations across all 25 locales in `desktop-ui/src/lib/locales.json` so `tests/test_server.py::test_locales_25_language_parity` stays green.
3. **Pure Achromatic Darkroom UI:** Keep the Pro Darkroom `#09090a` / `#111113` / `#18181b` aesthetic strictly neutral (zero blue/slate tints, zero decorative gradients).
4. **Tests & UI Build:** Run `uv run pytest -v` and (if editing `desktop-ui/src/`) rebuild `desktop-ui/dist/` with `npm run build`.
