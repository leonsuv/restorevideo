# Security Policy

## Local-Only Offline Architecture

**RestoreVideo Studio** runs **100% locally offline** on `127.0.0.1` (loopback only). Your videos, frames, and scene analyses never leave your device.

- Media files are served exclusively via opaque SHA-256 tokens (`/api/media/<token>`) registered by the local backend — arbitrary filesystem paths cannot be requested over HTTP.
- All ML binaries (`sd-cli`, `llama-mtmd-cli`, `ffmpeg`) execute as isolated short-lived subprocesses without shell interpolation (`shell=False`).
- No telemetry, analytics, or external cloud APIs are called. Network access is used strictly when the user explicitly downloads open-source model weights from Hugging Face inside the Model Manager.

## Reporting a Vulnerability

If you discover a security issue (e.g. path traversal, command injection, or unsafe media handling), please report it privately via GitHub Security Advisories on **[leonsuv/restorevideo](https://github.com/leonsuv/restorevideo/security/advisories/new)** rather than opening a public issue.
