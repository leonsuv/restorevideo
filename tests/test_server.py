"""Integration tests for the FastAPI RestoreVideo Studio server, video upload/streaming, Model Manager, and 25-language parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

import restorevideo.server as server_mod
from restorevideo.estimator import estimate_hardware_baseline, estimate_run_seconds
from restorevideo.server import create_app
from restorevideo.video_io import encode_rgb_frames_to_mp4


def test_locales_25_language_parity() -> None:
    locales_path = Path(__file__).resolve().parents[1] / "desktop-ui" / "src" / "lib" / "locales.json"
    data = json.loads(locales_path.read_text(encoding="utf-8"))
    assert len(data) == 25
    en_keys = set(data["en"]["strings"].keys())
    assert len(en_keys) >= 220
    for code, entry in data.items():
        missing = en_keys - set(entry["strings"].keys())
        assert not missing, f"Locale {code} missing keys: {missing}"


def test_server_system_models_and_video_upload_flow(tmp_path: Path) -> None:
    app = create_app()
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["ok"] is True

    r_sys = client.get("/api/system")
    assert r_sys.status_code == 200
    sys_data = r_sys.json()
    assert sys_data["ram_total_gb"] >= 4.0
    assert sys_data["ffmpeg_ready"] is True
    assert "realesrgan_ready" in sys_data
    assert "rife_ready" in sys_data
    assert "gpu_backend" in sys_data
    assert "timing_profile" in sys_data
    tp = sys_data["timing_profile"]
    assert tp["stage3_flux3"] > tp["stage3_fibo2"] > 0

    # Cross-hardware estimator scaling check (including 4K SR, 60fps Frame Gen, Stabilization & ROI Preview)
    p_cuda = estimate_hardware_baseline("CUDA", "NVIDIA GeForce RTX 3060 Ti")
    p_m4 = estimate_hardware_baseline("Metal", "Apple M4")
    t_fibo = estimate_run_seconds(p_cuda, {"backend": "fibo2", "keyframe_interval": 24}, frame_count=48, fps=24.0, has_cached_scene_spec=True)
    t_flux = estimate_run_seconds(p_cuda, {"backend": "flux3", "use_pup": True, "keyframe_interval": 24}, frame_count=48, fps=24.0, has_cached_scene_spec=True)
    t_4k60 = estimate_run_seconds(p_cuda, {"backend": "flux3", "upscale": "2160p", "target_fps": 60, "stabilization": "high", "keyframe_interval": 24}, frame_count=72, fps=24.0, has_cached_scene_spec=True)
    t_roi = estimate_run_seconds(p_cuda, {"backend": "flux3", "upscale": "2160p", "target_fps": 60, "stabilization": "high", "roi": {"x": 0.3, "y": 0.3, "w": 0.4, "h": 0.4}, "trim_start": 0.5, "trim_end": 2.0, "keyframe_interval": 24}, frame_count=72, fps=24.0, has_cached_scene_spec=True)
    t_m4 = estimate_run_seconds(p_m4, {"backend": "flux3", "use_pup": True, "keyframe_interval": 24}, frame_count=48, fps=24.0, has_cached_scene_spec=False)
    assert t_fibo < t_flux < t_m4
    assert t_roi < t_4k60 * 0.40

    r_mod = client.get("/api/models")
    assert r_mod.status_code == 200
    mod_data = r_mod.json()
    assert len(mod_data["packs"]) == 2
    assert len(mod_data["models"]) >= 8

    # Encode a synthetic vintage monochrome MP4 clip (18 frames, 160x120 @ 12 fps)
    frames = []
    for i in range(18):
        g = np.linspace(30, 210, 120 * 160, dtype=np.uint8).reshape(120, 160)
        g = np.roll(g, shift=i * 3, axis=1)
        frames.append(np.stack([g, g, g], axis=-1))

    clip_path = tmp_path / "archive_1954.mp4"
    encode_rgb_frames_to_mp4(frames, clip_path, fps=12.0, width=160, height=120)
    assert clip_path.is_file()

    r_up = client.post(
        "/api/jobs/upload",
        files=[("files", ("archive_1954.mp4", clip_path.read_bytes(), "video/mp4"))],
        data={"auto_start": "false"},
    )
    assert r_up.status_code == 200
    created = r_up.json()["created"]
    assert len(created) == 1
    job = created[0]
    assert job["filename"] == "archive_1954.mp4"
    assert job["width"] == 160
    assert job["height"] == 120
    assert job["frame_count"] >= 16
    assert job["input_url"].startswith("/api/media/")
    assert job["poster_url"].startswith("/api/media/")

    # Serve registered video and poster tokens, confirm Range/video mime and 404 on bad token
    r_vid = client.get(job["input_url"])
    assert r_vid.status_code == 200
    assert r_vid.headers["content-type"].startswith("video/")

    r_poster = client.get(job["poster_url"])
    assert r_poster.status_code == 200
    assert r_poster.headers["content-type"].startswith("image/")

    r_bad = client.get("/api/media/nonexistent_token_12345")
    assert r_bad.status_code == 404

    # Upload identical bytes again -> verify Input Collection deduplication
    r_dup = client.post(
        "/api/jobs/upload",
        files=[("files", ("archive_1954_copy.mp4", clip_path.read_bytes(), "video/mp4"))],
        data={"auto_start": "false"},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["created"][0]["id"] == job["id"]

    # Verify /refine-zones endpoint contract
    orig_refine = server_mod.refine_zones_vlm
    orig_installed = server_mod.is_model_installed
    orig_find_llama = server_mod.find_llama_mtmd_cli
    try:
        server_mod.is_model_installed = lambda _k: (True, None, 100)
        server_mod.find_llama_mtmd_cli = lambda: server_mod.Path(__file__)

        def _fake_refine(image_path, scene_spec_dict, modified_indices, work_dir, directive=""):
            out = dict(scene_spec_dict)
            out["zones"] = [dict(z) for z in scene_spec_dict.get("zones", [])]
            for i in modified_indices:
                out["zones"][i]["color_description"] = f"refined video pigment ({directive or 'edit'})"
            return out

        server_mod.refine_zones_vlm = _fake_refine
        sample_spec = {
            "era_and_setting": "1954 archival film street",
            "lighting_and_weather": "natural daylight",
            "zones": [
                {"zone": "vintage tram", "location": "center", "material": "metal", "color_description": "crimson red"},
            ],
            "achromatic_zones": [],
            "variants": [],
        }
        r_ref = client.post(
            f"/api/jobs/{job['id']}/refine-zones",
            json={"scene_spec": sample_spec, "modified_indices": [0], "directive": ""},
        )
        assert r_ref.status_code == 200
        assert r_ref.json()["scene_spec"]["zones"][0]["color_description"] == "refined video pigment (edit)"
    finally:
        server_mod.refine_zones_vlm = orig_refine
        server_mod.is_model_installed = orig_installed
        server_mod.find_llama_mtmd_cli = orig_find_llama

    # Clean up uploaded job
    r_del = client.delete(f"/api/jobs/{job['id']}")
    assert r_del.status_code == 200

    # Verify compiled React Studio UI is served at `/`
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "RestoreVideo Studio" in r_root.text
