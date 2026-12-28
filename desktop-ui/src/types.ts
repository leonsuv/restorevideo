export type UpscaleMode = "2x" | "4x" | "1440p" | "2160p" | null;
export type StabilizationMode = "off" | "low" | "medium" | "high";

export interface SpatialRoi {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface StageTimingProfile {
  profile_id: string;
  source: "calibrated" | "hardware_tier" | string;
  samples_recorded: number;
  stage1_prep_per_frame: number;
  stage2_vlm: number;
  stage2b_pup: number;
  stage3_flux3: number;
  stage3_fibo2: number;
  stage4_prop_per_frame: number;
  stage4_critic: number;
  stage4b_upscale_per_frame: number;
  stage4c_interp_per_frame?: number;
  encode_per_frame: number;
  overhead: number;
}

export interface SystemInfo {
  os_name: string;
  arch: string;
  cpu_brand: string;
  ram_total_gb: number;
  disk_free_gb: number;
  disk_total_gb: number;
  gpu_backend: string;
  gpu_name: string;
  sd_cli_ready: boolean;
  sd_cli_path: string;
  llama_cli_ready: boolean;
  llama_cli_path: string;
  ffmpeg_ready: boolean;
  ffmpeg_path: string;
  realesrgan_ready?: boolean;
  realesrgan_path?: string;
  rife_ready?: boolean;
  rife_path?: string;
  models_dir: string;
  outputs_dir: string;
  timing_profile?: StageTimingProfile;
}

export interface ModelItem {
  key: string;
  filename: string;
  repo_id: string;
  hf_filename: string;
  approx_gb: number;
  display_name: string;
  description: string;
  pack: string;
  backends: string[];
  installed: boolean;
  path: string;
  size_bytes: number;
  size_gb: number;
}

export interface ModelPack {
  id: string;
  title: string;
  subtitle: string;
  badge: string;
  keys: string[];
  ready: boolean;
  missing_keys: string[];
  missing_gb: number;
  total_gb: number;
}

export interface DownloadState {
  active: boolean;
  status: "idle" | "downloading" | "completed" | "cancelled" | "error";
  current_key: string;
  current_name: string;
  queue_keys: string[];
  completed_keys: string[];
  file_index: number;
  file_total: number;
  downloaded_bytes: number;
  total_bytes: number;
  percent: number;
  speed_mbps: number;
  eta_seconds: number | null;
  error: string;
}

export interface ModelsResponse {
  models_dir: string;
  free_disk_gb: number;
  models: ModelItem[];
  packs: ModelPack[];
  download?: DownloadState;
}

export interface JobSettings {
  backend: "flux3" | "fibo2";
  quant: "q6" | "q4";
  upscale: UpscaleMode;
  stabilization: StabilizationMode;
  target_fps: number | null;
  roi?: SpatialRoi | null;
  preview_mode?: boolean;
  keep_border: boolean;
  preserve_audio: boolean;
  use_pup: boolean;
  seed: number;
  chroma_gain: number;
  allow_albedo_shift?: boolean;
  keyframe_interval: number;
  scene_detect: boolean;
  deflicker: boolean;
  temporal_denoise: boolean;
  deinterlace: boolean;
  trim_start: number;
  trim_end: number | null;
  force_refresh: boolean;
  max_retries: number;
  run_label: string;
}

export interface ZoneColor {
  zone: string;
  location: string;
  material: string;
  color_description: string;
}

export interface VariantPalette {
  name: string;
  slug: string;
  hero_overrides: ZoneColor[];
}

export interface SceneSpec {
  era_and_setting: string;
  lighting_and_weather: string;
  zones: ZoneColor[];
  achromatic_zones: ZoneColor[];
  variants: VariantPalette[];
}

export interface FusionMetrics {
  ssim_luminance_ok: number;
  ssim_min_frame_ok?: number;
  flow_median_px: number;
  flow_p95_raw_px: number;
  flow_max_raw_px: number;
  flow_fb_valid_ratio: number;
  gamut_compressed_ratio: number;
  mean_chroma_ok: number;
  p90_chroma_ok: number;
  temporal_chroma_flicker?: number;
  temporal_stability_score?: number;
}

export interface CriticVerdict {
  passed: boolean;
  quality_score: number;
  bg_colored_ratio: number;
  ab_ortho_spread: number;
  vlm_summary: string;
}

export interface UpscaleMetrics {
  mode: string;
  backend: string;
  src_width: number;
  src_height: number;
  out_width: number;
  out_height: number;
  scale_factor: number;
  wall_seconds: number;
  sharpness_gain_vs_bicubic: number;
}

export interface StabilizationMetrics {
  mode: string;
  shake_before_px: number;
  shake_after_px: number;
  shake_reduction_pct: number;
  auto_zoom_factor: number;
  tracked_pairs: number;
}

export interface InterpolationMetrics {
  enabled: boolean;
  backend: string;
  src_fps: number;
  out_fps: number;
  src_frames: number;
  out_frames: number;
  shots_processed: number;
  wall_seconds: number;
}

export interface OutputVersion {
  output_id: string;
  version_num: number;
  created_at: number;
  label: string;
  is_custom_zones: boolean;
  wall_seconds: number;
  settings: JobSettings;
  width?: number;
  height?: number;
  fps?: number;
  src_fps?: number;
  frame_count?: number;
  duration_sec?: number;
  shots_count?: number;
  keyframes_count?: number;
  keyframe_indices?: number[];
  shot_boundaries?: number[];
  upscale_mode?: UpscaleMode;
  upscale_metrics?: UpscaleMetrics;
  stabilization_mode?: StabilizationMode;
  stabilization_metrics?: StabilizationMetrics;
  target_fps?: number | null;
  interpolation_metrics?: InterpolationMetrics;
  is_preview?: boolean;
  roi?: SpatialRoi | null;
  roi_pixel_box?: number[] | null;
  aligned_input_url?: string | null;
  mastered_gray_url?: string | null;
  poster_1x_url?: string | null;
  scene_spec?: SceneSpec | null;
  variant_index: number;
  variant_name: string;
  variant_slug: string;
  backend: string;
  seed_used: number;
  attempts_run: number;
  output_1x_path: string;
  output_2x_path: string | null;
  diagnostic_path: string;
  output_1x_url: string | null;
  output_2x_url: string | null;
  diagnostic_url: string | null;
  expanded_prompt: string;
  fusion_metrics: FusionMetrics;
  critic_verdict: CriticVerdict;
}

export interface RestorationJob {
  id: string;
  filename: string;
  input_path: string;
  output_dir: string;
  file_hash?: string;
  status: "idle" | "queued" | "running" | "completed" | "cancelled" | "error";
  is_sample: boolean;
  stage_code: string;
  progress: number;
  message: string;
  error: string;
  started_at?: number | null;
  finished_at?: number | null;
  eta_seconds?: number | null;
  eta_updated_at?: number | null;
  settings: JobSettings;
  active_run_settings?: (JobSettings & { _custom_recolor?: boolean }) | null;
  raw_input_url?: string | null;
  input_url: string | null;
  poster_url?: string | null;
  mastered_gray_url: string | null;
  width: number;
  height: number;
  raw_width?: number;
  raw_height?: number;
  fps: number;
  frame_count: number;
  duration_sec: number;
  has_audio: boolean;
  prep: {
    color_state: string;
    jpeg_blockiness: number;
    jpeg_grid_offset: [number, number];
    flicker_before?: number;
    flicker_after?: number;
    all_keyframe_indices?: number[];
    stabilization?: StabilizationMetrics;
    border: {
      top: number;
      bottom: number;
      left: number;
      right: number;
      orig_w: number;
      orig_h: number;
    };
  } | null;
  scene_spec: SceneSpec | null;
  outputs: OutputVersion[];
  latest_output_id?: string | null;
  next_version_num?: number;
  variants: OutputVersion[];
}

export type ViewMode = "split" | "side" | "after" | "luminance" | "diagnostic";
export type CompareSource = "original" | "luminance" | string;
