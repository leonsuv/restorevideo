import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Crop,
  Dices,
  Eye,
  FolderOpen,
  Globe,
  Loader2,
  Plus,
  RefreshCw,
  RotateCcw,
  Square,
  Upload,
  X,
} from "lucide-react";
import { api, getApiBase, resolveMediaUrl } from "./api";
import { ModelManagerModal } from "./components/ModelManagerModal";
import { VideoSplitCanvas } from "./components/VideoSplitCanvas";
import {
  AVAILABLE_LOCALES,
  formatLocaleShortCode,
  getInitialLocale,
  I18nProvider,
  saveLocale,
  translate,
  translateBackendMessage,
  type LocaleCode,
} from "./lib/i18n";
import type {
  CompareSource,
  DownloadState,
  JobSettings,
  ModelsResponse,
  OutputVersion,
  RestorationJob,
  SceneSpec,
  SpatialRoi,
  StabilizationMode,
  StageTimingProfile,
  SystemInfo,
  UpscaleMode,
  ViewMode,
} from "./types";

const DEFAULT_SETTINGS: JobSettings = {
  backend: "flux3",
  quant: "q6",
  upscale: null,
  stabilization: "off",
  target_fps: null,
  roi: null,
  preview_mode: false,
  keep_border: false,
  preserve_audio: true,
  use_pup: true,
  seed: 42,
  chroma_gain: 1.1,
  allow_albedo_shift: false,
  keyframe_interval: 24,
  scene_detect: true,
  deflicker: true,
  temporal_denoise: true,
  deinterlace: false,
  trim_start: 0,
  trim_end: null,
  force_refresh: false,
  max_retries: 2,
  run_label: "",
};

const TARGET_FPS_OPTIONS: (number | null)[] = [null, 24, 30, 50, 60, 120];
const UPSCALE_OPTIONS: { label: string; val: UpscaleMode }[] = [
  { label: "1×", val: null },
  { label: "2×", val: "2x" },
  { label: "4×", val: "4x" },
  { label: "1440p", val: "1440p" },
  { label: "4K", val: "2160p" },
];
const STAB_OPTIONS: { label: string; val: StabilizationMode }[] = [
  { label: "Off", val: "off" },
  { label: "Low", val: "low" },
  { label: "Med", val: "medium" },
  { label: "High", val: "high" },
];

function computePreviewTargetDims(
  srcW: number,
  srcH: number,
  mode: UpscaleMode
): { w: number; h: number } {
  if (!mode || !srcW || !srcH) return { w: srcW, h: srcH };
  let scale = 1;
  if (mode === "2x") scale = 2;
  else if (mode === "4x") scale = 4;
  else if (mode === "1440p") scale = Math.max(1, 1440 / srcH);
  else if (mode === "2160p") scale = Math.max(1, 2160 / srcH);
  scale = Math.min(4, scale);
  const w = Math.round(srcW * scale);
  const h = Math.round(srcH * scale);
  return { w: w + (w % 2), h: h + (h % 2) };
}

const ALBEDO_KEYWORD_RE =
  /\b(black|afro|african|ebony|espresso|mahogany|dark[- ]brown|deep[- ]brown|dark[- ]skin|charcoal|jet[- ]black|midnight|deep[- ]navy|snow[- ]white|pure[- ]white|bright[- ]white|platinum|blonde|schwarz|dunkel)\b/i;

const CHROMA_TICKS = [
  { label: "0.85×", val: 0.85 },
  { label: "1.10×", val: 1.1 },
  { label: "1.32×", val: 1.32 },
  { label: "1.52×", val: 1.52 },
];

export function formatShortDuration(
  seconds: number,
  approxPrefix = true
): string {
  const s = Math.max(1, Math.round(seconds));
  const p = approxPrefix ? "~" : "";
  if (s < 60) return `${p}${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return rem === 0 ? `${p}${m}m` : `${p}${m}m ${String(rem).padStart(2, "0")}s`;
}

function formatCatalogDuration(sec: number): string {
  const s = Math.max(0, Math.round(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function estimateKeyframes(frameCount: number, interval: number): number {
  const n = Math.max(1, frameCount);
  if (interval <= 0) return n <= 36 ? 1 : 2;
  if (interval === 1) return n;
  if (n <= Math.max(4, Math.floor(interval / 2))) return 1;
  return Math.max(2, Math.ceil((n - 1) / interval) + 1);
}

function estimateSettingsSeconds(
  prof: StageTimingProfile | null | undefined,
  cfg: JobSettings,
  job: RestorationJob | null,
  overrideOpts?: { roi?: SpatialRoi | null; previewSec?: number | null }
): number | null {
  if (!prof) return null;
  const totalF = job?.frame_count || 48;
  const fps = job?.fps || 24;
  let effFrames = totalF;
  if (overrideOpts?.previewSec && overrideOpts.previewSec > 0) {
    const dur = job?.duration_sec || totalF / Math.max(fps, 1);
    const sliceDur = Math.min(dur, overrideOpts.previewSec);
    effFrames = Math.max(2, Math.min(totalF, Math.round(sliceDur * fps)));
  } else {
    const s0 = Math.max(0, cfg.trim_start || 0);
    const s1 = cfg.trim_end;
    if (s1 !== null && s1 > s0 + 0.05) {
      effFrames = Math.max(1, Math.min(totalF, Math.round((s1 - s0) * fps)));
    } else if (s0 > 0) {
      const dur = totalF / Math.max(fps, 1);
      effFrames = Math.max(
        1,
        Math.min(totalF, Math.round(Math.max(0.1, dur - s0) * fps))
      );
    }
  }

  const activeRoi =
    overrideOpts && overrideOpts.roi !== undefined ? overrideOpts.roi : cfg.roi;
  const isPrev = Boolean(overrideOpts?.previewSec || activeRoi || cfg.preview_mode);
  const area = activeRoi
    ? Math.max(0.04, Math.min(1, activeRoi.w * activeRoi.h))
    : 1;
  const nKf = estimateKeyframes(effFrames, cfg.keyframe_interval);
  const usePup = cfg.backend === "flux3" && Boolean(cfg.use_pup);
  const hasSr = Boolean(cfg.upscale);
  const hasStab = cfg.stabilization && cfg.stabilization !== "off";
  const tgtFps = cfg.target_fps || 0;
  const hasInterp = tgtFps > fps + 0.25;
  const outFrames = hasInterp
    ? Math.max(effFrames, Math.round(effFrames * (tgtFps / Math.max(fps, 1))))
    : effFrames;
  const resMult = !cfg.upscale
    ? 1
    : cfg.upscale === "2x"
    ? 2
    : cfg.upscale === "1440p"
    ? 2.2
    : cfg.upscale === "2160p"
    ? 3.2
    : 4;

  const hasCached = Boolean(job?.scene_spec);
  const tDit =
    (cfg.backend === "fibo2" ? prof.stage3_fibo2 : prof.stage3_flux3) *
    (0.65 + 0.35 * Math.sqrt(area));
  const interpRate = prof.stage4c_interp_per_frame ?? 0.06;

  return Math.max(
    3,
    effFrames * (prof.stage1_prep_per_frame + (hasStab ? 0.024 : 0)) +
      (hasCached ? 0 : prof.stage2_vlm) +
      (usePup ? prof.stage2b_pup : 0) +
      nKf * tDit +
      (isPrev ? 0 : prof.stage4_critic) +
      effFrames * prof.stage4_prop_per_frame * Math.max(0.18, area) +
      (hasSr
        ? effFrames * prof.stage4b_upscale_per_frame * Math.max(0.15, area)
        : 0) +
      (hasInterp
        ? outFrames *
          interpRate *
          Math.max(0.2, area) *
          Math.pow(resMult, 1.35)
        : 0) +
      outFrames *
        prof.encode_per_frame *
        Math.max(0.25, area) *
        Math.pow(resMult, 1.1) +
      (prof.overhead ?? 1.6)
  );
}

function computeLiveJobEta(
  job: RestorationJob,
  nowEpochSec: number
): number | null {
  if (job.status !== "running" && job.status !== "queued") return null;
  if (job.eta_seconds == null) return null;
  const drift =
    job.status === "running" && job.eta_updated_at
      ? Math.max(0, nowEpochSec - job.eta_updated_at)
      : 0;
  return Math.max(1, Math.round(job.eta_seconds - drift));
}

function rollRandomSeed(exclude?: number): number {
  let s = Math.floor(100 + Math.random() * 9800);
  if (exclude !== undefined && s === exclude) {
    s = ((s + 137) % 9800) + 100;
  }
  return s;
}

const AutoGrowTextarea: React.FC<{
  value: string;
  modified?: boolean;
  onChange: (val: string) => void;
}> = ({ value, modified, onChange }) => {
  const ref = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "0px";
    el.style.height = `${Math.max(36, el.scrollHeight + 2)}px`;
  }, [value]);

  return (
    <textarea
      ref={ref}
      rows={1}
      spellCheck={false}
      className={`field-textarea ${modified ? "modified" : ""}`}
      value={value}
      onChange={(e) => onChange(e.target.value)}
    />
  );
};

/** Minimal geometric Split Film-Frame mark matching RestorePhoto's achromatic studio identity */
const SplitFilmMark: React.FC = () => (
  <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
    <rect
      x="1.5"
      y="2.5"
      width="13"
      height="11"
      rx="1.5"
      stroke="currentColor"
      strokeWidth="1.35"
    />
    <path d="M8 2.5V13.5" stroke="currentColor" strokeWidth="1.35" />
    <rect
      x="2.2"
      y="3.2"
      width="5.3"
      height="9.6"
      fill="currentColor"
      fillOpacity="0.26"
    />
    {/* Subtle cinema sprocket ticks on top & bottom edges */}
    <rect x="3.2" y="1.2" width="1.6" height="1.1" fill="currentColor" />
    <rect x="11.2" y="1.2" width="1.6" height="1.1" fill="currentColor" />
    <rect x="3.2" y="13.7" width="1.6" height="1.1" fill="currentColor" />
    <rect x="11.2" y="13.7" width="1.6" height="1.1" fill="currentColor" />
  </svg>
);

export const App: React.FC = () => {
  const [locale, setLocaleState] = useState<LocaleCode>(() =>
    getInitialLocale()
  );
  const [langMenuOpen, setLangMenuOpen] = useState<boolean>(false);
  const langMenuRef = useRef<HTMLDivElement | null>(null);

  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [timingProfile, setTimingProfile] = useState<StageTimingProfile | null>(
    null
  );
  const [nowSec, setNowSec] = useState<number>(() => Date.now() / 1000);
  const [modelsData, setModelsData] = useState<ModelsResponse | null>(null);
  const [download, setDownload] = useState<DownloadState | null>(null);
  const [jobs, setJobs] = useState<RestorationJob[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [selectedOutputByJob, setSelectedOutputByJob] = useState<
    Record<string, string>
  >({});
  const [compareSourceByJob, setCompareSourceByJob] = useState<
    Record<string, CompareSource>
  >({});
  const [previewRes, setPreviewRes] = useState<"1x" | "2x">("1x");
  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const [zoom, setZoom] = useState<number | "fit">("fit");
  const [settings, setSettings] = useState<JobSettings>(DEFAULT_SETTINGS);
  const [autoSeed, setAutoSeed] = useState<boolean>(true);
  const [activeRoi, setActiveRoi] = useState<SpatialRoi | null>(null);
  const [playheadSec, setPlayheadSec] = useState<number>(0);
  const [modelModalOpen, setModelModalOpen] = useState<boolean>(false);
  const [zonesOpen, setZonesOpen] = useState<boolean>(false);
  const [editedSpec, setEditedSpec] = useState<SceneSpec | null>(null);
  const [rescanningJobId, setRescanningJobId] = useState<string | null>(null);
  const [refiningZones, setRefiningZones] = useState<boolean>(false);
  const [zoneDirective, setZoneDirective] = useState<string>("");
  const [preRefineSpec, setPreRefineSpec] = useState<SceneSpec | null>(null);
  const [pathDrawerOpen, setPathDrawerOpen] = useState<boolean>(false);
  const [folderInput, setFolderInput] = useState<string>("");
  const [draggingCatalog, setDraggingCatalog] = useState<boolean>(false);
  const [toast, setToast] = useState<string>("");

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const prevLatestOutByJobRef = useRef<Record<string, string | null>>({});
  const prevErrorByJobRef = useRef<Record<string, string>>({});

  const handleLocaleChange = useCallback((next: LocaleCode) => {
    setLocaleState(next);
    saveLocale(next);
  }, []);

  const t = useCallback(
    (key: string, ...args: (string | number)[]) =>
      translate(locale, key, ...args),
    [locale]
  );

  useEffect(() => {
    if (!langMenuOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (
        langMenuRef.current &&
        !langMenuRef.current.contains(e.target as Node)
      ) {
        setLangMenuOpen(false);
      }
    };
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLangMenuOpen(false);
    };
    window.addEventListener("mousedown", onDocClick);
    window.addEventListener("keydown", onEsc);
    return () => {
      window.removeEventListener("mousedown", onDocClick);
      window.removeEventListener("keydown", onEsc);
    };
  }, [langMenuOpen]);

  const showToast = (msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((cur) => (cur === msg ? "" : cur));
    }, 3800);
  };

  const applyIncomingJobs = (incoming: RestorationJob[]) => {
    setJobs(incoming);
    for (const j of incoming) {
      const errStr = (j.error || "").trim();
      const prevErr = prevErrorByJobRef.current[j.id] || "";
      if (errStr && errStr !== prevErr) {
        showToast(`${j.filename}: ${errStr.slice(0, 140)}`);
      }
      prevErrorByJobRef.current[j.id] = errStr;
    }
    setSelectedOutputByJob((prev) => {
      let changed = false;
      const next = { ...prev };
      for (const j of incoming) {
        const outs =
          j.outputs && j.outputs.length > 0 ? j.outputs : j.variants || [];
        const latestId =
          j.latest_output_id ||
          (outs.length > 0 ? outs[outs.length - 1].output_id : null);
        const prevLatest = prevLatestOutByJobRef.current[j.id];
        if (latestId && latestId !== prevLatest) {
          prevLatestOutByJobRef.current[j.id] = latestId;
          next[j.id] = latestId;
          changed = true;
        } else if (
          latestId &&
          (!next[j.id] || !outs.some((o) => o.output_id === next[j.id]))
        ) {
          next[j.id] = latestId;
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  };

  useEffect(() => {
    api
      .getSystem()
      .then((sys) => {
        setSystem(sys);
        if (sys.timing_profile) setTimingProfile(sys.timing_profile);
      })
      .catch(() => {});
    api
      .getModels()
      .then((m) => {
        setModelsData(m);
        if (m.download) setDownload(m.download);
        const qualPack = m.packs.find((p) => p.id === "quality");
        const fastPack = m.packs.find((p) => p.id === "fast");
        if (qualPack && !qualPack.ready && (!fastPack || !fastPack.ready)) {
          setModelModalOpen(true);
        }
      })
      .catch(() => {});

    api
      .getJobs()
      .then((res) => {
        applyIncomingJobs(res.jobs);
        if (res.jobs.length > 0) {
          setSelectedJobId((prev) => prev || res.jobs[0].id);
        }
      })
      .catch(() => {});

    const es = new EventSource(`${getApiBase()}/api/events`);
    let hasConnectedOnce = false;
    es.onopen = () => {
      if (hasConnectedOnce) {
        api.getJobs().then((res) => applyIncomingJobs(res.jobs)).catch(() => {});
      }
      hasConnectedOnce = true;
    };
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "init") {
          const initJobs: RestorationJob[] = msg.data.jobs || [];
          applyIncomingJobs(initJobs);
          setModelsData(msg.data.models || null);
          setDownload(msg.data.download || null);
          if (msg.data.timing_profile) {
            setTimingProfile(msg.data.timing_profile);
          }
          if (initJobs.length > 0) {
            setSelectedJobId((prev) => prev || initJobs[0].id);
          }
        } else if (msg.type === "jobs") {
          applyIncomingJobs(msg.data || []);
        } else if (msg.type === "models") {
          setModelsData(msg.data);
        } else if (msg.type === "download") {
          setDownload(msg.data);
        } else if (msg.type === "timing") {
          setTimingProfile(msg.data);
        }
      } catch {
        // ignore keepalive
      }
    };
    const syncOnWake = () => {
      if (document.visibilityState === "visible") {
        api.getJobs().then((res) => applyIncomingJobs(res.jobs)).catch(() => {});
      }
    };
    window.addEventListener("focus", syncOnWake);
    document.addEventListener("visibilitychange", syncOnWake);
    return () => {
      es.close();
      window.removeEventListener("focus", syncOnWake);
      document.removeEventListener("visibilitychange", syncOnWake);
    };
  }, []);

  const selectedJob = useMemo(
    () => jobs.find((j) => j.id === selectedJobId) || jobs[0] || null,
    [jobs, selectedJobId]
  );

  const selectedJobOutputs: OutputVersion[] = useMemo(() => {
    if (!selectedJob) return [];
    if (selectedJob.outputs && selectedJob.outputs.length > 0) {
      return selectedJob.outputs;
    }
    return selectedJob.variants || [];
  }, [selectedJob]);

  const selectedOutput: OutputVersion | null = useMemo(() => {
    if (!selectedJob || selectedJobOutputs.length === 0) return null;
    const wantedId = selectedOutputByJob[selectedJob.id];
    if (wantedId) {
      const found = selectedJobOutputs.find((o) => o.output_id === wantedId);
      if (found) return found;
    }
    return selectedJobOutputs[selectedJobOutputs.length - 1];
  }, [selectedJob, selectedJobOutputs, selectedOutputByJob]);

  const compareSource: CompareSource = useMemo(() => {
    if (!selectedJob) return "original";
    const cur = compareSourceByJob[selectedJob.id] || "original";
    if (cur !== "original" && cur !== "luminance") {
      const exists = selectedJobOutputs.some((o) => o.output_id === cur);
      if (!exists || cur === selectedOutput?.output_id) {
        return "original";
      }
    }
    return cur;
  }, [selectedJob, compareSourceByJob, selectedJobOutputs, selectedOutput]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea") return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "1" && selectedOutput) setViewMode("split");
      else if (e.key === "2" && selectedOutput) setViewMode("side");
      else if (e.key === "3") setViewMode("after");
      else if (
        e.key === "4" &&
        (selectedOutput?.mastered_gray_url || selectedJob?.mastered_gray_url)
      )
        setViewMode("luminance");
      else if (e.key === "5" && selectedOutput?.diagnostic_url)
        setViewMode("diagnostic");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedOutput, selectedJob]);

  const lastSyncedJobRef = useRef<{ id: string | null; hadSpec: boolean }>({
    id: null,
    hadSpec: false,
  });

  useEffect(() => {
    const jid = selectedJob?.id || null;
    const baseSpec = selectedJob?.scene_spec || null;
    const hadSpecBefore = lastSyncedJobRef.current.hadSpec;
    const switchedJob = jid !== lastSyncedJobRef.current.id;
    if (switchedJob || (Boolean(baseSpec) && !hadSpecBefore)) {
      lastSyncedJobRef.current = { id: jid, hadSpec: Boolean(baseSpec) };
      setEditedSpec(baseSpec ? JSON.parse(JSON.stringify(baseSpec)) : null);
      if (switchedJob) {
        setPreRefineSpec(null);
        setZoneDirective("");
        setActiveRoi(null);
        setPlayheadSec(0);
        setSettings((s) => ({
          ...s,
          trim_start: 0,
          trim_end: null,
          roi: null,
          preview_mode: false,
        }));
      }
    }
    if (selectedOutput && !selectedOutput.output_2x_url && previewRes === "2x") {
      setPreviewRes("1x");
    }
  }, [selectedJob?.id, selectedJob?.scene_spec, selectedOutput?.output_id]);

  const modifiedZoneIndices = useMemo(() => {
    const s = new Set<number>();
    const baseZones = selectedJob?.scene_spec?.zones;
    if (!editedSpec || !baseZones) return s;
    editedSpec.zones.forEach((z, i) => {
      const bz = baseZones[i];
      if (!bz || z.color_description.trim() !== bz.color_description.trim()) {
        s.add(i);
      }
    });
    return s;
  }, [editedSpec, selectedJob?.scene_spec]);

  const achromaticModified = useMemo(() => {
    const baseAch = selectedJob?.scene_spec?.achromatic_zones || [];
    const curAch = editedSpec?.achromatic_zones || [];
    if (baseAch.length !== curAch.length) return true;
    return curAch.some(
      (a, i) =>
        a.zone !== baseAch[i]?.zone ||
        a.color_description.trim() !== baseAch[i]?.color_description.trim()
    );
  }, [editedSpec, selectedJob?.scene_spec]);

  const hasZoneEdits = modifiedZoneIndices.size > 0 || achromaticModified;

  const zoneRequestsAlbedo = useMemo(() => {
    if (!editedSpec || modifiedZoneIndices.size === 0) return false;
    for (const idx of modifiedZoneIndices) {
      const txt = editedSpec.zones[idx]?.color_description || "";
      if (ALBEDO_KEYWORD_RE.test(txt)) return true;
    }
    return false;
  }, [editedSpec, modifiedZoneIndices]);

  const effectiveAlbedoShift = Boolean(
    settings.allow_albedo_shift || zoneRequestsAlbedo
  );

  const activePackId = settings.backend === "flux3" ? "quality" : "fast";
  const activePack = modelsData?.packs.find((p) => p.id === activePackId);
  const activePackReady = Boolean(activePack?.ready);

  const generatorDiffs = useMemo(() => {
    if (!selectedOutput) return [];
    const base = selectedOutput.settings || DEFAULT_SETTINGS;
    const diffs: string[] = [];
    if (settings.backend !== selectedOutput.backend) {
      diffs.push(settings.backend === "fibo2" ? "Fibo 2.0" : "FLUX.3 Q6");
    }
    if (
      settings.backend === "flux3" &&
      Boolean(settings.use_pup) !== Boolean(base.use_pup ?? true)
    ) {
      diffs.push(settings.use_pup ? "+9B PUP" : t("Direct Prompt"));
    }
    const baseCg = base.chroma_gain ?? 1.1;
    if (Math.abs(settings.chroma_gain - baseCg) >= 0.04) {
      diffs.push(`${settings.chroma_gain.toFixed(2)}×`);
    }
    if (settings.keyframe_interval !== (base.keyframe_interval ?? 24)) {
      diffs.push(
        settings.keyframe_interval === 0
          ? t("Shot")
          : settings.keyframe_interval === 1
          ? t("All")
          : `${settings.keyframe_interval}f`
      );
    }
    if (autoSeed) {
      diffs.push(t("Auto-Seed"));
    } else if (settings.seed !== selectedOutput.seed_used) {
      diffs.push(`#${settings.seed}`);
    }
    if (Boolean(settings.keep_border) !== Boolean(base.keep_border)) {
      diffs.push(settings.keep_border ? t("With Border") : t("No Border"));
    }
    if ((settings.upscale || null) !== (base.upscale || null)) {
      diffs.push(
        settings.upscale
          ? settings.upscale === "2160p"
            ? "4K"
            : settings.upscale.toUpperCase()
          : "1×"
      );
    }
    if ((settings.stabilization || "off") !== (base.stabilization || "off")) {
      diffs.push(`Stab: ${settings.stabilization}`);
    }
    if ((settings.target_fps || null) !== (base.target_fps || null)) {
      diffs.push(
        settings.target_fps ? `${settings.target_fps} fps` : t("Orig")
      );
    }
    if (hasZoneEdits) {
      const cnt = modifiedZoneIndices.size;
      diffs.push(
        cnt > 0
          ? cnt === 1
            ? t("{0} zone edited", cnt)
            : t("{0} zones edited", cnt)
          : t("Neutral locks adjusted")
      );
    }
    if (effectiveAlbedoShift) {
      diffs.push(t("Albedo shift enabled"));
    }
    return diffs;
  }, [
    selectedOutput,
    settings,
    autoSeed,
    hasZoneEdits,
    modifiedZoneIndices.size,
    effectiveAlbedoShift,
    t,
  ]);

  const duplicateExistingVersion = useMemo(() => {
    if (autoSeed || hasZoneEdits || selectedJobOutputs.length === 0) return null;
    return (
      selectedJobOutputs.find((o) => {
        const s = o.settings;
        if (!s) return false;
        return (
          o.backend === settings.backend &&
          o.seed_used === settings.seed &&
          Math.abs((s.chroma_gain ?? 1.1) - settings.chroma_gain) < 0.03 &&
          (s.keyframe_interval ?? 24) === settings.keyframe_interval &&
          (s.upscale || null) === (settings.upscale || null) &&
          (s.stabilization || "off") === (settings.stabilization || "off") &&
          (s.target_fps || null) === (settings.target_fps || null) &&
          !o.is_preview &&
          Boolean(s.deflicker ?? true) === Boolean(settings.deflicker) &&
          (settings.backend !== "flux3" ||
            Boolean(s.use_pup ?? true) === Boolean(settings.use_pup)) &&
          Boolean(s.keep_border) === Boolean(settings.keep_border) &&
          !o.is_custom_zones
        );
      }) || null
    );
  }, [autoSeed, hasZoneEdits, selectedJobOutputs, settings]);

  const buildRunSettings = (): JobSettings => {
    const chosenSeed = autoSeed
      ? rollRandomSeed(selectedOutput?.seed_used ?? settings.seed)
      : settings.seed;
    if (autoSeed) {
      setSettings((s) => ({ ...s, seed: chosenSeed }));
    }
    return {
      ...settings,
      roi: null,
      preview_mode: false,
      seed: chosenSeed,
      allow_albedo_shift: effectiveAlbedoShift,
      force_refresh: Boolean(duplicateExistingVersion) || settings.force_refresh,
    };
  };

  const handleGeneratePreview = async () => {
    if (!selectedJob) return;
    if (!activePackReady) {
      setModelModalOpen(true);
      return;
    }
    const dur = Math.max(0.5, selectedJob.duration_sec || 3);
    const previewWin = Math.min(dur, 1.5);
    const center = Math.max(0, Math.min(dur, playheadSec));
    let pStart = Math.max(0, center - previewWin * 0.5);
    let pEnd = Math.min(dur, pStart + previewWin);
    if (pEnd - pStart < previewWin) {
      pStart = Math.max(0, pEnd - previewWin);
    }

    const baseCfg = buildRunSettings();
    const prevCfg: JobSettings = {
      ...baseCfg,
      roi: activeRoi,
      preview_mode: true,
      trim_start: Number(pStart.toFixed(2)),
      trim_end: Number(pEnd.toFixed(2)),
      max_retries: 1,
    };

    try {
      if (hasZoneEdits && editedSpec) {
        const res = await api.recolorJob(selectedJob.id, editedSpec, prevCfg);
        applyIncomingJobs(res.jobs);
      } else {
        const res = await api.startJobs([selectedJob.id], prevCfg);
        applyIncomingJobs(res.jobs);
      }
      setSettings((s) => ({ ...s, run_label: "" }));
    } catch (err) {
      const e = err as Error & { code?: string };
      if (e.code === "MODELS_MISSING" || e.code === "RUNTIMES_MISSING") {
        setModelModalOpen(true);
      }
      showToast(e.message);
    }
  };

  const handleUploadFiles = async (files: File[]) => {
    if (files.length === 0) return;
    try {
      const res = await api.uploadFiles(files, settings, false);
      applyIncomingJobs(res.jobs);
      if (res.created.length > 0) {
        setSelectedJobId(res.created[0].id);
        showToast(t("{0} video(s) imported", res.created.length));
      }
    } catch (err) {
      showToast((err as Error).message);
    }
  };

  const handleAddPath = async () => {
    const trimmed = folderInput.trim();
    if (!trimmed) return;
    try {
      const res = await api.addLocalPaths([trimmed], settings, false);
      applyIncomingJobs(res.jobs);
      if (res.created_ids.length > 0) {
        setSelectedJobId(res.created_ids[0]);
      }
      setFolderInput("");
      setPathDrawerOpen(false);
      showToast(t("{0} video(s) loaded", res.created_ids.length));
    } catch (err) {
      showToast((err as Error).message);
    }
  };

  const handleGenerateVersion = async (jobIds: string[] | null) => {
    if (!activePackReady) {
      setModelModalOpen(true);
      return;
    }
    const runCfg = buildRunSettings();
    try {
      if (
        selectedJob &&
        jobIds &&
        jobIds.length === 1 &&
        jobIds[0] === selectedJob.id &&
        hasZoneEdits &&
        editedSpec
      ) {
        const res = await api.recolorJob(selectedJob.id, editedSpec, runCfg);
        applyIncomingJobs(res.jobs);
      } else {
        const res = await api.startJobs(jobIds, runCfg);
        applyIncomingJobs(res.jobs);
      }
      setSettings((s) => ({ ...s, run_label: "" }));
    } catch (err) {
      const e = err as Error & { code?: string };
      if (e.code === "MODELS_MISSING" || e.code === "RUNTIMES_MISSING") {
        setModelModalOpen(true);
      }
      showToast(e.message);
    }
  };

  const handleRescanZones = async () => {
    if (!selectedJob || rescanningJobId) return;
    setRescanningJobId(selectedJob.id);
    try {
      const res = await api.rescanZones(selectedJob.id);
      applyIncomingJobs(res.jobs);
      if (res.job.scene_spec) {
        setPreRefineSpec(null);
        setEditedSpec(JSON.parse(JSON.stringify(res.job.scene_spec)));
        setZonesOpen(true);
        showToast(
          t(
            "{0} image zones freshly detected from B&W photo",
            res.job.scene_spec.zones.length
          )
        );
      }
    } catch (err) {
      showToast((err as Error).message);
    } finally {
      setRescanningJobId(null);
    }
  };

  const handleRefineZones = async (
    targetIndices?: number[],
    overrideDirective?: string
  ) => {
    if (!selectedJob || !editedSpec || refiningZones) return;
    const dir = (overrideDirective ?? zoneDirective).trim();
    const indices =
      targetIndices ??
      Array.from(modifiedZoneIndices.values()).sort((a, b) => a - b);
    if (indices.length === 0 && !dir) return;

    const snapshotBefore: SceneSpec = JSON.parse(JSON.stringify(editedSpec));
    setRefiningZones(true);
    try {
      const res = await api.refineZones(selectedJob.id, editedSpec, indices, dir);
      setPreRefineSpec(snapshotBefore);
      setEditedSpec(res.scene_spec);
      if (overrideDirective === undefined && dir) {
        setZoneDirective("");
      }
      showToast(
        dir
          ? t("AI style applied to image zones")
          : indices.length === 1
          ? t("Zone description refined with AI")
          : t("{0} zone edits refined with AI", indices.length)
      );
    } catch (err) {
      showToast((err as Error).message);
    } finally {
      setRefiningZones(false);
    }
  };

  const handleDeleteOutput = async (outputId: string) => {
    if (!selectedJob) return;
    try {
      const res = await api.deleteOutputVersion(selectedJob.id, outputId);
      applyIncomingJobs(res.jobs);
    } catch (err) {
      showToast((err as Error).message);
    }
  };

  const handleAdoptSettings = (out: OutputVersion) => {
    const s = out.settings;
    setSettings({
      ...DEFAULT_SETTINGS,
      backend: (out.backend === "fibo2" ? "fibo2" : "flux3") as
        | "flux3"
        | "fibo2",
      quant: (s?.quant || "q6") as "q6" | "q4",
      upscale: (out.upscale_mode ?? s?.upscale ?? null) as UpscaleMode,
      stabilization: (out.stabilization_mode ??
        s?.stabilization ??
        "off") as StabilizationMode,
      target_fps: out.target_fps ?? s?.target_fps ?? null,
      roi: null,
      preview_mode: false,
      keep_border: Boolean(s?.keep_border),
      preserve_audio: s?.preserve_audio ?? true,
      use_pup: s?.use_pup ?? true,
      seed: out.seed_used,
      chroma_gain: s?.chroma_gain ?? 1.1,
      keyframe_interval: s?.keyframe_interval ?? 24,
      scene_detect: s?.scene_detect ?? true,
      deflicker: s?.deflicker ?? true,
      temporal_denoise: s?.temporal_denoise ?? true,
      deinterlace: Boolean(s?.deinterlace),
      trim_start: out.is_preview ? 0 : s?.trim_start ?? 0,
      trim_end: out.is_preview ? null : s?.trim_end ?? null,
      force_refresh: false,
      max_retries: s?.max_retries ?? 2,
      run_label: "",
    });
    if (out.roi) {
      setActiveRoi(out.roi);
    }
    if (out.scene_spec) {
      setEditedSpec(JSON.parse(JSON.stringify(out.scene_spec)));
    }
    setAutoSeed(false);
    showToast(t("Loaded parameters & zones from V{0}", out.version_num));
  };

  const handleExport = async () => {
    if (!selectedJob || !selectedOutput) return;
    try {
      const res = await api.exportJob(
        selectedJob.id,
        selectedOutput.output_id,
        previewRes,
        true
      );
      showToast(t("Exported: {0}", res.exported_path));
    } catch (err) {
      showToast((err as Error).message);
    }
  };

  const anyJobBusy = useMemo(
    () => jobs.some((j) => j.status === "running" || j.status === "queued"),
    [jobs]
  );

  useEffect(() => {
    if (!anyJobBusy) return;
    setNowSec(Date.now() / 1000);
    const id = window.setInterval(() => {
      setNowSec(Date.now() / 1000);
    }, 1000);
    // Safety-net sync every 3s during long renders so a transient SSE hiccup or sleep never hides a finished take
    const syncId = window.setInterval(() => {
      api.getJobs().then((res) => applyIncomingJobs(res.jobs)).catch(() => {});
    }, 3000);
    return () => {
      window.clearInterval(id);
      window.clearInterval(syncId);
    };
  }, [anyJobBusy]);

  const estimatedRunSec = useMemo(
    () => estimateSettingsSeconds(timingProfile, settings, selectedJob),
    [timingProfile, settings, selectedJob]
  );

  const estimatedPreviewSec = useMemo(
    () =>
      estimateSettingsSeconds(timingProfile, settings, selectedJob, {
        roi: activeRoi,
        previewSec: 1.5,
      }),
    [timingProfile, settings, selectedJob, activeRoi]
  );

  const selectedLiveEtaSec = useMemo(
    () => (selectedJob ? computeLiveJobEta(selectedJob, nowSec) : null),
    [selectedJob, nowSec]
  );

  const selectedElapsedSec = useMemo(() => {
    if (
      !selectedJob ||
      selectedJob.status !== "running" ||
      !selectedJob.started_at
    )
      return null;
    return Math.max(0, Math.floor(nowSec - selectedJob.started_at));
  }, [selectedJob, nowSec]);

  const estimatedRefineSec = useMemo(() => {
    if (!timingProfile) return 4;
    return Math.max(
      3,
      Math.round(
        Math.min(
          timingProfile.stage2_vlm * 0.5,
          Math.max(3.5, timingProfile.stage4_critic * 1.25)
        )
      )
    );
  }, [timingProfile]);

  const nextVerNum =
    selectedJob?.next_version_num || selectedJobOutputs.length + 1;
  const shortLocale = formatLocaleShortCode(locale);
  const isMac = system?.os_name?.toLowerCase().includes("mac");

  return (
    <I18nProvider locale={locale} setLocale={handleLocaleChange}>
      <div className="app-shell">
        {/* Slim 40px Precision Workstation Toolbar */}
        <header className="toolbar">
          <div className="toolbar-left">
            <div className="brand-mark">
              <SplitFilmMark />
              <span>RestoreVideo</span>
            </div>
            {system && (
              <>
                <div className="brand-divider" />
                <span className="hw-readout">
                  {system.gpu_name.replace("NVIDIA GeForce ", "")} ·{" "}
                  {system.gpu_backend}
                </span>
              </>
            )}
          </div>

          <div className="toolbar-center">
            <div className="seg-track">
              <button
                className={`seg-item ${viewMode === "split" ? "active" : ""}`}
                disabled={!selectedOutput}
                onClick={() => setViewMode("split")}
              >
                <span>{t("Split")}</span>
                <span className="kbd-hint">1</span>
              </button>
              <button
                className={`seg-item ${viewMode === "side" ? "active" : ""}`}
                disabled={!selectedOutput}
                onClick={() => setViewMode("side")}
              >
                <span>{t("2-Up")}</span>
                <span className="kbd-hint">2</span>
              </button>
              <button
                className={`seg-item ${viewMode === "after" ? "active" : ""}`}
                onClick={() => setViewMode("after")}
              >
                <span>{selectedOutput ? t("Result") : t("Source")}</span>
                <span className="kbd-hint">3</span>
              </button>
              <button
                className={`seg-item ${
                  viewMode === "luminance" ? "active" : ""
                }`}
                disabled={
                  !(
                    selectedOutput?.mastered_gray_url ||
                    selectedJob?.mastered_gray_url
                  )
                }
                onClick={() => setViewMode("luminance")}
              >
                <span>{t("Luminance L*")}</span>
                <span className="kbd-hint">4</span>
              </button>
              <button
                className={`seg-item ${
                  viewMode === "diagnostic" ? "active" : ""
                }`}
                disabled={!selectedOutput?.diagnostic_url}
                onClick={() => setViewMode("diagnostic")}
              >
                <span>{t("300% Audit")}</span>
                <span className="kbd-hint">5</span>
              </button>
            </div>
          </div>

          <div className="toolbar-right">
            <div className="seg-track mono">
              {(["fit", 1, 2, 3] as const).map((z) => (
                <button
                  key={String(z)}
                  className={`seg-item ${zoom === z ? "active" : ""}`}
                  onClick={() => setZoom(z)}
                >
                  {z === "fit" ? t("Fit") : `${z * 100}%`}
                </button>
              ))}
            </div>

            {/* 25-Language Instant Picker */}
            <div className="lang-picker-wrap" ref={langMenuRef}>
              <button
                type="button"
                className={`lang-btn ${langMenuOpen ? "active" : ""}`}
                title={t("Language")}
                aria-label={t("Language")}
                onClick={() => setLangMenuOpen((o) => !o)}
              >
                <Globe size={12} />
                <span>{shortLocale}</span>
              </button>

              {langMenuOpen && (
                <div className="lang-popover" role="menu">
                  <div className="lang-popover-head">{t("Language")}</div>
                  {AVAILABLE_LOCALES.map((loc) => {
                    const selected = loc.code === locale;
                    return (
                      <button
                        key={loc.code}
                        type="button"
                        role="menuitemradio"
                        aria-checked={selected}
                        className={`lang-option ${selected ? "selected" : ""}`}
                        onClick={() => {
                          handleLocaleChange(loc.code);
                          setLangMenuOpen(false);
                        }}
                      >
                        <span>{loc.name}</span>
                        <span className="lang-code-badge">{loc.shortCode}</span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            <button
              className="engine-status-btn"
              onClick={() => setModelModalOpen(true)}
            >
              <span
                className={`led ${
                  download?.active ? "busy" : activePackReady ? "ok" : "warn"
                }`}
              />
              <span>
                {download?.active
                  ? t("Download {0}%", download.percent.toFixed(0))
                  : activePackReady
                  ? t("Models")
                  : t("Get Models")}
              </span>
            </button>
          </div>
        </header>

        {/* Main 3-Column Darkroom Workstation */}
        <div className="workstation-grid">
          {/* LEFT PANE: Video Source Catalog */}
          <aside
            className="catalog-pane"
            onDragOver={(e) => {
              e.preventDefault();
              setDraggingCatalog(true);
            }}
            onDragLeave={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node)) {
                setDraggingCatalog(false);
              }
            }}
            onDrop={(e) => {
              e.preventDefault();
              setDraggingCatalog(false);
              handleUploadFiles(Array.from(e.dataTransfer.files || []));
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept="video/*,.mp4,.mov,.mkv,.avi,.webm,.m4v,.wmv"
              style={{ display: "none" }}
              onChange={(e) => {
                handleUploadFiles(Array.from(e.target.files || []));
                e.target.value = "";
              }}
            />

            <div className="pane-header">
              <span className="pane-title">
                {t("Source")} <span className="pane-count">{jobs.length}</span>
              </span>
              <div className="header-actions">
                <button
                  className="tool-btn"
                  onClick={() => fileInputRef.current?.click()}
                  title={t("Import video files")}
                >
                  <Plus size={12} /> {t("File")}
                </button>
                <button
                  className={`tool-btn ${pathDrawerOpen ? "active" : ""}`}
                  onClick={() => setPathDrawerOpen((o) => !o)}
                  title={t("Open local folder path")}
                >
                  <FolderOpen size={12} />
                </button>
              </div>
            </div>

            {pathDrawerOpen && (
              <div className="path-drawer">
                <input
                  className="field-input"
                  placeholder={t("Folder or video path …")}
                  value={folderInput}
                  autoFocus
                  onChange={(e) => setFolderInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") handleAddPath();
                    if (e.key === "Escape") setPathDrawerOpen(false);
                  }}
                />
                <button className="tool-btn" onClick={handleAddPath}>
                  {t("Open")}
                </button>
              </div>
            )}

            <div className="catalog-list">
              {jobs.map((j) => {
                const outs =
                  j.outputs && j.outputs.length > 0
                    ? j.outputs
                    : j.variants || [];
                const srcThumb = resolveMediaUrl(j.poster_url);
                const isBusy = j.status === "running" || j.status === "queued";
                const rowEta = isBusy ? computeLiveJobEta(j, nowSec) : null;

                return (
                  <div
                    key={j.id}
                    className={`catalog-row ${
                      selectedJob?.id === j.id ? "selected" : ""
                    }`}
                    onClick={() => setSelectedJobId(j.id)}
                  >
                    <div className="source-thumb-wrap">
                      {srcThumb ? (
                        <img
                          className="source-thumb"
                          src={srcThumb}
                          alt={j.filename}
                        />
                      ) : (
                        <div className="source-thumb" />
                      )}
                      <span className="source-dur-badge">
                        {formatCatalogDuration(j.duration_sec)}
                      </span>
                    </div>

                    <div className="catalog-meta">
                      <div className="catalog-name" title={j.filename}>
                        {j.filename}
                      </div>
                      <div className="catalog-sub">
                        <span>
                          {j.raw_width || j.width}×{j.raw_height || j.height} ·{" "}
                          {Math.round(j.fps || 24)}p
                        </span>
                        <span
                          className={`take-counter ${
                            outs.length >= 2 ? "has-multi" : ""
                          }`}
                        >
                          {isBusy
                            ? `V${j.next_version_num || outs.length + 1} · ${
                                j.status === "queued"
                                  ? t("Queued")
                                  : `${j.progress.toFixed(0)}%`
                              }${
                                rowEta ? ` · ${formatShortDuration(rowEta)}` : ""
                              }`
                            : outs.length === 1
                            ? t("{0} take", outs.length)
                            : t("{0} takes", outs.length)}
                        </span>
                      </div>
                      {isBusy && (
                        <div className="row-progress">
                          <div
                            className="row-progress-fill"
                            style={{ width: `${j.progress}%` }}
                          />
                        </div>
                      )}
                    </div>

                    <button
                      className="row-remove"
                      title={t("Remove from catalog")}
                      onClick={(e) => {
                        e.stopPropagation();
                        api
                          .deleteJob(j.id)
                          .then((r) => applyIncomingJobs(r.jobs));
                      }}
                    >
                      <X size={12} />
                    </button>
                  </div>
                );
              })}
            </div>

            {draggingCatalog && (
              <div className="drop-overlay">
                <Upload size={18} />
                <span>{t("Drop videos here")}</span>
              </div>
            )}
          </aside>

          {/* CENTER PANE: Synchronized Video Loupe + Transport Bar + Takes Filmstrip */}
          <VideoSplitCanvas
            job={selectedJob}
            outputs={selectedJobOutputs}
            selectedOutput={selectedOutput}
            onSelectOutput={(oid) => {
              if (!selectedJob) return;
              setSelectedOutputByJob((m) => ({ ...m, [selectedJob.id]: oid }));
            }}
            compareSource={compareSource}
            onChangeCompareSource={(src) => {
              if (!selectedJob) return;
              setCompareSourceByJob((m) => ({ ...m, [selectedJob.id]: src }));
            }}
            onDeleteOutput={handleDeleteOutput}
            onAdoptSettings={handleAdoptSettings}
            viewMode={viewMode}
            onChangeViewMode={setViewMode}
            zoom={zoom}
            onZoomChange={setZoom}
            previewRes={previewRes}
            roi={activeRoi}
            onChangeRoi={setActiveRoi}
            onPlayheadChange={setPlayheadSec}
            upscaleTargetMode={settings.upscale}
            liveEtaText={
              selectedLiveEtaSec ? formatShortDuration(selectedLiveEtaSec) : ""
            }
            onDropFiles={handleUploadFiles}
          />

          {/* RIGHT PANE: Tactile Development Inspector */}
          <aside className="inspector-pane">
            <div className="pane-header">
              <span className="pane-title">{t("Develop")}</span>
              {selectedJob && (
                <span
                  className="mono"
                  style={{ fontSize: 11, color: "var(--text-mid)" }}
                >
                  {t("Target → V{0}", nextVerNum)}
                </span>
              )}
            </div>

            {/* Visible Dismissible Error Strip (never silently swallowed when older takes exist!) */}
            {selectedJob && selectedJob.error && (
              <div className="job-error-strip">
                <span className="job-error-text">{selectedJob.error}</span>
                <button
                  className="tool-btn"
                  style={{ height: 20, padding: "0 5px", flexShrink: 0 }}
                  title={t("Cancel")}
                  onClick={() =>
                    api
                      .clearJobError(selectedJob.id)
                      .then((r) => applyIncomingJobs(r.jobs))
                      .catch(() => {})
                  }
                >
                  <X size={11} />
                </button>
              </div>
            )}

            {/* Active Render Strip */}
            {selectedJob &&
              (selectedJob.status === "running" ||
                selectedJob.status === "queued") && (
                <div className="active-job-strip">
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      fontSize: 11.5,
                    }}
                  >
                    <span style={{ fontWeight: 500 }}>
                      {selectedJob.status === "queued"
                        ? t("Queued V{0}", nextVerNum)
                        : t("Developing V{0} …", nextVerNum)}
                    </span>
                    <span
                      className="mono"
                      style={{ fontSize: 11, color: "var(--text-mid)" }}
                    >
                      {selectedElapsedSec !== null
                        ? `${formatShortDuration(selectedElapsedSec, false)} · `
                        : ""}
                      {selectedLiveEtaSec !== null
                        ? `ETA ${formatShortDuration(selectedLiveEtaSec)}`
                        : `${selectedJob.progress.toFixed(0)}%`}
                    </span>
                  </div>
                  <div className="strip-track">
                    <div
                      className="strip-fill"
                      style={{ width: `${selectedJob.progress}%` }}
                    />
                  </div>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 8,
                    }}
                  >
                    <span
                      style={{
                        fontSize: 11,
                        color: "var(--text-lo)",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {translateBackendMessage(t, selectedJob.message)}
                    </span>
                    <button
                      className="btn-stop"
                      onClick={() =>
                        api
                          .cancelJob(selectedJob.id)
                          .then((r) => applyIncomingJobs(r.jobs))
                      }
                    >
                      <Square size={10} /> {t("Stop")}
                    </button>
                  </div>
                </div>
              )}

            <div className="inspector-body">
              {/* Section 1: Color Engine */}
              <div className="insp-section">
                <div className="insp-head">
                  <span className="insp-label">{t("Color Engine")}</span>
                  <span
                    className="insp-value"
                    title={
                      timingProfile?.source === "calibrated"
                        ? t(
                            "Self-calibrated from {0} local runs",
                            timingProfile.samples_recorded
                          )
                        : t("Hardware baseline estimate for this configuration")
                    }
                  >
                    {settings.backend === "flux3"
                      ? t("16 Steps")
                      : t("4 Steps")}
                    {estimatedRunSec !== null
                      ? ` · ${formatShortDuration(estimatedRunSec)}`
                      : ""}
                  </span>
                </div>

                <div className="seg-track full cols-2">
                  <button
                    className={`seg-item ${
                      settings.backend === "flux3" ? "active" : ""
                    }`}
                    onClick={() =>
                      setSettings((s) => ({
                        ...s,
                        backend: "flux3",
                        quant: "q6",
                      }))
                    }
                  >
                    FLUX.3 Q6
                  </button>
                  <button
                    className={`seg-item ${
                      settings.backend === "fibo2" ? "active" : ""
                    }`}
                    onClick={() =>
                      setSettings((s) => ({ ...s, backend: "fibo2" }))
                    }
                  >
                    Fibo 2.0 Turbo
                  </button>
                </div>

                <div className="engine-caption">
                  {settings.backend === "flux3"
                    ? t(
                        "Neutral archival color rendition, natural daylight & accurate skin tones."
                      )
                    : t(
                        "Fast 4-step synthesis with warmer vintage film character."
                      )}
                </div>

                {settings.backend === "flux3" && (
                  <div className="param-row">
                    <span className="param-name">
                      {t("9B Prompt Upsampler")}
                    </span>
                    <button
                      className={`toggle ${settings.use_pup ? "on" : ""}`}
                      onClick={() =>
                        setSettings((s) => ({ ...s, use_pup: !s.use_pup }))
                      }
                    />
                  </div>
                )}
              </div>

              {/* Section 2: OKLab Chroma Density */}
              <div className="insp-section">
                <div className="insp-head">
                  <span className="insp-label">{t("OKLab Chroma Density")}</span>
                  <span className="insp-value">
                    {settings.chroma_gain.toFixed(2)}×
                  </span>
                </div>

                <input
                  type="range"
                  className="range-slider"
                  min={0.65}
                  max={1.65}
                  step={0.05}
                  value={settings.chroma_gain}
                  onChange={(e) =>
                    setSettings((s) => ({
                      ...s,
                      chroma_gain: parseFloat(e.target.value),
                    }))
                  }
                />

                <div className="preset-ticks mono">
                  {CHROMA_TICKS.map((tk) => (
                    <button
                      key={tk.label}
                      className={`tick-btn ${
                        Math.abs(settings.chroma_gain - tk.val) < 0.04
                          ? "active"
                          : ""
                      }`}
                      onClick={() =>
                        setSettings((s) => ({ ...s, chroma_gain: tk.val }))
                      }
                    >
                      {tk.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Section 3: Temporal & Film Restoration (Video-Specific Controls) */}
              <div className="insp-section">
                <div className="insp-head">
                  <span className="insp-label">
                    {t("Temporal & Film Restoration")}
                  </span>
                  {selectedJob && (
                    <span className="insp-value">
                      {estimateKeyframes(
                        selectedJob.frame_count || 48,
                        settings.keyframe_interval
                      )}{" "}
                      KF
                    </span>
                  )}
                </div>

                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 5,
                  }}
                >
                  <span className="param-name" style={{ fontSize: 11 }}>
                    {t("Anchor Keyframe Interval")}
                  </span>
                  <div className="seg-track full cols-5 mono">
                    {[
                      { label: t("Shot"), val: 0 },
                      { label: "48f", val: 48 },
                      { label: "24f", val: 24 },
                      { label: "12f", val: 12 },
                      { label: t("All"), val: 1 },
                    ].map((opt) => (
                      <button
                        key={opt.val}
                        className={`seg-item ${
                          settings.keyframe_interval === opt.val ? "active" : ""
                        }`}
                        style={{ padding: "0 4px", fontSize: 10.5 }}
                        onClick={() =>
                          setSettings((s) => ({
                            ...s,
                            keyframe_interval: opt.val,
                          }))
                        }
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 5,
                  }}
                >
                  <span className="param-name" style={{ fontSize: 11 }}>
                    {t("Video Stabilization")}
                  </span>
                  <div className="seg-track full cols-4">
                    {STAB_OPTIONS.map((opt) => (
                      <button
                        key={opt.val}
                        className={`seg-item ${
                          settings.stabilization === opt.val ? "active" : ""
                        }`}
                        style={{ padding: "0 4px", fontSize: 10.5 }}
                        onClick={() =>
                          setSettings((s) => ({
                            ...s,
                            stabilization: opt.val,
                          }))
                        }
                      >
                        {t(opt.label)}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="param-row">
                  <span className="param-name">{t("Temporal Deflicker")}</span>
                  <button
                    className={`toggle ${settings.deflicker ? "on" : ""}`}
                    onClick={() =>
                      setSettings((s) => ({ ...s, deflicker: !s.deflicker }))
                    }
                  />
                </div>

                <div className="param-row">
                  <span className="param-name">
                    {t("Temporal Denoise & Dust")}
                  </span>
                  <button
                    className={`toggle ${
                      settings.temporal_denoise ? "on" : ""
                    }`}
                    onClick={() =>
                      setSettings((s) => ({
                        ...s,
                        temporal_denoise: !s.temporal_denoise,
                      }))
                    }
                  />
                </div>

                <div className="param-row">
                  <span className="param-name">{t("Scene-Cut Detection")}</span>
                  <button
                    className={`toggle ${settings.scene_detect ? "on" : ""}`}
                    onClick={() =>
                      setSettings((s) => ({
                        ...s,
                        scene_detect: !s.scene_detect,
                      }))
                    }
                  />
                </div>

                <div className="param-row">
                  <span className="param-name">
                    {t("Deinterlace (VHS / TV)")}
                  </span>
                  <button
                    className={`toggle ${settings.deinterlace ? "on" : ""}`}
                    onClick={() =>
                      setSettings((s) => ({
                        ...s,
                        deinterlace: !s.deinterlace,
                      }))
                    }
                  />
                </div>

                {selectedJob && selectedJob.duration_sec > 2 && (
                  <div
                    style={{
                      display: "flex",
                      flexDirection: "column",
                      gap: 4,
                    }}
                  >
                    <span className="param-name" style={{ fontSize: 11 }}>
                      {t("Clip Trim (s)")}
                    </span>
                    <div className="trim-row">
                      <input
                        type="number"
                        step={0.5}
                        min={0}
                        max={selectedJob.duration_sec}
                        className="field-input mono"
                        value={settings.trim_start}
                        onChange={(e) =>
                          setSettings((s) => ({
                            ...s,
                            trim_start: Math.max(
                              0,
                              parseFloat(e.target.value || "0") || 0
                            ),
                          }))
                        }
                      />
                      <span
                        className="mono"
                        style={{ color: "var(--text-lo)", fontSize: 10 }}
                      >
                        –
                      </span>
                      <input
                        type="number"
                        step={0.5}
                        min={0}
                        max={selectedJob.duration_sec}
                        placeholder={t("End")}
                        className="field-input mono"
                        value={settings.trim_end ?? ""}
                        onChange={(e) => {
                          const v = e.target.value.trim();
                          setSettings((s) => ({
                            ...s,
                            trim_end: v === "" ? null : Math.max(0, parseFloat(v) || 0),
                          }));
                        }}
                      />
                    </div>
                  </div>
                )}
              </div>

              {/* Section 3b: Super-Resolution (2x / 4x / 1440p / 4K) & Frame Generation (24–120 fps) */}
              <div className="insp-section">
                <div className="insp-head">
                  <span className="insp-label">{t("Upscaling & Frame Gen")}</span>
                  {selectedJob && (
                    <span className="insp-value">
                      {(() => {
                        const dims = computePreviewTargetDims(
                          selectedJob.raw_width || selectedJob.width || 960,
                          selectedJob.raw_height || selectedJob.height || 720,
                          settings.upscale
                        );
                        const outF =
                          settings.target_fps &&
                          settings.target_fps > (selectedJob.fps || 24) + 0.25
                            ? settings.target_fps
                            : Math.round(selectedJob.fps || 24);
                        return `${dims.w}×${dims.h} · ${outF}p`;
                      })()}
                    </span>
                  )}
                </div>

                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 5,
                  }}
                >
                  <span className="param-name" style={{ fontSize: 11 }}>
                    {t("Super-Resolution (RealESRGAN 4×)")}
                  </span>
                  <div className="seg-track full cols-5 mono">
                    {UPSCALE_OPTIONS.map((opt) => (
                      <button
                        key={opt.label}
                        className={`seg-item ${
                          settings.upscale === opt.val ? "active" : ""
                        }`}
                        style={{ padding: "0 3px", fontSize: 10.5 }}
                        onClick={() =>
                          setSettings((s) => ({ ...s, upscale: opt.val }))
                        }
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                  {settings.upscale && system && !system.realesrgan_ready && (
                    <button
                      type="button"
                      className="roi-hint-link"
                      onClick={() => setModelModalOpen(true)}
                    >
                      {t("Install RealESRGAN 4× in Models to enable upscaling")}
                    </button>
                  )}
                </div>

                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 5,
                  }}
                >
                  <div className="insp-head">
                    <span className="param-name" style={{ fontSize: 11 }}>
                      {t("Frame Generation (Target FPS)")}
                    </span>
                    <span
                      className="mono"
                      style={{ fontSize: 10, color: "var(--text-lo)" }}
                    >
                      {system?.rife_ready ? "RIFE v4.6" : "Optical Flow"}
                    </span>
                  </div>
                  <div className="seg-track full cols-6 mono">
                    {TARGET_FPS_OPTIONS.map((fpsVal) => {
                      const srcFps = selectedJob?.fps || 24;
                      const isDisabled =
                        fpsVal !== null && fpsVal <= srcFps + 0.25;
                      const isActive =
                        fpsVal === null
                          ? settings.target_fps === null ||
                            settings.target_fps <= srcFps + 0.25
                          : settings.target_fps === fpsVal;
                      return (
                        <button
                          key={fpsVal === null ? "orig" : String(fpsVal)}
                          disabled={isDisabled}
                          className={`seg-item ${isActive ? "active" : ""}`}
                          style={{ padding: "0 2px", fontSize: 10 }}
                          onClick={() =>
                            setSettings((s) => ({ ...s, target_fps: fpsVal }))
                          }
                        >
                          {fpsVal === null ? t("Orig") : String(fpsVal)}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Section 4: Seed & Geometry */}
              <div className="insp-section">
                <div className="insp-head">
                  <span className="insp-label">{t("Seed & Geometry")}</span>
                </div>

                <div className="seed-bar">
                  <div className="seg-track">
                    <button
                      className={`seg-item ${autoSeed ? "active" : ""}`}
                      onClick={() => setAutoSeed(true)}
                    >
                      {t("Auto")}
                    </button>
                    <button
                      className={`seg-item ${!autoSeed ? "active" : ""}`}
                      onClick={() => setAutoSeed(false)}
                    >
                      {t("Fixed")}
                    </button>
                  </div>

                  <input
                    type="number"
                    className="field-input mono"
                    value={settings.seed}
                    disabled={autoSeed}
                    onChange={(e) =>
                      setSettings((s) => ({
                        ...s,
                        seed: parseInt(e.target.value || "42", 10) || 42,
                      }))
                    }
                  />

                  <button
                    className="tool-btn"
                    style={{ height: 26 }}
                    title={t("Roll random seed")}
                    onClick={() => {
                      setAutoSeed(false);
                      setSettings((s) => ({
                        ...s,
                        seed: rollRandomSeed(s.seed),
                      }));
                    }}
                  >
                    <Dices size={13} />
                  </button>
                </div>

                <div className="param-row">
                  <span className="param-name">
                    {t("Keep black bars / border")}
                  </span>
                  <button
                    className={`toggle ${settings.keep_border ? "on" : ""}`}
                    onClick={() =>
                      setSettings((s) => ({
                        ...s,
                        keep_border: !s.keep_border,
                      }))
                    }
                  />
                </div>

                <div className="param-row">
                  <span className="param-name">{t("Preserve Audio Track")}</span>
                  <button
                    className={`toggle ${settings.preserve_audio ? "on" : ""}`}
                    onClick={() =>
                      setSettings((s) => ({
                        ...s,
                        preserve_audio: !s.preserve_audio,
                      }))
                    }
                  />
                </div>

                <div
                  className="param-row"
                  title={t(
                    "Allows darkening/lightening surfaces (e.g. deep skin tones or dark paint) while preserving every original pore & crease"
                  )}
                >
                  <span className="param-name">
                    {t("Tonal Recolor (Albedo)")}
                    {zoneRequestsAlbedo && !settings.allow_albedo_shift
                      ? " · Auto"
                      : ""}
                  </span>
                  <button
                    className={`toggle ${effectiveAlbedoShift ? "on" : ""}`}
                    onClick={() =>
                      setSettings((s) => ({
                        ...s,
                        allow_albedo_shift: !effectiveAlbedoShift,
                      }))
                    }
                  />
                </div>

                <input
                  className="field-input"
                  placeholder={t("Label for V{0} (optional) …", nextVerNum)}
                  value={settings.run_label}
                  onChange={(e) =>
                    setSettings((s) => ({ ...s, run_label: e.target.value }))
                  }
                />
              </div>

              {/* Section 5: Interactive Zone Palette + AI Colorist Helper */}
              {selectedJob && (
                <div className="insp-section">
                  <button
                    className="section-toggle"
                    onClick={() => setZonesOpen((o) => !o)}
                  >
                    <span className="insp-label">
                      {t("Zone Palette")}
                      {editedSpec ? ` (${editedSpec.zones.length})` : ""}
                    </span>
                    <span
                      style={{
                        display: "inline-flex",
                        alignItems: "center",
                        gap: 8,
                      }}
                    >
                      {hasZoneEdits && (
                        <span
                          className="mono"
                          style={{ fontSize: 10, color: "var(--signal-amber)" }}
                        >
                          {t("{0} edited", modifiedZoneIndices.size)}
                        </span>
                      )}
                      {zonesOpen ? (
                        <ChevronUp size={13} color="var(--text-lo)" />
                      ) : (
                        <ChevronDown size={13} color="var(--text-lo)" />
                      )}
                    </span>
                  </button>

                  {zonesOpen && (
                    <div className="zone-stack">
                      <div className="zone-toolbar">
                        <button
                          className="tool-btn"
                          disabled={
                            Boolean(rescanningJobId) ||
                            refiningZones ||
                            selectedJob.status === "running" ||
                            selectedJob.status === "queued"
                          }
                          title={t(
                            "Re-run Qwen3-VL scene AI on the original B&W photo to freshly detect zones"
                          )}
                          onClick={handleRescanZones}
                        >
                          {rescanningJobId === selectedJob.id ? (
                            <>
                              <Loader2 size={11} className="spin" />
                              <span>{t("Analyzing B&W photo …")}</span>
                            </>
                          ) : (
                            <>
                              <RefreshCw size={11} />
                              <span>
                                {editedSpec
                                  ? t("Rescan Zones")
                                  : t("Detect Zones")}
                                {timingProfile
                                  ? ` · ${formatShortDuration(
                                      timingProfile.stage2_vlm
                                    )}`
                                  : ""}
                              </span>
                            </>
                          )}
                        </button>

                        <div
                          style={{
                            display: "inline-flex",
                            alignItems: "center",
                            gap: 4,
                          }}
                        >
                          {preRefineSpec && (
                            <button
                              className="tool-btn"
                              disabled={refiningZones}
                              title={t("Undo last AI refinement")}
                              onClick={() => {
                                setEditedSpec(preRefineSpec);
                                setPreRefineSpec(null);
                              }}
                            >
                              <span>{t("AI Undo")}</span>
                            </button>
                          )}

                          {hasZoneEdits && selectedJob.scene_spec && (
                            <button
                              className="tool-btn"
                              disabled={refiningZones}
                              title={t(
                                "Reset all zones to original scene analysis"
                              )}
                              onClick={() => {
                                if (!selectedJob.scene_spec) return;
                                setPreRefineSpec(null);
                                setEditedSpec(
                                  JSON.parse(
                                    JSON.stringify(selectedJob.scene_spec)
                                  )
                                );
                              }}
                            >
                              <RotateCcw size={11} />
                              <span>{t("Reset")}</span>
                            </button>
                          )}
                        </div>
                      </div>

                      {editedSpec && (
                        <div className="zone-ai-box">
                          <button
                            className={`zone-ai-btn ${
                              modifiedZoneIndices.size > 0 ||
                              zoneDirective.trim().length > 0
                                ? "ready"
                                : ""
                            }`}
                            disabled={
                              refiningZones ||
                              Boolean(rescanningJobId) ||
                              (modifiedZoneIndices.size === 0 &&
                                zoneDirective.trim().length === 0)
                            }
                            onClick={() => handleRefineZones()}
                          >
                            {refiningZones ? (
                              <>
                                <span
                                  style={{
                                    display: "inline-flex",
                                    alignItems: "center",
                                    gap: 6,
                                  }}
                                >
                                  <Loader2 size={11} className="spin" />
                                  <span>{t("AI refining zones …")}</span>
                                </span>
                                <span className="zone-ai-eta mono">
                                  {formatShortDuration(estimatedRefineSec)}
                                </span>
                              </>
                            ) : (
                              <>
                                <span>
                                  {zoneDirective.trim()
                                    ? t("Apply AI Directive")
                                    : modifiedZoneIndices.size > 0
                                    ? t(
                                        "Refine Edits with AI ({0})",
                                        modifiedZoneIndices.size
                                      )
                                    : t("Refine Edits with AI")}
                                </span>
                                <span className="zone-ai-eta mono">
                                  {formatShortDuration(estimatedRefineSec)}
                                </span>
                              </>
                            )}
                          </button>

                          <input
                            className="field-input zone-ai-input"
                            spellCheck={false}
                            disabled={
                              refiningZones || Boolean(rescanningJobId)
                            }
                            placeholder={t(
                              "Or style directive (e.g. Cyberpunk Neon, Autumn) …"
                            )}
                            value={zoneDirective}
                            onChange={(e) => setZoneDirective(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === "Enter" && zoneDirective.trim()) {
                                e.preventDefault();
                                handleRefineZones();
                              }
                            }}
                          />
                        </div>
                      )}

                      {!editedSpec ? (
                        <div style={{ fontSize: 11, color: "var(--text-lo)" }}>
                          {t(
                            "No scene analysis yet — created automatically on first develop, or click above to detect now."
                          )}
                        </div>
                      ) : (
                        editedSpec.zones.map((z, idx) => {
                          const isMod = modifiedZoneIndices.has(idx);
                          const baseDesc =
                            selectedJob.scene_spec?.zones?.[idx]
                              ?.color_description;
                          return (
                            <div key={idx} className="zone-item">
                              <div
                                className={`zone-item-head ${
                                  isMod ? "modified" : ""
                                }`}
                              >
                                <span>{z.zone}</span>
                                <span
                                  style={{
                                    display: "inline-flex",
                                    alignItems: "center",
                                    gap: 4,
                                  }}
                                >
                                  <span className="zone-item-loc">
                                    {z.location}
                                  </span>
                                  {isMod && (
                                    <button
                                      className="zone-mini-ai-btn"
                                      disabled={refiningZones}
                                      title={t(
                                        "Refine only this zone with AI"
                                      )}
                                      onClick={() =>
                                        handleRefineZones([idx], "")
                                      }
                                    >
                                      {t("AI")}
                                    </button>
                                  )}
                                  {isMod && baseDesc !== undefined && (
                                    <button
                                      className="zone-revert-btn"
                                      title={t("Reset this zone")}
                                      onClick={() => {
                                        setEditedSpec((prev) => {
                                          if (!prev) return prev;
                                          const nextZones = [...prev.zones];
                                          nextZones[idx] = {
                                            ...nextZones[idx],
                                            color_description: baseDesc,
                                          };
                                          return { ...prev, zones: nextZones };
                                        });
                                      }}
                                    >
                                      ↺
                                    </button>
                                  )}
                                </span>
                              </div>
                              <AutoGrowTextarea
                                value={z.color_description}
                                modified={isMod}
                                onChange={(val) => {
                                  setEditedSpec((prev) => {
                                    if (!prev) return prev;
                                    const nextZones = [...prev.zones];
                                    nextZones[idx] = {
                                      ...nextZones[idx],
                                      color_description: val,
                                    };
                                    return { ...prev, zones: nextZones };
                                  });
                                }}
                              />
                            </div>
                          );
                        })
                      )}

                      {editedSpec &&
                        editedSpec.achromatic_zones &&
                        editedSpec.achromatic_zones.length > 0 && (
                          <div
                            style={{
                              marginTop: 6,
                              paddingTop: 7,
                              borderTop: "1px solid var(--line-subtle)",
                              display: "flex",
                              flexDirection: "column",
                              gap: 5,
                            }}
                          >
                            <span
                              className="insp-label"
                              style={{ fontSize: 9.5 }}
                            >
                              {t(
                                "Neutral Lock ({0} · Glass / Tires / Steam)",
                                editedSpec.achromatic_zones.length
                              )}
                            </span>
                            {editedSpec.achromatic_zones.map((az, aIdx) => (
                              <div
                                key={aIdx}
                                style={{
                                  display: "flex",
                                  alignItems: "center",
                                  justifyContent: "space-between",
                                  gap: 6,
                                  padding: "4px 7px",
                                  background: "var(--bg-canvas)",
                                  border: "1px solid var(--line-subtle)",
                                  borderRadius: "var(--r-xs)",
                                  fontSize: 11,
                                  color: "var(--text-mid)",
                                }}
                              >
                                <span
                                  style={{
                                    overflow: "hidden",
                                    textOverflow: "ellipsis",
                                    whiteSpace: "nowrap",
                                  }}
                                  title={`${az.zone}: ${az.color_description}`}
                                >
                                  {az.zone}
                                </span>
                                <button
                                  className="zone-revert-btn"
                                  title={t(
                                    "Remove neutral lock so this zone gets colorized"
                                  )}
                                  onClick={() => {
                                    setEditedSpec((prev) => {
                                      if (!prev) return prev;
                                      return {
                                        ...prev,
                                        achromatic_zones:
                                          prev.achromatic_zones.filter(
                                            (_, j) => j !== aIdx
                                          ),
                                      };
                                    });
                                  }}
                                >
                                  <X size={11} />
                                </button>
                              </div>
                            ))}
                          </div>
                        )}
                    </div>
                  )}
                </div>
              )}

              {/* Section 6: Monospace Video Telemetry */}
              {selectedOutput && (
                <div className="insp-section" style={{ borderBottom: "none" }}>
                  <div className="insp-head">
                    <span className="insp-label">
                      {t("Telemetry · V{0}", selectedOutput.version_num)}
                    </span>
                  </div>
                  <div className="telemetry-grid">
                    <div className="telemetry-cell">
                      <span className="telemetry-k">
                        {t("SSIM (Luminance L*)")}
                      </span>
                      <span className="telemetry-v">
                        {(
                          selectedOutput.fusion_metrics.ssim_luminance_ok * 100
                        ).toFixed(3)}
                        %
                      </span>
                    </div>
                    <div className="telemetry-cell">
                      <span className="telemetry-k">
                        {t("Temporal Stability")}
                      </span>
                      <span className="telemetry-v">
                        {(
                          (selectedOutput.fusion_metrics
                            .temporal_stability_score ?? 0.99) * 100
                        ).toFixed(1)}
                        %
                      </span>
                    </div>
                    <div className="telemetry-cell">
                      <span className="telemetry-k">
                        {t("Resolution & FPS")}
                      </span>
                      <span className="telemetry-v">
                        {selectedOutput.width || selectedJob?.width}×
                        {selectedOutput.height || selectedJob?.height} ·{" "}
                        {Math.round(selectedOutput.fps || selectedJob?.fps || 24)}p
                      </span>
                    </div>
                    <div className="telemetry-cell">
                      <span className="telemetry-k">
                        {selectedOutput.stabilization_metrics &&
                        selectedOutput.stabilization_mode &&
                        selectedOutput.stabilization_mode !== "off"
                          ? t("Shake Reduced")
                          : selectedOutput.upscale_metrics?.sharpness_gain_vs_bicubic
                          ? t("SR Sharpness Gain")
                          : t("Anchors / Shots")}
                      </span>
                      <span className="telemetry-v">
                        {selectedOutput.stabilization_metrics &&
                        selectedOutput.stabilization_mode &&
                        selectedOutput.stabilization_mode !== "off"
                          ? `-${selectedOutput.stabilization_metrics.shake_reduction_pct.toFixed(0)}% · ${selectedOutput.stabilization_metrics.auto_zoom_factor.toFixed(2)}×`
                          : selectedOutput.upscale_metrics?.sharpness_gain_vs_bicubic
                          ? `${selectedOutput.upscale_metrics.sharpness_gain_vs_bicubic.toFixed(1)}×`
                          : `${selectedOutput.keyframes_count ?? 1} KF / ${selectedOutput.shots_count ?? 1}`}
                      </span>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Sticky Bottom Develop & Export Dock */}
            <div className="inspector-dock">
              {duplicateExistingVersion ? (
                <div className="delta-line warn">
                  {t(
                    "Identical to V{0} — enable Auto-Seed or adjust parameters",
                    duplicateExistingVersion.version_num
                  )}
                </div>
              ) : (
                selectedOutput &&
                generatorDiffs.length > 0 && (
                  <div
                    className="delta-line"
                    title={t(
                      "Δ vs V{0}: {1}",
                      selectedOutput.version_num,
                      generatorDiffs.join(" · ")
                    )}
                  >
                    {t(
                      "Δ vs V{0}: {1}",
                      selectedOutput.version_num,
                      generatorDiffs.join(" · ")
                    )}
                  </div>
                )
              )}

              {/* Fast Selected-Area / Time-Slice Preview Button */}
              <div className="preview-dock-row">
                <button
                  className={`btn-preview ${activeRoi ? "has-roi" : ""}`}
                  disabled={
                    !selectedJob ||
                    Boolean(rescanningJobId) ||
                    refiningZones ||
                    selectedJob.status === "running" ||
                    selectedJob.status === "queued"
                  }
                  title={t(
                    "Generate a fast 1.5s preview of the selected area (or playhead slice) with all active settings"
                  )}
                  onClick={handleGeneratePreview}
                >
                  <Eye size={12} />
                  <span>
                    {activeRoi
                      ? t("Preview Area (1.5s)")
                      : t("Quick Preview (1.5s)")}
                  </span>
                  {estimatedPreviewSec !== null && (
                    <span
                      className="mono"
                      style={{ fontSize: 10.5, color: "var(--text-mid)" }}
                    >
                      {formatShortDuration(estimatedPreviewSec)}
                    </span>
                  )}
                </button>
                <button
                  className={`tool-btn ${activeRoi ? "active" : ""}`}
                  style={{ height: 30, padding: "0 8px" }}
                  disabled={!selectedJob}
                  title={t(
                    "Toggle draggable preview area box on the video frame"
                  )}
                  onClick={() => {
                    if (activeRoi) {
                      setActiveRoi(null);
                    } else {
                      setActiveRoi({ x: 0.28, y: 0.28, w: 0.44, h: 0.44 });
                      if (viewMode === "diagnostic" || viewMode === "side") {
                        setViewMode(selectedOutput ? "split" : "after");
                      }
                    }
                  }}
                >
                  <Crop size={12} />
                </button>
              </div>

              <button
                className="btn-develop"
                disabled={
                  !selectedJob ||
                  Boolean(rescanningJobId) ||
                  refiningZones ||
                  selectedJob.status === "running" ||
                  selectedJob.status === "queued"
                }
                onClick={() =>
                  selectedJob && handleGenerateVersion([selectedJob.id])
                }
              >
                <Plus size={14} />
                <span>
                  {hasZoneEdits
                    ? t("Develop Take V{0} with Zones", nextVerNum)
                    : t("Develop Take V{0}", nextVerNum)}
                </span>
                {estimatedRunSec !== null && (
                  <span className="btn-eta-dark">
                    {formatShortDuration(estimatedRunSec)}
                  </span>
                )}
              </button>

              {selectedOutput && selectedJob && (
                <div className="dock-row-2">
                  <button className="btn-outline" onClick={handleExport}>
                    {t("Export V{0} (MP4)", selectedOutput.version_num)}
                  </button>
                  <button
                    className="btn-outline"
                    onClick={() =>
                      api
                        .reveal({
                          target: "job_output",
                          job_id: selectedJob.id,
                          output_id: selectedOutput.output_id,
                          resolution: previewRes,
                        })
                        .catch((e) => showToast((e as Error).message))
                    }
                  >
                    {isMac ? t("Show in Finder") : t("Show in Explorer")}
                  </button>
                </div>
              )}
            </div>
          </aside>
        </div>

        <ModelManagerModal
          open={modelModalOpen}
          onClose={() => setModelModalOpen(false)}
          system={system}
          modelsData={modelsData}
          download={download}
          onDownloadPack={(packId) =>
            api
              .startDownload({ pack: packId })
              .then(setDownload)
              .catch((e) => showToast((e as Error).message))
          }
          onDownloadKey={(key) =>
            api
              .startDownload({ keys: [key] })
              .then(setDownload)
              .catch((e) => showToast((e as Error).message))
          }
          onCancelDownload={() =>
            api.cancelDownload().then(setDownload).catch(() => {})
          }
          onDeleteModel={(key) =>
            api
              .deleteModel(key)
              .then((res) => {
                setModelsData(res);
                showToast(t("Model removed"));
              })
              .catch((e) => showToast((e as Error).message))
          }
          onRevealModelsDir={() =>
            api.reveal({ target: "models" }).catch(() => {})
          }
        />

        {toast && <div className="toast">{toast}</div>}
      </div>
    </I18nProvider>
  );
};
