import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  Crop,
  Eye,
  GripVertical,
  Loader2,
  Pause,
  Play,
  Repeat,
  SkipBack,
  SkipForward,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { resolveMediaUrl } from "../api";
import { useI18n } from "../lib/i18n";
import type {
  CompareSource,
  OutputVersion,
  RestorationJob,
  SpatialRoi,
  UpscaleMode,
  ViewMode,
} from "../types";

interface VideoSplitCanvasProps {
  job: RestorationJob | null;
  outputs: OutputVersion[];
  selectedOutput: OutputVersion | null;
  onSelectOutput: (outputId: string) => void;
  compareSource: CompareSource;
  onChangeCompareSource: (src: CompareSource) => void;
  onDeleteOutput: (outputId: string) => void;
  onAdoptSettings: (out: OutputVersion) => void;
  viewMode: ViewMode;
  onChangeViewMode: (m: ViewMode) => void;
  zoom: number | "fit";
  onZoomChange: (z: number | "fit") => void;
  previewRes: "1x" | "2x";
  roi: SpatialRoi | null;
  onChangeRoi: (next: SpatialRoi | null) => void;
  onPlayheadChange?: (sec: number) => void;
  upscaleTargetMode?: UpscaleMode;
  liveEtaText?: string;
  onDropFiles: (files: File[]) => void;
}

function shortEngineName(backend: string, quant?: string): string {
  if (backend === "fibo2") return "Fibo 2.0";
  return `FLUX.3 ${(quant || "q6").toUpperCase()}`;
}

function formatTimecode(sec: number): string {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
}

export const VideoSplitCanvas: React.FC<VideoSplitCanvasProps> = ({
  job,
  outputs,
  selectedOutput,
  onSelectOutput,
  compareSource,
  onChangeCompareSource,
  onDeleteOutput,
  onAdoptSettings,
  viewMode,
  onChangeViewMode,
  zoom,
  onZoomChange,
  previewRes,
  roi,
  onChangeRoi,
  onPlayheadChange,
  upscaleTargetMode,
  liveEtaText,
  onDropFiles,
}) => {
  const { t } = useI18n();
  const [stageEl, setStageEl] = useState<HTMLDivElement | null>(null);
  const frameRef = useRef<HTMLDivElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const railRef = useRef<HTMLDivElement | null>(null);

  const primaryVideoRef = useRef<HTMLVideoElement | null>(null);
  const compareVideoRef = useRef<HTMLVideoElement | null>(null);

  const [splitPct, setSplitPct] = useState<number>(50);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({
    w: 920,
    h: 540,
  });
  const [draggingDivider, setDraggingDivider] = useState(false);
  const [scrubbing, setScrubbing] = useState(false);
  const [panning, setPanning] = useState(false);
  const [holdingOriginalPeek, setHoldingOriginalPeek] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);

  // Synchronized dual-video playback state
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [looping, setLooping] = useState(true);
  const [muted, setMuted] = useState(false);
  const [playbackRate, setPlaybackRate] = useState<0.5 | 1>(1);
  const [videoDecodeError, setVideoDecodeError] = useState<string>("");

  const panStart = useRef<{ x: number; y: number; ox: number; oy: number }>({
    x: 0,
    y: 0,
    ox: 0,
    oy: 0,
  });

  type RoiDragMode = "move" | "nw" | "ne" | "sw" | "se" | "n" | "s" | "w" | "e";
  const [roiDrag, setRoiDrag] = useState<{
    mode: RoiDragMode;
    startX: number;
    startY: number;
    init: SpatialRoi;
  } | null>(null);

  const cleanTakeTitle = (out: OutputVersion): string => {
    const custom = out.settings?.run_label?.trim();
    if (custom) return custom;
    if (out.is_custom_zones) return t("Zone Edit");
    return shortEngineName(out.backend, out.settings?.quant);
  };

  useEffect(() => {
    if (!stageEl) return;
    const rect = stageEl.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      setStageSize({ w: rect.width, h: rect.height });
    }
    const obs = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0 && entry.contentRect.height > 0) {
          setStageSize({
            w: entry.contentRect.width,
            h: entry.contentRect.height,
          });
        }
      }
    });
    obs.observe(stageEl);
    return () => obs.disconnect();
  }, [stageEl]);

  useEffect(() => {
    if (!menuOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    window.addEventListener("mousedown", onDocClick);
    return () => window.removeEventListener("mousedown", onDocClick);
  }, [menuOpen]);

  const fps = selectedOutput?.fps || job?.fps || 24;
  const totalFrames = selectedOutput?.frame_count || job?.frame_count || 1;
  const nominalDuration = selectedOutput?.duration_sec || job?.duration_sec || duration || 0.1;

  const seekBoth = useCallback(
    (targetSec: number) => {
      const dur = primaryVideoRef.current?.duration || nominalDuration || 0.1;
      const clamped = Math.max(0, Math.min(dur, targetSec));
      if (primaryVideoRef.current) {
        primaryVideoRef.current.currentTime = clamped;
      }
      if (compareVideoRef.current && compareVideoRef.current.readyState >= 1) {
        compareVideoRef.current.currentTime = clamped;
      }
      setCurrentTime(clamped);
      onPlayheadChange?.(clamped);
    },
    [nominalDuration, onPlayheadChange]
  );

  const togglePlay = useCallback(() => {
    const pv = primaryVideoRef.current;
    if (!pv) return;
    const cv = compareVideoRef.current;
    if (pv.paused) {
      if (cv && cv.readyState >= 1) {
        cv.currentTime = pv.currentTime;
        cv.playbackRate = playbackRate;
        cv.play().catch(() => {});
      }
      pv.playbackRate = playbackRate;
      pv.play().catch(() => {});
      setIsPlaying(true);
    } else {
      pv.pause();
      if (cv) cv.pause();
      setIsPlaying(false);
    }
  }, [playbackRate]);

  const stepFrames = useCallback(
    (delta: number) => {
      const pv = primaryVideoRef.current;
      if (!pv) return;
      if (!pv.paused) {
        pv.pause();
        compareVideoRef.current?.pause();
        setIsPlaying(false);
      }
      const frameStep = 1.0 / Math.max(fps, 1);
      seekBoth(pv.currentTime + delta * frameStep);
    },
    [fps, seekBoth]
  );

  // Sync playback rate & loop across both videos
  useEffect(() => {
    if (primaryVideoRef.current) {
      primaryVideoRef.current.playbackRate = playbackRate;
      primaryVideoRef.current.loop = looping;
      primaryVideoRef.current.muted = muted;
    }
    if (compareVideoRef.current) {
      compareVideoRef.current.playbackRate = playbackRate;
      compareVideoRef.current.loop = looping;
    }
  }, [playbackRate, looping, muted]);

  // Frame-accurate dual-video lockstep rAF sync loop while playing
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    const syncTick = () => {
      const pv = primaryVideoRef.current;
      const cv = compareVideoRef.current;
      if (pv) {
        setCurrentTime(pv.currentTime);
        if (pv.paused) {
          setIsPlaying(false);
          if (cv && !cv.paused) cv.pause();
          return;
        }
        if (cv && cv.readyState >= 2) {
          if (cv.paused) {
            cv.currentTime = pv.currentTime;
            cv.play().catch(() => {});
          } else if (Math.abs(cv.currentTime - pv.currentTime) > 0.045) {
            cv.currentTime = pv.currentTime;
          }
        }
      }
      rafId = requestAnimationFrame(syncTick);
    };
    rafId = requestAnimationFrame(syncTick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying]);

  // Spacebar = Play/Pause, ArrowLeft/ArrowRight = -1/+1 frame
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea") return;
      if (e.code === "Space" && !e.repeat) {
        e.preventDefault();
        togglePlay();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        stepFrames(-1);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        stepFrames(1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [togglePlay, stepFrames]);

  // Reset playhead & pan when switching video job
  useEffect(() => {
    setPan({ x: 0, y: 0 });
    setMenuOpen(false);
  }, [job?.id, zoom]);

  useEffect(() => {
    if (primaryVideoRef.current && !primaryVideoRef.current.paused) {
      primaryVideoRef.current.pause();
    }
    if (compareVideoRef.current && !compareVideoRef.current.paused) {
      compareVideoRef.current.pause();
    }
    setIsPlaying(false);
    setCurrentTime(0);
    setVideoDecodeError("");
    setDuration(selectedOutput?.duration_sec || job?.duration_sec || 0);
  }, [job?.id, selectedOutput?.output_id]);

  // Pointer drag handlers for split divider, timeline scrub, and canvas pan
  const scrubFromClientX = useCallback(
    (clientX: number) => {
      if (!railRef.current) return;
      const rect = railRef.current.getBoundingClientRect();
      if (rect.width <= 0) return;
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      const dur = primaryVideoRef.current?.duration || nominalDuration || 0.1;
      seekBoth(frac * dur);
    },
    [nominalDuration, seekBoth]
  );

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (roiDrag && frameRef.current) {
        const rect = frameRef.current.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const dx = (e.clientX - roiDrag.startX) / rect.width;
          const dy = (e.clientY - roiDrag.startY) / rect.height;
          const minDim = 0.1;
          const { x, y, w, h } = roiDrag.init;
          let nx = x;
          let ny = y;
          let nw = w;
          let nh = h;

          if (roiDrag.mode === "move") {
            nx = Math.max(0, Math.min(1 - w, x + dx));
            ny = Math.max(0, Math.min(1 - h, y + dy));
          } else {
            if (roiDrag.mode.includes("w")) {
              const clampedX = Math.max(0, Math.min(x + w - minDim, x + dx));
              nw = x + w - clampedX;
              nx = clampedX;
            }
            if (roiDrag.mode.includes("e")) {
              nw = Math.max(minDim, Math.min(1 - x, w + dx));
            }
            if (roiDrag.mode.includes("n")) {
              const clampedY = Math.max(0, Math.min(y + h - minDim, y + dy));
              nh = y + h - clampedY;
              ny = clampedY;
            }
            if (roiDrag.mode.includes("s")) {
              nh = Math.max(minDim, Math.min(1 - y, h + dy));
            }
          }
          onChangeRoi({
            x: Number(nx.toFixed(4)),
            y: Number(ny.toFixed(4)),
            w: Number(nw.toFixed(4)),
            h: Number(nh.toFixed(4)),
          });
        }
      } else if (draggingDivider && frameRef.current) {
        const rect = frameRef.current.getBoundingClientRect();
        if (rect.width > 0) {
          const pct = ((e.clientX - rect.left) / rect.width) * 100;
          setSplitPct(Math.max(0, Math.min(100, pct)));
        }
      } else if (scrubbing) {
        scrubFromClientX(e.clientX);
      } else if (panning) {
        setPan({
          x: panStart.current.ox + (e.clientX - panStart.current.x),
          y: panStart.current.oy + (e.clientY - panStart.current.y),
        });
      }
    };
    const onUp = () => {
      setRoiDrag(null);
      setDraggingDivider(false);
      setScrubbing(false);
      setPanning(false);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [roiDrag, draggingDivider, scrubbing, panning, scrubFromClientX, onChangeRoi]);

  const computeFitScale = (iw: number, ih: number): number => {
    if (!iw || !ih) return 1;
    const availW = Math.max(240, stageSize.w - 40);
    const availH = Math.max(160, stageSize.h - 40);
    return Math.min(availW / iw, availH / ih, 1.5);
  };

  const handleWheel = (e: React.WheelEvent) => {
    if (!job) return;
    e.preventDefault();
    const iw = selectedOutput?.width || job.width || 1280;
    const ih = selectedOutput?.height || job.height || 720;
    const currentNumeric = zoom === "fit" ? computeFitScale(iw, ih) : zoom;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const next = Math.max(0.25, Math.min(4.0, currentNumeric * factor));
    onZoomChange(Number(next.toFixed(2)));
  };

  if (!job) {
    return (
      <div className="center-pane">
        <div
          key="empty-stage"
          ref={setStageEl}
          className="loupe-stage"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const files = Array.from(e.dataTransfer.files || []);
            if (files.length > 0) onDropFiles(files);
          }}
        >
          <div className="empty-loupe">
            <div className="empty-loupe-title">{t("No video selected")}</div>
            <p style={{ marginTop: 4, fontSize: 11.5 }}>
              {t(
                "Drop a video here or select one from the Source catalog on the left."
              )}
            </p>
          </div>
        </div>
      </div>
    );
  }

  const alignedInputVideoUrl = resolveMediaUrl(
    selectedOutput?.aligned_input_url || job.input_url || job.raw_input_url
  );
  const lumVideoUrl = resolveMediaUrl(
    selectedOutput?.mastered_gray_url ||
      job.mastered_gray_url ||
      alignedInputVideoUrl
  );
  const sourcePosterUrl = resolveMediaUrl(job.poster_url);

  const compareOutput =
    compareSource !== "original" && compareSource !== "luminance"
      ? outputs.find((o) => o.output_id === compareSource) || null
      : null;

  let leftUrl = alignedInputVideoUrl;
  let leftName = t("Original B&W");
  if (compareSource === "luminance" && (selectedOutput?.mastered_gray_url || job.mastered_gray_url)) {
    leftUrl = lumVideoUrl;
    leftName = t("Cleaned L*");
  } else if (compareOutput) {
    leftUrl = resolveMediaUrl(
      previewRes === "2x" && compareOutput.output_2x_url
        ? compareOutput.output_2x_url
        : compareOutput.output_1x_url
    );
    leftName = `V${compareOutput.version_num} · ${cleanTakeTitle(compareOutput)}`;
  }

  const rightUrl = selectedOutput
    ? resolveMediaUrl(
        previewRes === "2x" && selectedOutput.output_2x_url
          ? selectedOutput.output_2x_url
          : selectedOutput.output_1x_url
      )
    : "";

  const diagUrl = selectedOutput
    ? resolveMediaUrl(selectedOutput.diagnostic_url)
    : "";

  const vidW = selectedOutput?.width || job.width || 1280;
  const vidH = selectedOutput?.height || job.height || 720;
  const fitScale = computeFitScale(vidW, vidH);
  const effectiveScale = zoom === "fit" ? fitScale : zoom;
  const dispW = Math.round(vidW * effectiveScale);
  const dispH = Math.round(vidH * effectiveScale);

  const hasRestored = Boolean(rightUrl && selectedOutput);
  const effectiveMode: ViewMode = !hasRestored ? "after" : viewMode;
  const isGenerating = job.status === "running" || job.status === "queued";
  const nextVerNum = job.next_version_num || outputs.length + 1;
  const activeRunCfg = job.active_run_settings || job.settings;
  const outSettings = selectedOutput?.settings;
  const cgVal = outSettings?.chroma_gain ?? 1.1;

  const isCompareMode =
    hasRestored && (effectiveMode === "split" || effectiveMode === "side");

  const activePrimaryUrl = holdingOriginalPeek
    ? alignedInputVideoUrl
    : effectiveMode === "luminance"
    ? lumVideoUrl
    : hasRestored
    ? rightUrl
    : alignedInputVideoUrl;

  const effDuration = Math.max(0.05, duration || nominalDuration || 0.1);
  const playPct = Math.max(0, Math.min(100, (currentTime / effDuration) * 100));
  const curFrameNum = Math.min(
    totalFrames,
    Math.max(1, Math.round(currentTime * fps) + 1)
  );
  const anchorIndices = selectedOutput?.keyframe_indices || [];
  const shotBoundaries = selectedOutput?.shot_boundaries || [];

  const srcFullW = job.raw_width || job.width || 1280;
  const srcFullH = job.raw_height || job.height || 720;
  const roiPxW = roi ? Math.max(96, Math.round(roi.w * srcFullW)) : 0;
  const roiPxH = roi ? Math.max(96, Math.round(roi.h * srcFullH)) : 0;
  const showRoiOverlay =
    Boolean(roi) &&
    effectiveMode !== "diagnostic" &&
    effectiveMode !== "side" &&
    !selectedOutput?.is_preview;

  return (
    <div className="center-pane">
      {/* Dedicated Non-Overlapping Sub-Header Bar */}
      <div key="loupe-subbar" className="loupe-subbar no-pan">
        <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
        {isCompareMode ? (
          <div className="hud-cluster" ref={menuRef}>
            <span className="hud-key key-a">A</span>
            <button
              className="hud-trigger"
              onClick={() => setMenuOpen((o) => !o)}
              title={t("Select reference for left comparison side")}
            >
              <span>
                {holdingOriginalPeek ? t("Original B&W (Peek)") : leftName}
              </span>
              <ChevronDown size={12} style={{ opacity: 0.65 }} />
            </button>
            {compareSource !== "original" && (
              <button
                className="hud-action"
                title={t("Reset left side (A) to Original B&W")}
                onClick={() => onChangeCompareSource("original")}
              >
                <X size={11} />
              </button>
            )}

            {menuOpen && (
              <div className="hud-menu">
                <button
                  className={`hud-menu-item ${
                    compareSource === "original" ? "selected" : ""
                  }`}
                  onClick={() => {
                    onChangeCompareSource("original");
                    setMenuOpen(false);
                  }}
                >
                  <span>{t("Original B&W")}</span>
                  <span className="hud-menu-spec">{t("SOURCE")}</span>
                </button>
                {(selectedOutput?.mastered_gray_url || job.mastered_gray_url) && (
                  <button
                    className={`hud-menu-item ${
                      compareSource === "luminance" ? "selected" : ""
                    }`}
                    onClick={() => {
                      onChangeCompareSource("luminance");
                      setMenuOpen(false);
                    }}
                  >
                    <span>{t("Cleaned L*")}</span>
                    <span className="hud-menu-spec">DEFLICKER</span>
                  </button>
                )}
                {outputs.length > 1 && <div className="hud-menu-sep" />}
                {outputs.map((o) => {
                  const isSelf = o.output_id === selectedOutput?.output_id;
                  return (
                    <button
                      key={o.output_id}
                      disabled={isSelf}
                      className={`hud-menu-item ${
                        compareSource === o.output_id ? "selected" : ""
                      }`}
                      onClick={() => {
                        onChangeCompareSource(o.output_id);
                        setMenuOpen(false);
                      }}
                    >
                      <span>
                        V{o.version_num} · {cleanTakeTitle(o)}
                      </span>
                      <span className="hud-menu-spec">
                        {(o.settings?.chroma_gain ?? 1.1).toFixed(2)}× · #
                        {o.seed_used}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        ) : (
          <div className="mono" style={{ fontSize: 11, color: "var(--text-lo)" }}>
            {effectiveMode === "luminance"
              ? t("CHANNEL · CLEANED OKLAB LUMINANCE L* (STAGE 1 DE-JPEG)")
              : effectiveMode === "diagnostic"
              ? t("AUDIT · 300% QUALITY & EDGE DIAGNOSTICS")
              : hasRestored
              ? t("SINGLE VIEW · ACTIVE TAKE")
              : t("SOURCE · ORIGINAL BLACK & WHITE")}
          </div>
        )}

        {/* Interactive Selected-Area (ROI) Toggle for Fast Previews */}
        <div className="hud-cluster">
          <button
            className="hud-trigger"
            style={{
              color: roi ? "var(--signal-amber)" : "var(--text-mid)",
            }}
            title={t("Select an area on the video to generate a fast preview")}
            onClick={() => {
              if (roi) {
                onChangeRoi(null);
              } else {
                onChangeRoi({ x: 0.28, y: 0.28, w: 0.44, h: 0.44 });
                if (viewMode === "diagnostic" || viewMode === "side") {
                  onChangeViewMode(hasRestored ? "split" : "after");
                }
              }
            }}
          >
            <Crop size={11} />
            <span>
              {roi
                ? `${t("Area")} ${roiPxW}×${roiPxH}`
                : t("Select Area")}
            </span>
          </button>
          {roi && (
            <button
              className="hud-action"
              title={t("Clear selected area")}
              onClick={() => onChangeRoi(null)}
            >
              <X size={11} />
            </button>
          )}
        </div>
        </div>

        {selectedOutput && effectiveMode !== "luminance" && (
          <div className="hud-cluster">
            {isCompareMode && <span className="hud-key key-b">B</span>}
            <div className="hud-readout">
              <span style={{ fontWeight: 500 }}>
                V{selectedOutput.version_num} ·{" "}
                {cleanTakeTitle(selectedOutput)}
              </span>
              {selectedOutput.is_preview && (
                <>
                  <span className="hud-sep">·</span>
                  <span className="mono" style={{ color: "var(--signal-amber)" }}>
                    {t("PREVIEW")}
                  </span>
                </>
              )}
              <span className="hud-sep">·</span>
              <span className="mono" style={{ color: "var(--text-mid)" }}>
                {selectedOutput.width || vidW}×{selectedOutput.height || vidH} ·{" "}
                {Math.round(selectedOutput.fps || fps)}p
              </span>
              <span className="hud-sep">·</span>
              <span className="mono" style={{ color: "var(--text-lo)" }}>
                {cgVal.toFixed(2)}× · #{selectedOutput.seed_used}
              </span>
            </div>
            <button
              className="hud-action"
              title={t("Load this take's parameters into the Inspector")}
              onClick={() => onAdoptSettings(selectedOutput)}
            >
              {t("Apply")}
            </button>
            {videoDecodeError && (
              <div className="video-decode-err no-pan">{videoDecodeError}</div>
            )}
          </div>
        )}
      </div>

      {/* Synchronized Video Darkroom Loupe Stage */}
      <div
        key="loupe-stage"
        ref={setStageEl}
        className="loupe-stage"
        onWheel={handleWheel}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          const files = Array.from(e.dataTransfer.files || []);
          if (files.length > 0) onDropFiles(files);
        }}
        onMouseDown={(e) => {
          if ((e.target as HTMLElement).closest(".no-pan")) return;
          setPanning(true);
          panStart.current = {
            x: e.clientX,
            y: e.clientY,
            ox: pan.x,
            oy: pan.y,
          };
        }}
        style={{ cursor: panning ? "grabbing" : "grab" }}
      >
        {hasRestored && effectiveMode === "side" && !holdingOriginalPeek ? (
          <div className="twoup-grid">
            <div className="twoup-cell">
              <div
                className="twoup-frame"
                style={{ maxHeight: `${Math.max(150, stageSize.h - 32)}px` }}
              >
                <span className="take-slot-tag tag-a">A</span>
                <video
                  key={`side-a-${leftUrl}`}
                  ref={compareVideoRef}
                  src={leftUrl}
                  muted
                  playsInline
                  loop={looping}
                  preload="auto"
                  style={{ maxHeight: `${Math.max(150, stageSize.h - 32)}px` }}
                />
              </div>
            </div>
            <div className="twoup-cell">
              <div
                className="twoup-frame"
                style={{ maxHeight: `${Math.max(150, stageSize.h - 32)}px` }}
              >
                <span className="take-slot-tag tag-b">B</span>
                <video
                  key={`side-b-${rightUrl}`}
                  ref={primaryVideoRef}
                  src={rightUrl}
                  muted={muted}
                  playsInline
                  loop={looping}
                  preload="auto"
                  onLoadedMetadata={(e) => {
                    setVideoDecodeError("");
                    const d = e.currentTarget.duration;
                    if (Number.isFinite(d) && d > 0) setDuration(d);
                  }}
                  onError={() =>
                    setVideoDecodeError(
                      "Video preview decoder error — file was saved and can be opened via Show in Explorer."
                    )
                  }
                  onTimeUpdate={(e) => {
                    if (!isPlaying) setCurrentTime(e.currentTarget.currentTime);
                  }}
                  style={{ maxHeight: `${Math.max(150, stageSize.h - 32)}px` }}
                />
              </div>
            </div>
          </div>
        ) : effectiveMode === "diagnostic" && diagUrl && !holdingOriginalPeek ? (
          <div
            className="image-frame"
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${
                zoom === "fit" ? 1 : zoom
              })`,
            }}
          >
            <img
              src={diagUrl}
              alt={t("300% Audit")}
              style={{
                maxWidth: `${Math.max(240, stageSize.w - 36)}px`,
                maxHeight: `${Math.max(180, stageSize.h - 36)}px`,
                width: "auto",
                height: "auto",
                objectFit: "contain",
                display: "block",
              }}
            />
          </div>
        ) : (
          <div
            ref={frameRef}
            className="image-frame"
            style={{
              width: dispW,
              height: dispH,
              transform: `translate(${pan.x}px, ${pan.y}px)`,
            }}
          >
            <video
              key={`main-${activePrimaryUrl}`}
              ref={primaryVideoRef}
              className="frame-media"
              src={activePrimaryUrl}
              muted={muted}
              playsInline
              loop={looping}
              preload="auto"
              onLoadedMetadata={(e) => {
                setVideoDecodeError("");
                const d = e.currentTarget.duration;
                if (Number.isFinite(d) && d > 0) setDuration(d);
                if (currentTime > 0 && currentTime < d) {
                  e.currentTarget.currentTime = currentTime;
                }
              }}
              onError={() =>
                setVideoDecodeError(
                  "Video preview decoder error — file was saved and can be opened via Show in Explorer."
                )
              }
              onTimeUpdate={(e) => {
                if (!isPlaying) setCurrentTime(e.currentTarget.currentTime);
              }}
            />

            {hasRestored &&
              effectiveMode === "split" &&
              !holdingOriginalPeek && (
                <>
                  <video
                    key={`split-a-${leftUrl}`}
                    ref={compareVideoRef}
                    className="frame-media-overlay"
                    src={leftUrl}
                    muted
                    playsInline
                    loop={looping}
                    preload="auto"
                    onLoadedMetadata={(e) => {
                      if (primaryVideoRef.current) {
                        e.currentTarget.currentTime =
                          primaryVideoRef.current.currentTime;
                      }
                    }}
                    style={{
                      clipPath: `inset(0 ${(100 - splitPct).toFixed(3)}% 0 0)`,
                    }}
                  />
                  <div
                    className="optical-split-line no-pan"
                    style={{ left: `${splitPct}%` }}
                    onMouseDown={(e) => {
                      e.stopPropagation();
                      setDraggingDivider(true);
                    }}
                  >
                    <div className="optical-split-grip">
                      <GripVertical size={12} />
                    </div>
                  </div>
                </>
              )}

            {/* Draggable & 8-Handle Resizable Spatial ROI Preview Selector */}
            {showRoiOverlay && roi && (
              <div
                className="roi-box no-pan"
                style={{
                  left: `${roi.x * 100}%`,
                  top: `${roi.y * 100}%`,
                  width: `${roi.w * 100}%`,
                  height: `${roi.h * 100}%`,
                }}
                onMouseDown={(e) => {
                  e.stopPropagation();
                  setRoiDrag({
                    mode: "move",
                    startX: e.clientX,
                    startY: e.clientY,
                    init: { ...roi },
                  });
                }}
              >
                <div className="roi-box-badge">
                  <span>
                    {t("ROI")} · {roiPxW}×{roiPxH} px
                  </span>
                  {upscaleTargetMode && (
                    <span>
                      →{" "}
                      {upscaleTargetMode === "2160p"
                        ? "4K"
                        : upscaleTargetMode.toUpperCase()}
                    </span>
                  )}
                </div>
                {(["nw", "ne", "sw", "se", "n", "s", "w", "e"] as const).map(
                  (handle) => (
                    <div
                      key={handle}
                      className={`roi-handle ${handle}`}
                      onMouseDown={(e) => {
                        e.stopPropagation();
                        setRoiDrag({
                          mode: handle,
                          startX: e.clientX,
                          startY: e.clientY,
                          init: { ...roi },
                        });
                      }}
                    />
                  )
                )}
              </div>
            )}
            {videoDecodeError && (
              <div className="video-decode-err no-pan">{videoDecodeError}</div>
            )}
          </div>
        )}
      </div>

      {/* Precision Darkroom Video Transport & Timeline Scrubber Bar */}
      {effectiveMode !== "diagnostic" && (
        <div className="transport-bar no-pan">
          <div className="transport-controls">
            <button
              className="transport-btn primary"
              onClick={togglePlay}
              title="Play / Pause (Space)"
            >
              {isPlaying ? <Pause size={12} /> : <Play size={12} />}
            </button>
            <button
              className="transport-btn"
              onClick={() => stepFrames(-1)}
              title="-1 Frame (←)"
            >
              <SkipBack size={11} />
            </button>
            <button
              className="transport-btn"
              onClick={() => stepFrames(1)}
              title="+1 Frame (→)"
            >
              <SkipForward size={11} />
            </button>
            <button
              className={`transport-btn ${looping ? "active" : ""}`}
              onClick={() => setLooping((l) => !l)}
              title="Loop"
            >
              <Repeat size={11} />
            </button>
            <button
              className={`transport-btn ${muted ? "" : "active"}`}
              onClick={() => setMuted((m) => !m)}
              title="Audio"
            >
              {muted ? <VolumeX size={11} /> : <Volume2 size={11} />}
            </button>
          </div>

          <div
            ref={railRef}
            className="timeline-track-wrap"
            onMouseDown={(e) => {
              setScrubbing(true);
              scrubFromClientX(e.clientX);
            }}
          >
            <div className="timeline-rail">
              <div className="timeline-fill" style={{ width: `${playPct}%` }} />
              {anchorIndices.map((kfIdx) => (
                <div
                  key={`kf-${kfIdx}`}
                  className="timeline-anchor-tick"
                  style={{
                    left: `${(kfIdx / Math.max(totalFrames - 1, 1)) * 100}%`,
                  }}
                />
              ))}
              {shotBoundaries.map((cutIdx) => (
                <div
                  key={`cut-${cutIdx}`}
                  className="timeline-cut-tick"
                  style={{
                    left: `${(cutIdx / Math.max(totalFrames - 1, 1)) * 100}%`,
                  }}
                />
              ))}
              <div className="timeline-head" style={{ left: `${playPct}%` }} />
            </div>
          </div>

          <div className="timecode-readout">
            <strong>{formatTimecode(currentTime)}</strong> /{" "}
            {formatTimecode(effDuration)} · F{curFrameNum}/{totalFrames} ·{" "}
            {Math.round(fps)}fps
          </div>

          <div className="transport-controls">
            <button
              className="tool-btn mono"
              style={{ height: 24, fontSize: 10 }}
              onClick={() => setPlaybackRate((r) => (r === 1 ? 0.5 : 1))}
            >
              {playbackRate}×
            </button>
            {hasRestored && (
              <button
                className={`tool-btn ${
                  holdingOriginalPeek ? "active" : ""
                }`}
                style={{ height: 24, fontSize: 10 }}
                title={t("Hold to peek Original B&W")}
                onMouseDown={() => setHoldingOriginalPeek(true)}
                onMouseUp={() => setHoldingOriginalPeek(false)}
                onMouseLeave={() => setHoldingOriginalPeek(false)}
              >
                <Eye size={11} />
                <span>{t("B&W Peek")}</span>
              </button>
            )}
          </div>
        </div>
      )}

      {/* Bottom Filmstrip Tray: Per-Video Takes / Output Collection */}
      <div className="filmstrip-tray no-pan">
        <div className="filmstrip-bar">
          <div className="filmstrip-bar-left">
            <span>{t("Takes ({0})", outputs.length)}</span>
            <span className="filmstrip-filename">{job.filename}</span>
          </div>
          <div className="mono" style={{ fontSize: 10 }}>
            {t("Click = B · [A] = Compare left · Space = Play/Pause · ←/→ = Frame")}
          </div>
        </div>

        <div className="filmstrip-scroll">
          {/* Tile 0: Original Source B&W */}
          <div
            className={`take-tile is-orig ${
              hasRestored && compareSource === "original" ? "is-a" : ""
            }`}
            onClick={() => {
              onChangeCompareSource("original");
              if (hasRestored) onChangeViewMode("split");
            }}
            title={t("Pin Original B&W to left split side (A)")}
          >
            <div className="take-preview">
              {sourcePosterUrl && (
                <img src={sourcePosterUrl} alt={t("Original B&W")} />
              )}
              {hasRestored && compareSource === "original" && (
                <span className="take-slot-tag tag-a">A</span>
              )}
            </div>
            <div className="take-caption">
              <span className="take-caption-name">{t("Original")}</span>
              <span className="take-caption-spec">{t("B&W")}</span>
            </div>
          </div>

          {/* All Generated Video Takes V1, V2, V3 ... */}
          {outputs.map((out) => {
            const isB = selectedOutput?.output_id === out.output_id;
            const isA = compareSource === out.output_id && !isB;
            const thumb = resolveMediaUrl(out.poster_1x_url || job.poster_url);
            const cg = out.settings?.chroma_gain ?? 1.1;
            const upTag = out.upscale_mode
              ? out.upscale_mode === "2160p"
                ? "4K"
                : out.upscale_mode.toUpperCase()
              : "";
            const fpsTag = out.target_fps
              ? `${Math.round(out.fps || out.target_fps)}p`
              : "";
            const specSummary =
              [upTag, fpsTag].filter(Boolean).join("·") ||
              `${cg.toFixed(2)}×`;

            return (
              <div
                key={out.output_id}
                className={`take-tile ${isB ? "is-b" : ""} ${
                  isA ? "is-a" : ""
                }`}
                onClick={() => onSelectOutput(out.output_id)}
              >
                <div className="take-preview">
                  {thumb && <img src={thumb} alt={out.label} />}
                  {isB && <span className="take-slot-tag tag-b">B</span>}
                  {isA && <span className="take-slot-tag tag-a">A</span>}
                  {out.is_preview && (
                    <span className="take-slot-tag tag-prev">ROI</span>
                  )}

                  <div className="take-hover-tools">
                    {!isB && (
                      <button
                        className={`take-tool ${isA ? "pinned" : ""}`}
                        title={t("Set as Reference A (left split side)")}
                        onClick={(e) => {
                          e.stopPropagation();
                          onChangeCompareSource(
                            isA ? "original" : out.output_id
                          );
                          onChangeViewMode("split");
                        }}
                      >
                        A
                      </button>
                    )}
                    <button
                      className="take-tool del"
                      title={t("Delete take")}
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteOutput(out.output_id);
                      }}
                    >
                      <X size={10} />
                    </button>
                  </div>
                </div>

                <div className="take-caption">
                  <span
                    className="take-caption-name"
                    title={`${out.label} (Seed #${out.seed_used})`}
                  >
                    V{out.version_num} · {cleanTakeTitle(out)}
                  </span>
                  <span className="take-caption-spec">{specSummary}</span>
                </div>
              </div>
            );
          })}

          {/* Active Rendering Tile */}
          {isGenerating && (
            <div className="take-tile is-rendering">
              <div className="take-preview rendering-preview">
                <Loader2 size={14} className="spin" />
                <span>
                  {job.status === "queued"
                    ? t("Queued")
                    : `${job.progress.toFixed(0)}%`}
                  {liveEtaText ? ` · ${liveEtaText}` : ""}
                </span>
              </div>
              <div className="take-caption">
                <span className="take-caption-name">
                  V{nextVerNum} ·{" "}
                  {shortEngineName(
                    activeRunCfg?.backend || "flux3",
                    activeRunCfg?.quant
                  )}
                </span>
                <span className="take-caption-spec">
                  {(activeRunCfg?.chroma_gain ?? 1.1).toFixed(2)}×
                </span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
