import React from "react";
import { Download, FolderOpen, Trash2, X } from "lucide-react";
import { useI18n } from "../lib/i18n";
import type { DownloadState, ModelsResponse, SystemInfo } from "../types";

interface ModelManagerModalProps {
  open: boolean;
  onClose: () => void;
  system: SystemInfo | null;
  modelsData: ModelsResponse | null;
  download: DownloadState | null;
  onDownloadPack: (packId: string) => void;
  onDownloadKey: (key: string) => void;
  onCancelDownload: () => void;
  onDeleteModel: (key: string) => void;
  onRevealModelsDir: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 MB";
  const gb = bytes / 1e9;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / 1e6).toFixed(0)} MB`;
}

function formatEta(sec: number | null): string {
  if (sec === null || sec <= 0) return "…";
  if (sec < 60) return `${Math.ceil(sec)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${m}m ${s}s`;
}

export const ModelManagerModal: React.FC<ModelManagerModalProps> = ({
  open,
  onClose,
  system,
  modelsData,
  download,
  onDownloadPack,
  onDownloadKey,
  onCancelDownload,
  onDeleteModel,
  onRevealModelsDir,
}) => {
  const { t } = useI18n();
  if (!open) return null;

  const isDownloading = Boolean(download?.active);
  const freeGb = modelsData?.free_disk_gb ?? system?.disk_free_gb ?? 0;

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-sheet" onClick={(e) => e.stopPropagation()}>
        <div className="modal-top">
          <span className="modal-title">{t("Local AI Models & Runtime")}</span>
          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <button className="tool-btn" onClick={onRevealModelsDir}>
              <FolderOpen size={12} /> {t("Folder")}
            </button>
            <button className="tool-btn" onClick={onClose}>
              <X size={13} />
            </button>
          </div>
        </div>

        <div className="modal-content">
          {/* Hardware & Runtime Grid */}
          <div className="hw-strip">
            <div className="hw-cell">
              <span className="hw-k">{t("GPU / Backend")}</span>
              <span className="hw-v">
                {system
                  ? `${system.gpu_name.replace("NVIDIA GeForce ", "")} (${
                      system.gpu_backend
                    })`
                  : "…"}
              </span>
              <span
                className="mono"
                style={{ fontSize: 10.5, color: "var(--text-lo)" }}
              >
                {system ? `${system.ram_total_gb} GB RAM · ${system.os_name}` : ""}
              </span>
            </div>

            <div className="hw-cell">
              <span className="hw-k">{t("C++ Inference Runtimes")}</span>
              <span className="hw-v mono" style={{ fontSize: 11 }}>
                sd-cli: {system?.sd_cli_ready ? "OK" : t("MISSING")} · llama:{" "}
                {system?.llama_cli_ready ? "OK" : t("MISSING")}
              </span>
              <span
                className="mono"
                style={{ fontSize: 10.5, color: "var(--text-lo)" }}
              >
                FFmpeg: {system?.ffmpeg_ready ? "OK" : t("MISSING")} · 4× SR:{" "}
                {system?.realesrgan_ready ? "OK" : t("MISSING")} · RIFE:{" "}
                {system?.rife_ready ? "OK" : "CPU"}
              </span>
            </div>

            <div className="hw-cell">
              <span className="hw-k">{t("Free Disk Space")}</span>
              <span className="hw-v mono">{freeGb.toFixed(1)} GB</span>
              <span style={{ fontSize: 10.5, color: "var(--text-lo)" }}>
                {t("100% Offline Operation")}
              </span>
            </div>
          </div>

          {/* Active Download Progress */}
          {download && (download.active || download.status === "error") && (
            <div className="pack-box">
              {download.status === "error" ? (
                <div style={{ color: "#fca5a5", fontSize: 12 }}>
                  {t("Download error: {0}", download.error)}
                </div>
              ) : (
                <>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                    }}
                  >
                    <span style={{ fontWeight: 500 }}>
                      ({download.file_index}/{download.file_total}){" "}
                      {download.current_name}
                    </span>
                    <button className="btn-stop" onClick={onCancelDownload}>
                      {t("Cancel")}
                    </button>
                  </div>
                  <div className="strip-track">
                    <div
                      className="strip-fill"
                      style={{ width: `${download.percent}%` }}
                    />
                  </div>
                  <div
                    className="mono"
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontSize: 11,
                      color: "var(--text-mid)",
                    }}
                  >
                    <span>
                      {formatBytes(download.downloaded_bytes)} /{" "}
                      {formatBytes(download.total_bytes)}
                    </span>
                    <span>
                      {download.speed_mbps.toFixed(1)} MB/s · ETA{" "}
                      {formatEta(download.eta_seconds)}
                    </span>
                  </div>
                </>
              )}
            </div>
          )}

          {/* Model Packs */}
          <div>
            <div className="insp-label" style={{ marginBottom: 7 }}>
              {t("Model Packs")}
            </div>
            <div className="packs-row">
              {(modelsData?.packs || []).map((pack) => (
                <div key={pack.id} className="pack-box">
                  <div>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                      }}
                    >
                      <span style={{ fontWeight: 600, fontSize: 12.5 }}>
                        {pack.id === "quality"
                          ? t("Quality Pack (Recommended)")
                          : t("Fast Pack (Fibo 2.0 Turbo)")}
                      </span>
                      <span
                        className="mono"
                        style={{
                          fontSize: 10.5,
                          color: pack.ready
                            ? "var(--signal-ok)"
                            : "var(--text-lo)",
                        }}
                      >
                        {pack.ready ? t("READY") : `${pack.total_gb.toFixed(1)} GB`}
                      </span>
                    </div>
                    <div
                      style={{
                        fontSize: 11.5,
                        color: "var(--text-mid)",
                        marginTop: 4,
                      }}
                    >
                      {pack.id === "quality"
                        ? t(
                            "FLUX.3 Image Klein Q6_K + 9B Prompt Upsampler + Scene AI + 4× GPU Upscaler"
                          )
                        : t(
                            "4-Step Turbo Colorization + Scene AI + 4× GPU Upscaler (~2× faster)"
                          )}
                    </div>
                  </div>

                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                    }}
                  >
                    <span
                      className="mono"
                      style={{ fontSize: 10.5, color: "var(--text-lo)" }}
                    >
                      {pack.ready
                        ? t(
                            "{0}/{1} files installed",
                            pack.keys.length,
                            pack.keys.length
                          )
                        : t("{0} GB remaining", pack.missing_gb.toFixed(2))}
                    </span>
                    {!pack.ready && (
                      <button
                        className="btn-outline"
                        disabled={isDownloading}
                        onClick={() => onDownloadPack(pack.id)}
                      >
                        <Download size={12} /> {t("Download")}
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Individual Model Files */}
          <div>
            <div className="insp-label" style={{ marginBottom: 7 }}>
              {t("Installed Weights")}
            </div>
            <div className="models-list">
              {(modelsData?.models || []).map((m) => (
                <div key={m.key} className="model-line">
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 8,
                      }}
                    >
                      <span
                        className={`led ${m.installed ? "ok" : "warn"}`}
                      />
                      <span style={{ fontWeight: 500, fontSize: 12 }}>
                        {t(m.display_name || m.filename)}
                      </span>
                      <span
                        className="mono"
                        style={{ fontSize: 10.5, color: "var(--text-lo)" }}
                      >
                        {m.size_gb.toFixed(2)} GB
                      </span>
                    </div>
                    <div
                      style={{
                        fontSize: 11,
                        color: "var(--text-lo)",
                        marginTop: 2,
                        paddingLeft: 14,
                      }}
                    >
                      {t(m.description)}
                    </div>
                  </div>

                  <div>
                    {m.installed ? (
                      <button
                        className="tool-btn"
                        disabled={isDownloading}
                        onClick={() => onDeleteModel(m.key)}
                      >
                        <Trash2 size={11} />
                      </button>
                    ) : (
                      <button
                        className="btn-outline"
                        disabled={isDownloading}
                        onClick={() => onDownloadKey(m.key)}
                      >
                        <Download size={11} /> {t("Download")}
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
