import type {
  DownloadState,
  JobSettings,
  ModelsResponse,
  RestorationJob,
  SceneSpec,
  SystemInfo,
} from "./types";

declare global {
  interface Window {
    __RESTOREVIDEO_API__?: string;
  }
}

export function getApiBase(): string {
  if (typeof window !== "undefined" && window.__RESTOREVIDEO_API__) {
    return window.__RESTOREVIDEO_API__.replace(/\/$/, "");
  }
  const envBase = import.meta.env.VITE_API_BASE as string | undefined;
  if (envBase) {
    return envBase.replace(/\/$/, "");
  }
  return "";
}

export function resolveMediaUrl(url: string | null | undefined): string {
  if (!url) return "";
  if (url.startsWith("http://") || url.startsWith("https://")) return url;
  return `${getApiBase()}${url}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getApiBase()}${path}`, init);
  if (!res.ok) {
    let detail: unknown = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail ?? body;
    } catch {
      // ignore
    }
    const err = new Error(
      typeof detail === "string"
        ? detail
        : (detail as { message?: string })?.message || `HTTP ${res.status}`
    ) as Error & { code?: string; payload?: unknown };
    if (typeof detail === "object" && detail !== null && "code" in detail) {
      err.code = String((detail as { code: unknown }).code);
      err.payload = detail;
    }
    throw err;
  }
  return (await res.json()) as T;
}

export const api = {
  getSystem: () => requestJson<SystemInfo>("/api/system"),
  getModels: () => requestJson<ModelsResponse>("/api/models"),
  startDownload: (payload: { pack?: string; keys?: string[] }) =>
    requestJson<DownloadState>("/api/models/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  cancelDownload: () =>
    requestJson<DownloadState>("/api/models/cancel", { method: "POST" }),
  deleteModel: (key: string) =>
    requestJson<ModelsResponse & { removed: boolean }>(`/api/models/${key}`, {
      method: "DELETE",
    }),
  getJobs: () => requestJson<{ jobs: RestorationJob[] }>("/api/jobs"),
  uploadFiles: async (
    files: File[],
    settings: JobSettings,
    autoStart = false
  ) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    fd.append("auto_start", String(autoStart));
    fd.append("settings_json", JSON.stringify(settings));
    return requestJson<{ created: RestorationJob[]; jobs: RestorationJob[] }>(
      "/api/jobs/upload",
      { method: "POST", body: fd }
    );
  },
  addLocalPaths: (
    paths: string[],
    settings: JobSettings,
    autoStart = false
  ) =>
    requestJson<{ created_ids: string[]; jobs: RestorationJob[] }>(
      "/api/jobs/paths",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ paths, settings, auto_start: autoStart }),
      }
    ),
  startJobs: (jobIds: string[] | null, settings: JobSettings) =>
    requestJson<{ jobs: RestorationJob[] }>("/api/jobs/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_ids: jobIds, settings }),
    }),
  recolorJob: (jobId: string, sceneSpec: SceneSpec, settings: JobSettings) =>
    requestJson<{ job: RestorationJob; jobs: RestorationJob[] }>(
      `/api/jobs/${jobId}/recolor`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scene_spec: sceneSpec, settings }),
      }
    ),
  rescanZones: (jobId: string) =>
    requestJson<{ job: RestorationJob; jobs: RestorationJob[] }>(
      `/api/jobs/${jobId}/rescan-zones`,
      { method: "POST" }
    ),
  refineZones: (
    jobId: string,
    sceneSpec: SceneSpec,
    modifiedIndices: number[],
    directive = ""
  ) =>
    requestJson<{ scene_spec: SceneSpec }>(`/api/jobs/${jobId}/refine-zones`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scene_spec: sceneSpec,
        modified_indices: modifiedIndices,
        directive,
      }),
    }),
  cancelJob: (jobId: string) =>
    requestJson<{ job: RestorationJob; jobs: RestorationJob[] }>(
      `/api/jobs/${jobId}/cancel`,
      { method: "POST" }
    ),
  clearJobError: (jobId: string) =>
    requestJson<{ job: RestorationJob; jobs: RestorationJob[] }>(
      `/api/jobs/${jobId}/clear-error`,
      { method: "POST" }
    ),
  deleteOutputVersion: (jobId: string, outputId: string) =>
    requestJson<{ job: RestorationJob; jobs: RestorationJob[] }>(
      `/api/jobs/${jobId}/outputs/${outputId}`,
      { method: "DELETE" }
    ),
  deleteJob: (jobId: string) =>
    requestJson<{ jobs: RestorationJob[] }>(`/api/jobs/${jobId}`, {
      method: "DELETE",
    }),
  exportJob: (
    jobId: string,
    outputId: string | null,
    resolution: "1x" | "2x",
    reveal = true
  ) =>
    requestJson<{ exported_path: string }>(`/api/jobs/${jobId}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        output_id: outputId,
        variant_index: 0,
        resolution,
        reveal,
      }),
    }),
  reveal: (payload: {
    target: "models" | "outputs" | "job_output";
    job_id?: string;
    output_id?: string | null;
    variant_index?: number;
    resolution?: "1x" | "2x";
  }) =>
    requestJson<{ revealed: string }>("/api/system/reveal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
