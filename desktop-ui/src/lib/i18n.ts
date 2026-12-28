import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  type ReactNode,
} from "react";
import localesData from "./locales.json";

export type LocaleCode = keyof typeof localesData;

export interface LocaleMeta {
  code: LocaleCode;
  name: string;
  shortCode: string;
}

const STORAGE_KEY = "restorevideo.locale";

export function formatLocaleShortCode(code: string): string {
  if (code === "zh-Hans") return "ZH";
  if (code === "zh-Hant") return "TW";
  return code.slice(0, 2).toUpperCase();
}

export const AVAILABLE_LOCALES: LocaleMeta[] = (
  Object.keys(localesData) as LocaleCode[]
).map((code) => ({
  code,
  name: localesData[code].name,
  shortCode: formatLocaleShortCode(code),
}));

export function matchBrowserLocale(rawTag: string): LocaleCode | null {
  const tag = rawTag.trim();
  if (!tag) return null;
  const lower = tag.toLowerCase();

  if (lower.startsWith("zh")) {
    if (
      lower.includes("hant") ||
      lower.includes("-tw") ||
      lower.includes("-hk") ||
      lower.includes("-mo") ||
      lower.includes("_tw") ||
      lower.includes("_hk") ||
      lower.includes("_mo")
    ) {
      return "zh-Hant" in localesData ? ("zh-Hant" as LocaleCode) : null;
    }
    return "zh-Hans" in localesData ? ("zh-Hans" as LocaleCode) : null;
  }

  const localeKeys = Object.keys(localesData) as LocaleCode[];
  const exact = localeKeys.find((k) => k.toLowerCase() === lower);
  if (exact) return exact;

  const base = lower.split(/[-_]/)[0];
  const prefix = localeKeys.find((k) => k.toLowerCase() === base);
  if (prefix) return prefix;

  return null;
}

export function getInitialLocale(): LocaleCode {
  try {
    const saved = localStorage.getItem(STORAGE_KEY) as LocaleCode | null;
    if (saved && saved in localesData) return saved;
  } catch {
    // ignore storage errors
  }

  try {
    if (typeof navigator !== "undefined") {
      const candidates: string[] = [];
      if (Array.isArray(navigator.languages)) {
        candidates.push(...navigator.languages);
      }
      if (navigator.language) {
        candidates.push(navigator.language);
      }
      for (const candidate of candidates) {
        const matched = matchBrowserLocale(candidate);
        if (matched) return matched;
      }
    }
  } catch {
    // ignore navigator errors
  }

  return "en";
}

export function saveLocale(code: LocaleCode): void {
  try {
    localStorage.setItem(STORAGE_KEY, code);
  } catch {
    // ignore
  }
}

interface LocaleLookupCache {
  lower: Map<string, string>;
}

const lookupCache = new Map<LocaleCode, LocaleLookupCache>();

function getLookupCache(locale: LocaleCode): LocaleLookupCache {
  let cached = lookupCache.get(locale);
  if (cached) return cached;

  const lower = new Map<string, string>();
  const dict = localesData[locale]?.strings as Record<string, string> | undefined;
  if (dict) {
    for (const [k, v] of Object.entries(dict)) {
      const kl = k.toLowerCase();
      if (!lower.has(kl)) {
        lower.set(kl, v);
      }
    }
  }
  cached = { lower };
  lookupCache.set(locale, cached);
  return cached;
}

function lookupInLocale(locale: LocaleCode, key: string): string | undefined {
  const dict = localesData[locale]?.strings as Record<string, string> | undefined;
  if (!dict) return undefined;

  if (Object.prototype.hasOwnProperty.call(dict, key)) {
    return dict[key];
  }

  const trimmed = key.trim();
  if (trimmed !== key && Object.prototype.hasOwnProperty.call(dict, trimmed)) {
    return dict[trimmed];
  }

  return getLookupCache(locale).lower.get(trimmed.toLowerCase());
}

function formatArgs(template: string, args: (string | number)[]): string {
  if (args.length === 0) return template;
  let seqIdx = 0;
  return template.replace(
    /\{(\d+)\}|%(?:(\d+)\$)?(?:@|lld|ld|d|u|s|(\.\d+)?f)/g,
    (match, braceIdxStr?: string, posIdxStr?: string, floatPrec?: string) => {
      let val: string | number | undefined;
      if (braceIdxStr !== undefined) {
        const idx = Number(braceIdxStr);
        if (idx >= 0 && idx < args.length) val = args[idx];
      } else if (posIdxStr !== undefined) {
        const idx = Number(posIdxStr) - 1;
        if (idx >= 0 && idx < args.length) val = args[idx];
      } else if (seqIdx < args.length) {
        val = args[seqIdx++];
      }
      if (val === undefined) return match;
      if (floatPrec) {
        const num = typeof val === "number" ? val : Number(val);
        if (Number.isFinite(num)) return num.toFixed(Number(floatPrec.slice(1)));
      }
      return String(val);
    }
  );
}

export function translate(
  locale: LocaleCode,
  key: string,
  ...args: (string | number)[]
): string {
  const found =
    lookupInLocale(locale, key) ??
    (locale !== "en" ? lookupInLocale("en", key) : undefined) ??
    key;
  return formatArgs(found, args);
}

/**
 * Translate live or persisted backend job status / 5-stage video progress messages.
 */
export function translateBackendMessage(
  t: (key: string, ...args: (string | number)[]) => string,
  rawMsg: string | undefined | null
): string {
  if (!rawMsg) return "";
  const msg = rawMsg.trim();
  if (!msg) return "";

  if (/^(?:Stage 1\/[56]|Stufe 1\/[56]):/i.test(msg)) {
    return t("Stage 1/5: Video decoding, scene cuts, deflicker & mastering …");
  }
  if (/^(?:Stage 2\/[56]|Stufe 2\/[56]):/i.test(msg)) {
    return t("Stage 2/5: Scene AI analyzing era, light & video zones …");
  }
  if (/^(?:Stage 2b\/[56]|Stufe 2b\/[56]):/i.test(msg)) {
    return t("Stage 2b/5: Prompt Upsampler (9B) detailing zone colors …");
  }

  const mAnchor = msg.match(/(?:Anker|Anchor)\s+(\d+)\/(\d+).*?—\s*(.+)$/i);
  if (mAnchor) {
    return t("Stage 3/5: Anchor {0}/{1} — {2}", mAnchor[1], mAnchor[2], mAnchor[3]);
  }
  if (/300%.*(?:Hero|Prüfung|Audit)/i.test(msg)) {
    return t("Stage 3/5: 300%-zoom quality audit on Hero Anchor …");
  }

  const mPropFrame = msg.match(/(?:Frame)\s+(\d+)\/(\d+)/i);
  if (/^(?:Stage 4\/[56]|Stufe 4\/[56]):/i.test(msg) && mPropFrame) {
    return t("Stage 4/5: OKLab propagation frame {0}/{1} …", mPropFrame[1], mPropFrame[2]);
  }
  if (/^(?:Stage 4\/[56]|Stufe 4\/[56]):/i.test(msg)) {
    return t("Stage 4/5: Bidirectional optical-flow chroma propagation …");
  }

  if (/^(?:Stage 4b\/[56]|Stufe 4b\/[56]):/i.test(msg) && mPropFrame) {
    return t("Neural Super-Resolution frame {0}/{1} …", mPropFrame[1], mPropFrame[2]);
  }
  if (/^(?:Stage 4b\/[56]|Stufe 4b\/[56]):/i.test(msg)) {
    return t("Starting RealESRGAN 4× GPU Super-Resolution …");
  }
  if (/^(?:Stage 4c\/[56]|Stufe 4c\/[56]):/i.test(msg) && mPropFrame) {
    return t("Frame Generation frame {0}/{1} …", mPropFrame[1], mPropFrame[2]);
  }
  if (/^(?:Stage 4c\/[56]|Stufe 4c\/[56]):/i.test(msg)) {
    return t("Generating interpolated frames …");
  }
  if (/^(?:Stage 5\/[56]|Stufe 5\/[56]):/i.test(msg)) {
    return t("Stage 5/5: H.264 MP4 encoding, audio mux & 300% video audit …");
  }
  if (/^(?:Video-Restaurierung abgeschlossen|Video restoration complete)/i.test(msg)) {
    return t("Video restoration complete ✓");
  }
  if (/^(?:Bereit für (?:erste|neue) Video-Restaurierung|Ready for video restoration)$/i.test(msg)) {
    return t("Ready for video restoration");
  }
  if (/^(?:Queued|In Warteschlange)/i.test(msg)) {
    return t("Queued …");
  }
  if (/^(?:Cancelled|Abgebrochen)$/i.test(msg)) {
    return t("Cancelled");
  }

  const mTakesAvail = msg.match(/^(\d+)\s+(?:take\(s\) ready|Version\(en\) verfügbar)/i);
  if (mTakesAvail) {
    return t("{0} take(s) ready ✓", mTakesAvail[1]);
  }

  return t(msg);
}

export interface I18nContextValue {
  locale: LocaleCode;
  setLocale: (locale: LocaleCode) => void;
  t: (key: string, ...args: (string | number)[]) => string;
}

const I18nContext = createContext<I18nContextValue>({
  locale: "en",
  setLocale: () => {},
  t: (key, ...args) => translate("en", key, ...args),
});

export interface I18nProviderProps {
  locale: LocaleCode;
  setLocale: (locale: LocaleCode) => void;
  children: ReactNode;
}

export function I18nProvider({
  locale,
  setLocale,
  children,
}: I18nProviderProps) {
  useEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.lang = locale;
    }
  }, [locale]);

  const t = useCallback(
    (key: string, ...args: (string | number)[]) =>
      translate(locale, key, ...args),
    [locale]
  );

  const value = useMemo<I18nContextValue>(
    () => ({ locale, setLocale, t }),
    [locale, setLocale, t]
  );

  return React.createElement(I18nContext.Provider, { value }, children);
}

export function useI18n(): I18nContextValue {
  return useContext(I18nContext);
}
