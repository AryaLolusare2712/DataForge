import type {
  StudioBakeMode,
  StudioExportFormat,
  StudioStreamSurgeryMode,
} from "./desktopIpc";

export type StudioCellTab = "all" | "runtime" | "finetune" | "steering" | "runs";
export type EvalCellTab = "all" | "adapters" | "surgery" | "steering" | "export";

export type StudioDraft = {
  activeCell?: StudioCellTab;
  gpuPowerOn?: boolean;
  preferredGpuTarget?: string;
  collapsedCells?: string[];
  baseModel?: string;
  manifestId?: string;
  customModelSelected?: boolean;
  epochs?: string;
  loraR?: string;
  learningRate?: string;
  lisaLayers?: string;
  vaccineVectorId?: string;
  traitName?: string;
  layerFraction?: string;
  pairPrompt?: string;
  positiveResp?: string;
  negativeResp?: string;
};

export type EvalDraft = {
  selectedRunId?: string;
  selectedVectorId?: string;
  exportRunId?: string;
  exportVectorId?: string;
  streamVectorId?: string;
  activeCell?: EvalCellTab;
  collapsedCells?: string[];
  adapterPrompt?: string;
  adapterBatchMode?: boolean;
  prompt?: string;
  steeringBatchMode?: boolean;
  alpha?: string;
  bakeMode?: StudioBakeMode;
  exportFormat?: StudioExportFormat;
  exportBakeMode?: StudioBakeMode;
  exportOutputName?: string;
  streamSourcePath?: string;
  streamMode?: StudioStreamSurgeryMode;
  streamAlpha?: string;
  streamLayerScale?: string;
  streamLayersText?: string;
  streamOutputName?: string;
};

const STUDIO_PREFIX = "dataforge.desktop.studioDraft.v1:";
const EVAL_PREFIX = "dataforge.desktop.evalDraft.v1:";
const memoryFallback = new Map<string, string>();

function readRaw(key: string): string | null {
  if (memoryFallback.has(key)) return memoryFallback.get(key)!;
  try {
    return window.sessionStorage.getItem(key);
  } catch {
    return memoryFallback.get(key) ?? null;
  }
}

function writeRaw(key: string, value: string): void {
  memoryFallback.set(key, value);
  try {
    window.sessionStorage.setItem(key, value);
  } catch {
    // Session memory fallback stays active if sessionStorage is restricted.
  }
}

function removeByPrefix(prefix: string, wsKey?: string): void {
  if (wsKey) {
    const exact = `${prefix}${wsKey}`;
    memoryFallback.delete(exact);
    try {
      window.sessionStorage.removeItem(exact);
    } catch {
      // Ignore storage access errors.
    }
    return;
  }
  for (const k of [...memoryFallback.keys()]) {
    if (k.startsWith(prefix)) memoryFallback.delete(k);
  }
  try {
    const keys: string[] = [];
    for (let i = 0; i < window.sessionStorage.length; i += 1) {
      const key = window.sessionStorage.key(i);
      if (key && key.startsWith(prefix)) keys.push(key);
    }
    for (const key of keys) window.sessionStorage.removeItem(key);
  } catch {
    // Ignore storage access errors.
  }
}

function loadJson<T>(prefix: string, wsKey: string): T {
  const raw = readRaw(`${prefix}${wsKey}`);
  if (!raw) return {} as T;
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? (parsed as T) : ({} as T);
  } catch {
    return {} as T;
  }
}

export function loadStudioDraft(wsKey: string): StudioDraft {
  return loadJson<StudioDraft>(STUDIO_PREFIX, wsKey);
}

export function saveStudioDraft(wsKey: string, partial: Partial<StudioDraft>): void {
  const current = loadStudioDraft(wsKey);
  writeRaw(`${STUDIO_PREFIX}${wsKey}`, JSON.stringify({ ...current, ...partial }));
}

export function loadEvalDraft(wsKey: string): EvalDraft {
  return loadJson<EvalDraft>(EVAL_PREFIX, wsKey);
}

export function saveEvalDraft(wsKey: string, partial: Partial<EvalDraft>): void {
  const current = loadEvalDraft(wsKey);
  writeRaw(`${EVAL_PREFIX}${wsKey}`, JSON.stringify({ ...current, ...partial }));
}

export function clearStudioDrafts(wsKey?: string): void {
  removeByPrefix(STUDIO_PREFIX, wsKey);
  removeByPrefix(EVAL_PREFIX, wsKey);
}
