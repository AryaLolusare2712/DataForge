import { CLI_REDACTED, hasSensitiveCliText, redactSensitiveText } from "./cliRedaction";

export type ToastKind = "info" | "success" | "warning" | "error";

export type ToastItem = {
  id: string;
  kind: ToastKind;
  title: string;
  detail?: string;
  createdAt: number;
};

export type OutputLevel = "info" | "success" | "warn" | "error";

export type OutputEntry = {
  id: string;
  timestamp: string;
  level: OutputLevel;
  source: string;
  message: string;
};

export type CliTerminalEntry = {
  id: string;
  timestamp: string;
  source: "user" | "agent" | "system";
  actor: string;
  command: string;
  method?: string;
  mode?: "single" | "batch";
  ok: boolean;
  phase?: AgentSyncPhase;
  durationMs?: number;
  output: string;
};

export type AgentSyncPhase = "started" | "completed" | "failed" | "ui";

export type AgentSyncEvent = {
  opId: string;
  phase: AgentSyncPhase;
  actor: string;
  method: string;
  summary: string;
  targetRoute?: string;
  targetQuery?: string;
  splitRoute?: string;
  refreshScopes?: string[];
  gpuAction?: { power?: "on" | "off" | "toggle"; target?: string };
  timestamp: string;
  durationMs?: number;
  error?: string;
};

type ToastListener = (items: ToastItem[]) => void;
type OutputListener = (entries: OutputEntry[]) => void;
type CliFeedListener = (entries: CliTerminalEntry[]) => void;
type WorkspacePickListener = () => void;
type AgentSyncListener = (event: AgentSyncEvent) => void;

const MAX_TOASTS = 4;
const MAX_OUTPUT_ENTRIES = 100;
const MAX_CLI_FEED_ENTRIES = 150;

let nextId = 1;
let toasts: ToastItem[] = [];
let outputEntries: OutputEntry[] = [];
let cliFeedEntries: CliTerminalEntry[] = [];
const toastTimers = new Map<string, ReturnType<typeof setTimeout>>();
const toastListeners = new Set<ToastListener>();
const outputListeners = new Set<OutputListener>();
const cliFeedListeners = new Set<CliFeedListener>();
const workspacePickListeners = new Set<WorkspacePickListener>();
const agentCommandListeners = new Set<AgentSyncListener>();
const agentPageListeners = new Set<AgentSyncListener>();

function notifyToasts() {
  const snapshot = toasts.slice();
  for (const listener of toastListeners) {
    listener(snapshot);
  }
}

function notifyOutput() {
  const snapshot = outputEntries.slice();
  for (const listener of outputListeners) {
    listener(snapshot);
  }
}

function notifyCliFeed() {
  const snapshot = cliFeedEntries.slice();
  for (const listener of cliFeedListeners) {
    listener(snapshot);
  }
}

function formatTimestamp(date: Date): string {
  const hh = String(date.getHours()).padStart(2, "0");
  const mm = String(date.getMinutes()).padStart(2, "0");
  const ss = String(date.getSeconds()).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}

export function dismissToast(id: string): void {
  const timer = toastTimers.get(id);
  if (timer !== undefined) {
    clearTimeout(timer);
    toastTimers.delete(id);
  }
  const prevLen = toasts.length;
  toasts = toasts.filter((item) => item.id !== id);
  if (toasts.length !== prevLen) {
    notifyToasts();
  }
}

export function pushToast(input: {
  kind: ToastKind;
  title: string;
  detail?: string;
  durationMs?: number;
}): string {
  const id = `toast-${nextId++}`;
  const item: ToastItem = {
    id,
    kind: input.kind,
    title: redactSensitiveText(input.title),
    detail: input.detail === undefined ? undefined : redactSensitiveText(input.detail),
    createdAt: Date.now(),
  };

  while (toasts.length >= MAX_TOASTS) {
    const oldest = toasts.shift();
    if (oldest) {
      const oldestTimer = toastTimers.get(oldest.id);
      if (oldestTimer !== undefined) {
        clearTimeout(oldestTimer);
        toastTimers.delete(oldest.id);
      }
    }
  }
  toasts = [...toasts, item];
  notifyToasts();

  const timeoutMs =
    input.durationMs ?? (input.kind === "error" || input.kind === "warning" ? 7000 : 4500);
  if (timeoutMs > 0) {
    const timer = setTimeout(() => dismissToast(id), timeoutMs);
    toastTimers.set(id, timer);
  }
  return id;
}

export function appendOutput(input: {
  level: OutputLevel;
  source: string;
  message: string;
}): void {
  const entry: OutputEntry = {
    id: `out-${nextId++}`,
    timestamp: formatTimestamp(new Date()),
    level: input.level,
    source: redactSensitiveText(input.source),
    message: redactSensitiveText(input.message),
  };
  const combined = [...outputEntries, entry];
  outputEntries =
    combined.length > MAX_OUTPUT_ENTRIES
      ? combined.slice(combined.length - MAX_OUTPUT_ENTRIES)
      : combined;
  notifyOutput();
}

export function clearOutput(): void {
  if (outputEntries.length === 0) return;
  outputEntries = [];
  notifyOutput();
}

export function getToasts(): ToastItem[] {
  return toasts.slice();
}

export function getOutputEntries(): OutputEntry[] {
  return outputEntries.slice();
}

export function subscribeToasts(listener: ToastListener): () => void {
  toastListeners.add(listener);
  return () => {
    toastListeners.delete(listener);
  };
}

export function subscribeOutput(listener: OutputListener): () => void {
  outputListeners.add(listener);
  return () => {
    outputListeners.delete(listener);
  };
}

export function requestWorkspacePick(): void {
  for (const listener of workspacePickListeners) {
    listener();
  }
}

export function subscribeWorkspacePick(listener: WorkspacePickListener): () => void {
  workspacePickListeners.add(listener);
  return () => {
    workspacePickListeners.delete(listener);
  };
}

export function dispatchAgentSync(event: AgentSyncEvent): void {
  if (agentCommandListeners.size > 0) {
    for (const listener of agentCommandListeners) {
      listener(event);
    }
    return;
  }
  notifyAgentPageSubscribers(event);
}

export function subscribeAgentCommands(listener: AgentSyncListener): () => void {
  agentCommandListeners.add(listener);
  return () => {
    agentCommandListeners.delete(listener);
  };
}

export function notifyAgentPageSubscribers(event: AgentSyncEvent): void {
  for (const listener of agentPageListeners) {
    listener(event);
  }
}

export function subscribeAgentPageSync(listener: AgentSyncListener): () => void {
  agentPageListeners.add(listener);
  return () => {
    agentPageListeners.delete(listener);
  };
}

export function subscribeRefreshScopes(
  scopes: readonly string[],
  handler: (event: AgentSyncEvent) => void,
): () => void {
  return subscribeAgentPageSync((event) => {
    const incoming = event.refreshScopes ?? [];
    if (incoming.some((scope) => scope === "*" || scopes.includes(scope))) {
      handler(event);
    }
  });
}

export function appendCliFeed(input: {
  source: "user" | "agent" | "system";
  actor: string;
  command: string;
  method?: string;
  mode?: "single" | "batch";
  ok: boolean;
  phase?: AgentSyncPhase;
  durationMs?: number;
  output: string;
}): void {
  // A result/error may echo a secret without its field name; withhold the whole entry.
  const sensitive = hasSensitiveCliText(input.command)
    || hasSensitiveCliText(input.actor)
    || hasSensitiveCliText(input.method ?? "")
    || hasSensitiveCliText(input.output);
  const entry: CliTerminalEntry = {
    id: `cli-${nextId++}`,
    timestamp: formatTimestamp(new Date()),
    source: input.source,
    actor: sensitive ? CLI_REDACTED : input.actor,
    command: sensitive ? CLI_REDACTED : input.command,
    method: sensitive ? CLI_REDACTED : input.method,
    mode: input.mode,
    ok: input.ok,
    phase: input.phase,
    durationMs: input.durationMs,
    output: sensitive ? CLI_REDACTED : input.output,
  };
  const combined = [...cliFeedEntries, entry];
  cliFeedEntries =
    combined.length > MAX_CLI_FEED_ENTRIES
      ? combined.slice(combined.length - MAX_CLI_FEED_ENTRIES)
      : combined;
  notifyCliFeed();
}

export function clearCliFeed(): void {
  if (cliFeedEntries.length === 0) return;
  cliFeedEntries = [];
  notifyCliFeed();
}

export function getCliFeed(): CliTerminalEntry[] {
  return cliFeedEntries.slice();
}

export function subscribeCliFeed(listener: CliFeedListener): () => void {
  cliFeedListeners.add(listener);
  listener(cliFeedEntries.slice());
  return () => {
    cliFeedListeners.delete(listener);
  };
}

export function resetWorkbenchBus(): void {
  for (const timer of toastTimers.values()) {
    clearTimeout(timer);
  }
  toastTimers.clear();
  toasts = [];
  outputEntries = [];
  cliFeedEntries = [];
  agentCommandListeners.clear();
  agentPageListeners.clear();
  notifyToasts();
  notifyOutput();
  notifyCliFeed();
}
