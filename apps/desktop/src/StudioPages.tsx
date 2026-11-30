import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import {
  DesktopIpcError,
  desktopIpc,
  type BackendStatus,
  type StudioAdapterComparison,
  type StudioBakeMode,
  type StudioColabSpec,
  type StudioComparison,
  type StudioExecutionMode,
  type StudioExportFormat,
  type StudioLocalDevicePreference,
  type StudioLocalProbeResult,
  type StudioModelExportResult,
  type StudioOverview,
  type StudioPair,
  type StudioRun,
  type StudioStreamBakeResult,
  type StudioStreamSurgeryMode,
  type StudioVector,
  type WorkspaceResult,
} from "./desktopIpc";
import { useI18n, type TranslationKey } from "./i18n";
import { VectorInspectorSection, WeightInspectorSection } from "./WeightVectorInspector";

export interface StudioPageProps {
  ready: boolean;
  workspace?: WorkspaceResult;
  backend?: BackendStatus;
  onChooseWorkspace?: () => void;
  onInitializeWorkspace?: () => void;
}

function ColabCell({
  index,
  status = "idle",
  ariaLabelledBy,
  className,
  children,
}: {
  index: number;
  status?: "idle" | "active" | "done";
  ariaLabelledBy?: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section
      className={`colab-cell${className ? ` ${className}` : ""}`}
      aria-labelledby={ariaLabelledBy}
    >
      <div className="colab-gutter" aria-hidden="true">
        <span className={`colab-play colab-play-${status}`}>
          {status === "done" ? "✓" : "▶"}
        </span>
        <span className="colab-index">[{index}]</span>
      </div>
      <div className="colab-cell-body">{children}</div>
    </section>
  );
}

function NotebookToolbar<T extends string>({
  tabs,
  active,
  onSelect,
  ariaLabel,
  runtimeBadge,
}: {
  tabs: { id: T; label: string }[];
  active: T;
  onSelect: (id: T) => void;
  ariaLabel: string;
  runtimeBadge: string;
}) {
  return (
    <div className="studio-notebook-bar">
      <div className="notebook-tabs" role="tablist" aria-label={ariaLabel}>
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={active === tab.id}
            className={`notebook-tab${active === tab.id ? " active" : ""}`}
            onClick={() => onSelect(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </div>
      <span className="notebook-runtime-pill">{runtimeBadge}</span>
    </div>
  );
}

const MODEL_PRESETS = [
  { id: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit", labelKey: "studio.modelPresetTinyQwen3" },
  { id: "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit", labelKey: "studio.modelPresetTinyQwen25" },
  { id: "unsloth/Llama-3.2-1B-Instruct-bnb-4bit", labelKey: "studio.modelPresetSmallLlama" },
  { id: "unsloth/Qwen2.5-3B-Instruct-bnb-4bit", labelKey: "studio.modelPresetFast" },
  { id: "unsloth/Llama-3.2-3B-Instruct-bnb-4bit", labelKey: "studio.modelPresetCompact" },
  { id: "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", labelKey: "studio.modelPresetStrong" },
  { id: "unsloth/gemma-2-2b-it-bnb-4bit", labelKey: "studio.modelPresetLight" },
  { id: "facebook/nllb-200-distilled-600M", labelKey: "studio.modelPresetNllb600m" },
  { id: "Qwen/Qwen2.5-0.5B-Instruct", labelKey: "studio.modelPresetLocalQwen25" },
  { id: "Qwen/Qwen3-0.6B", labelKey: "studio.modelPresetLocalQwen3" },
] as const;

const ACTIVE_RUN_STATUSES = new Set([
  "queued",
  "allocating_gpu",
  "uploading_dataset",
  "running_training",
  "downloading_adapter",
  "downloading_artifacts",
  "exporting_model",
  "running",
]);

const SEQ2SEQ_MODEL_MARKERS = ["nllb", "m2m100", "mbart", "opus-mt", "helsinki-nlp/", "mt5"];

function isSeq2SeqModelName(baseModel: string): boolean {
  const lowered = baseModel.toLowerCase();
  return SEQ2SEQ_MODEL_MARKERS.some((marker) => lowered.includes(marker));
}

function parseBatchLines(raw: string): string[] {
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .slice(0, 16);
}

function formatRunDuration(createdAt: string, updatedAt: string): string {
  const start = Date.parse(createdAt);
  const end = Date.parse(updatedAt);
  if (!Number.isFinite(start) || !Number.isFinite(end)) return "";
  const secs = Math.max(0, Math.round((end - start) / 1000));
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
}

function formatTelemetryEvent(ev: Record<string, unknown>): string {
  const stage = String(ev.stage ?? "event");
  const metrics = ["step", "epoch", "loss", "export_format", "bake_mode", "layer_index", "prompt_count", "size_bytes"]
    .filter((k) => ev[k] !== undefined && ev[k] !== null)
    .map((k) => `${k}=${String(ev[k])}`);
  return metrics.length > 0 ? `[${stage}] ${metrics.join(" · ")}` : `[${stage}]`;
}

function readQueryParamFromHash(name: string): string {
  const hash = window.location.hash;
  const qIdx = hash.indexOf("?");
  if (qIdx < 0) return "";
  return new URLSearchParams(hash.slice(qIdx + 1)).get(name) ?? "";
}

const readDatasetParamFromHash = () => readQueryParamFromHash("dataset");

function formatStudioError(err: unknown, t: (key: TranslationKey) => string): string {
  if (!(err instanceof DesktopIpcError)) return t("common.error.action");
  if (err.diagnostic.code === "DF812") return t("studio.errorTargetMissing");
  if (err.diagnostic.code === "DF099") return t("studio.errorColabRuntime");
  return `${t("common.error.action")} (${err.diagnostic.code})`;
}

function formatRunStatus(status: string, t: (key: TranslationKey) => string): string {
  const keyMap: Record<string, TranslationKey> = {
    allocating_gpu: "studio.runStatus.allocating_gpu",
    uploading_dataset: "studio.runStatus.uploading_dataset",
    running_training: "studio.runStatus.running_training",
    downloading_adapter: "studio.runStatus.downloading_adapter",
    downloading_artifacts: "studio.runStatus.downloading_artifacts",
    exporting_model: "studio.runStatus.exporting_model",
    completed: "studio.runStatus.completed",
    failed: "studio.runStatus.failed",
    ready_for_colab_notebook: "studio.runStatus.ready_for_colab_notebook",
  };
  return keyMap[status] ? t(keyMap[status]) : status;
}

export function ModelStudioPage({
  ready,
  workspace,
  backend,
  onChooseWorkspace,
  onInitializeWorkspace,
}: StudioPageProps) {
  const { t } = useI18n();
  const [overview, setOverview] = useState<StudioOverview | null>(null);
  const [specs, setSpecs] = useState<StudioColabSpec[]>([]);
  const [pairs, setPairs] = useState<StudioPair[]>([]);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [showColabConfig, setShowColabConfig] = useState(true);
  const [activeCell, setActiveCell] = useState<"all" | "runtime" | "finetune" | "steering" | "runs">("all");
  const colabInitRef = useRef(false);

  // Colab & Local Compute config
  const [clientId, setClientId] = useState("");
  const [defaultSpec, setDefaultSpec] = useState("gpu_t4");
  const [executionMode, setExecutionMode] = useState<StudioExecutionMode>("notebook_fallback");
  const [allowGpuFallback, setAllowGpuFallback] = useState(false);
  const [localPython, setLocalPython] = useState("");
  const [localDevice, setLocalDevice] = useState<StudioLocalDevicePreference>("auto");
  const [localProbe, setLocalProbe] = useState<StudioLocalProbeResult | null>(null);
  const [probingLocal, setProbingLocal] = useState(false);

  // Unsloth fine-tune form
  const [baseModel, setBaseModel] = useState<string>(MODEL_PRESETS[0].id);
  const [customModelSelected, setCustomModelSelected] = useState(false);
  const [manifestId, setManifestId] = useState("");
  const [epochs, setEpochs] = useState("1");
  const [loraR, setLoraR] = useState("16");
  const [learningRate, setLearningRate] = useState("0.0002");
  const [lisaLayers, setLisaLayers] = useState("0");
  const [vaccineVectorId, setVaccineVectorId] = useState("");

  // Contrastive pair & steering extraction form
  const [traitName, setTraitName] = useState("concise_technical");
  const [pairPrompt, setPairPrompt] = useState("");
  const [positiveResp, setPositiveResp] = useState("");
  const [negativeResp, setNegativeResp] = useState("");
  const [layerFraction, setLayerFraction] = useState("0.6");

  const refreshAll = useCallback(async () => {
    if (!ready) return;
    const [ov, specRes, pairRes] = await Promise.all([
      desktopIpc.studioOverview(),
      desktopIpc.studioColabSpecs(),
      desktopIpc.studioPairsList(""),
    ]);
    setOverview(ov);
    setSpecs(specRes.specs);
    setPairs(pairRes.pairs);
    setClientId((prev) => prev || ov.colab.client_id);
    setDefaultSpec((prev) => prev || ov.colab.default_spec);
    setExecutionMode(ov.colab.execution_mode);
    setAllowGpuFallback(Boolean(ov.colab.allow_gpu_fallback));
    setLocalPython((prev) => prev || ov.colab.local_python || "");
    if (ov.colab.local_device) {
      setLocalDevice(ov.colab.local_device);
    }
    if (!colabInitRef.current) {
      colabInitRef.current = true;
      setShowColabConfig(!ov.colab.connected);
    }
    const hashDataset = readDatasetParamFromHash();
    setManifestId((prev) => {
      if (hashDataset && ov.datasets.some((d) => d.manifestArtifactId === hashDataset)) {
        return hashDataset;
      }
      if (prev && ov.datasets.some((d) => d.manifestArtifactId === prev)) {
        return prev;
      }
      return ov.datasets[0]?.manifestArtifactId ?? "";
    });
  }, [ready]);

  useEffect(() => {
    void refreshAll().catch(() => setErrorMsg(t("common.error.action")));
  }, [refreshAll, t]);

  useEffect(() => {
    const syncHashDataset = () => {
      const ds = readDatasetParamFromHash();
      if (ds) setManifestId(ds);
    };
    window.addEventListener("hashchange", syncHashDataset);
    return () => window.removeEventListener("hashchange", syncHashDataset);
  }, []);

  const hasActiveRun = (overview?.runs ?? []).some((run) => ACTIVE_RUN_STATUSES.has(run.status));
  const hasCompletedFinetune = (overview?.runs ?? []).some(
    (run) => run.kind === "finetune" && run.status === "completed",
  );

  useEffect(() => {
    if (!ready || !hasActiveRun) return;
    const timer = window.setInterval(() => {
      void refreshAll().catch(() => undefined);
    }, 3000);
    return () => window.clearInterval(timer);
  }, [ready, hasActiveRun, refreshAll]);

  async function runBusy(fn: () => Promise<void>) {
    if (busy) return;
    setBusy(true);
    setErrorMsg(null);
    setNotice(null);
    try {
      await fn();
      await refreshAll();
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setBusy(false);
    }
  }

  if (!ready) {
    return (
      <ColabCell index={1} status="idle">
        <p className="d5-empty">{t("empty.studio.body")}</p>
        {onChooseWorkspace && (
          <div className="studio-empty-actions">
            <button
              className="primary-action"
              type="button"
              onClick={onChooseWorkspace}
              disabled={backend ? backend.state !== "connected" : false}
            >
              {t("home.openWorkspace")}
            </button>
            {workspace?.state === "missing" && onInitializeWorkspace && (
              <button
                className="secondary-action"
                type="button"
                onClick={onInitializeWorkspace}
              >
                {t("home.createWorkspace")}
              </button>
            )}
          </div>
        )}
      </ColabCell>
    );
  }

  const hasRuns = (overview?.runs.length ?? 0) > 0;
  const studioTabs: { id: "all" | "runtime" | "finetune" | "steering" | "runs"; label: string }[] = [
    { id: "all", label: t("studio.cellAll") },
    { id: "runtime", label: t("studio.cellRuntime") },
    { id: "finetune", label: t("studio.cellFinetune") },
    { id: "steering", label: t("studio.cellSteering") },
    ...(hasRuns ? [{ id: "runs" as const, label: t("studio.cellRuns") }] : []),
  ];
  const studioRuntimeBadge =
    executionMode === "local"
      ? (localProbe?.accelerator?.toUpperCase() || "LOCAL")
      : (overview?.colab.connected ? "COLAB GPU" : "COLAB");

  return (
    <div className="studio-stack">
      <NotebookToolbar
        tabs={studioTabs}
        active={activeCell}
        onSelect={setActiveCell}
        ariaLabel={t("studio.cellsAria")}
        runtimeBadge={studioRuntimeBadge}
      />
      {notice && <div className="source-result" role="status">{notice}</div>}
      {errorMsg && <div className="action-error" role="alert">{errorMsg}</div>}

      {(activeCell === "all" || activeCell === "runtime") && (
      <ColabCell
        index={1}
        status={executionMode === "local" || overview?.colab.connected ? "done" : "active"}
        ariaLabelledBy="colab-bridge-title"
      >
        <div className="d5-toolbar">
          <div>
            <h2 id="colab-bridge-title">{t("studio.colabTitle")}</h2>
            <p className="d5-subcopy">{t("studio.colabSubtitle")}</p>
            <p className="d5-subcopy">{t("studio.gpuAutoShutdownNote")}</p>
          </div>
          <div className="d5-actions">
            <span
              className={`d5-capability-state ${
                executionMode === "local" || overview?.colab.connected ? "ready" : "pending"
              }`}
            >
              {executionMode === "local"
                ? t("studio.localModeBadge")
                : overview?.colab.connected
                  ? t("studio.colabConnected")
                  : t("studio.colabFallbackBadge")}
            </span>
            <button
              type="button"
              className="secondary-action"
              aria-expanded={showColabConfig}
              onClick={() => setShowColabConfig((prev) => !prev)}
            >
              {t("studio.colabSettingsToggle")}
            </button>
          </div>
        </div>
        <div className="studio-form-grid">
          <label className="studio-field">
            <span>{t("studio.gpuSpec")}</span>
            <select
              value={defaultSpec}
              onChange={(e) => setDefaultSpec(e.currentTarget.value)}
              disabled={busy}
            >
              {(specs.length > 0 ? specs : [{ spec_id: "gpu_t4", accelerator_type: "NVIDIA_TESLA_T4", vram_gb: 16, eligible: true }]).map((item) => {
                const id = item.spec_id ?? item.acceleratorType ?? "gpu_t4";
                const shapeTag = item.shape === "SHAPE_HIGHMEM" ? " · High-RAM" : "";
                return (
                  <option key={id} value={id} disabled={item.eligible === false}>
                    {item.accelerator_type ?? item.acceleratorType ?? id}
                    {shapeTag}
                    {item.vram_gb ? ` (${item.vram_gb} GB)` : ""}
                  </option>
                );
              })}
            </select>
          </label>
          {showColabConfig && (
            <>
              <label className="studio-field">
                <span>{t("studio.clientId")}</span>
                <input
                  type="text"
                  value={clientId}
                  placeholder="123456-abc.apps.googleusercontent.com"
                  onChange={(e) => setClientId(e.currentTarget.value)}
                  disabled={busy}
                />
              </label>
              <label className="studio-field">
                <span>{t("studio.executionMode")}</span>
                <select
                  value={executionMode}
                  onChange={(e) => setExecutionMode(e.currentTarget.value as StudioExecutionMode)}
                  disabled={busy}
                >
                  <option value="notebook_fallback">{t("studio.modeNotebook")}</option>
                  <option value="colab_api">{t("studio.modeColabApi")}</option>
                  <option value="local">{t("studio.modeLocal")}</option>
                </select>
              </label>
              {executionMode === "local" ? (
                <>
                  <label className="studio-field">
                    <span>{t("studio.localPythonPath")}</span>
                    <input
                      type="text"
                      value={localPython}
                      placeholder={t("studio.localPythonPlaceholder")}
                      onChange={(e) => setLocalPython(e.currentTarget.value)}
                      disabled={busy || probingLocal}
                    />
                  </label>
                  <label className="studio-field">
                    <span>{t("studio.localDevice")}</span>
                    <select
                      value={localDevice}
                      onChange={(e) => setLocalDevice(e.currentTarget.value as StudioLocalDevicePreference)}
                      disabled={busy || probingLocal}
                    >
                      <option value="auto">{t("studio.localDeviceAuto")}</option>
                      <option value="cuda">CUDA (NVIDIA GPU)</option>
                      <option value="mps">Apple MPS (Metal)</option>
                      <option value="cpu">CPU</option>
                    </select>
                  </label>
                </>
              ) : (
                <label className="studio-checkbox studio-span-full">
                  <input
                    type="checkbox"
                    checked={allowGpuFallback}
                    onChange={(e) => setAllowGpuFallback(e.currentTarget.checked)}
                    disabled={busy}
                  />
                  <span>
                    {t("studio.allowGpuFallback")}
                    <small className="d5-subcopy"> {t("studio.allowGpuFallbackNote")}</small>
                  </span>
                </label>
              )}
            </>
          )}
        </div>
        {showColabConfig && executionMode === "local" && localProbe && (
          <div className="studio-stack" data-testid="local-probe-panel" aria-live="polite">
            <div className="d5-toolbar">
              <strong>{t("studio.localProbeTitle")}</strong>
              <span className="d5-badge">
                {`${localProbe.accelerator.toUpperCase()}${
                  localProbe.cuda_device_name ? ` (${localProbe.cuda_device_name})` : ""
                } · ${localProbe.system_ram_gb} GB RAM${
                  localProbe.cuda_vram_gb > 0 ? ` · ${localProbe.cuda_vram_gb} GB VRAM` : ""
                } · ${localProbe.disk_free_gb} GB`}
              </span>
            </div>
            <div className="d5-actions">
              <span className={`d5-capability-state ${localProbe.finetune_ready ? "ready" : "pending"}`}>
                {localProbe.finetune_ready ? t("studio.localReadyFinetune") : t("studio.localMissingDeps")}
              </span>
              <span className={`d5-capability-state ${localProbe.steering_ready ? "ready" : "pending"}`}>
                {t("studio.localReadySteering")}
              </span>
              <span className={`d5-capability-state ${localProbe.streaming_surgery_ready ? "ready" : "pending"}`}>
                {t("studio.localReadySurgery")}
              </span>
            </div>
            {localProbe.probe_error && <div className="action-error">{localProbe.probe_error}</div>}
            {localProbe.install_hint && (
              <p className="d5-subcopy">
                {t("studio.localInstallHint")} <code>{localProbe.install_hint}</code>
              </p>
            )}
            {localProbe.tier_recommendations.length > 0 && (
              <ul className="studio-pair-list">
                {localProbe.tier_recommendations.map((rec) => (
                  <li key={rec.tier} className="studio-pair-item">
                    <strong>{rec.tier}</strong> [{rec.status}]: {rec.note}
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
        {showColabConfig && (
          <div className="d5-actions">
            <button
              type="button"
              className="primary-action"
              disabled={busy}
              onClick={() => void runBusy(async () => {
                const localCustomized =
                  executionMode === "local" ||
                  localPython.trim() !== (overview?.colab.local_python ?? "") ||
                  localDevice !== (overview?.colab.local_device ?? "auto");
                if (localCustomized) {
                  await desktopIpc.studioColabConfigure(
                    clientId.trim(),
                    defaultSpec,
                    executionMode,
                    allowGpuFallback,
                    localPython.trim(),
                    localDevice,
                  );
                } else {
                  await desktopIpc.studioColabConfigure(
                    clientId.trim(),
                    defaultSpec,
                    executionMode,
                    allowGpuFallback,
                  );
                }
                setNotice(t("studio.colabSaved"));
              })}
            >
              {t("studio.saveColabConfig")}
            </button>
            {executionMode === "local" && (
              <button
                type="button"
                className="secondary-action"
                disabled={busy || probingLocal}
                onClick={() => {
                  setProbingLocal(true);
                  setErrorMsg(null);
                  void desktopIpc
                    .studioLocalProbe(localPython.trim() || undefined)
                    .then((res) => setLocalProbe(res))
                    .catch((err) => setErrorMsg(formatStudioError(err, t)))
                    .finally(() => setProbingLocal(false));
                }}
              >
                {probingLocal ? t("studio.localProbing") : t("studio.localProbeBtn")}
              </button>
            )}
            <button
              type="button"
              className="secondary-action"
              disabled={busy}
              onClick={() => void runBusy(async () => {
                const res = await desktopIpc.studioColabLogin("", true);
                if (res) setNotice(t("studio.colabLoginSuccess"));
              })}
            >
              {t("studio.colabLoginJson")}
            </button>
            {clientId.trim() && (
              <button
                type="button"
                className="secondary-action"
                disabled={busy}
                onClick={() => void runBusy(async () => {
                  const res = await desktopIpc.studioColabLogin(clientId.trim(), false);
                  if (res) setNotice(t("studio.colabLoginSuccess"));
                })}
              >
                {t("studio.colabLoginClientId")}
              </button>
            )}
          </div>
        )}
      </ColabCell>
      )}

      {(activeCell === "all" || activeCell === "finetune") && (
      <ColabCell
        index={2}
        status={hasCompletedFinetune ? "done" : manifestId ? "active" : "idle"}
        ariaLabelledBy="unsloth-ft-title"
      >
        <div className="d5-toolbar">
          <div>
            <h2 id="unsloth-ft-title">{t("studio.finetuneTitle")}</h2>
            <p className="d5-subcopy">{t("studio.finetuneSubtitle")}</p>
          </div>
        </div>
        {overview && overview.datasets.length === 0 ? (
          <div className="studio-empty-guide" role="status">
            <strong>{t("studio.noDatasetTitle")}</strong>
            <p>{t("studio.noDatasetBody")}</p>
            <a className="secondary-action" href="#/sources">{t("studio.goToImport")}</a>
          </div>
        ) : (
          <>
            <div className="studio-form-grid">
              <label className="studio-field">
                <span>{t("studio.dataset")}</span>
                <select
                  value={manifestId}
                  onChange={(e) => setManifestId(e.currentTarget.value)}
                  disabled={busy}
                >
                  <option value="">{t("studio.chooseDataset")}</option>
                  {(overview?.datasets ?? []).map((ds) => (
                    <option key={ds.manifestArtifactId} value={ds.manifestArtifactId}>
                      {ds.displayName ?? ds.datasetId ?? ds.manifestArtifactId} ({ds.counts?.accepted ?? 0})
                    </option>
                  ))}
                </select>
              </label>
              <label className="studio-field">
                <span>{t("studio.baseModel")}</span>
                <select
                  value={customModelSelected ? "__custom__" : baseModel}
                  onChange={(e) => {
                    const chosen = e.currentTarget.value;
                    if (chosen === "__custom__") {
                      setCustomModelSelected(true);
                    } else {
                      setCustomModelSelected(false);
                      setBaseModel(chosen);
                    }
                  }}
                  disabled={busy}
                >
                  {MODEL_PRESETS.map((preset) => (
                    <option key={preset.id} value={preset.id}>{t(preset.labelKey)}</option>
                  ))}
                  <option value="__custom__">{t("studio.modelPresetCustom")}</option>
                </select>
              </label>
              {customModelSelected && (
                <label className="studio-field">
                  <span>{t("studio.baseModel")}</span>
                  <input
                    type="text"
                    value={baseModel}
                    onChange={(e) => setBaseModel(e.currentTarget.value)}
                    disabled={busy}
                  />
                </label>
              )}
              <label className="studio-field">
                <span>{t("studio.epochs")}</span>
                <input type="number" min={1} max={20} value={epochs} onChange={(e) => setEpochs(e.currentTarget.value)} disabled={busy} />
              </label>
            </div>
            <details className="d5-advanced">
              <summary>{t("studio.advancedOptions")}</summary>
              <div className="studio-form-grid studio-advanced-grid">
                <label className="studio-field">
                  <span>{t("studio.loraRank")}</span>
                  <select value={loraR} onChange={(e) => setLoraR(e.currentTarget.value)} disabled={busy}>
                    {["4", "8", "16", "32", "64"].map((r) => <option key={r} value={r}>r={r}</option>)}
                  </select>
                </label>
                <label className="studio-field">
                  <span>{t("studio.learningRate")}</span>
                  <input type="text" value={learningRate} onChange={(e) => setLearningRate(e.currentTarget.value)} disabled={busy} />
                </label>
                <label className="studio-field">
                  <span>{t("studio.lisaLayers")}</span>
                  <select value={lisaLayers} onChange={(e) => setLisaLayers(e.currentTarget.value)} disabled={busy}>
                    {["0", "1", "2", "4", "8", "16"].map((k) => (
                      <option key={k} value={k}>
                        {k === "0" ? t("studio.noneOption") : `${k} layers`}
                      </option>
                    ))}
                  </select>
                  <small className="d5-subcopy">{t("studio.lisaLayersHint")}</small>
                </label>
                <label className="studio-field">
                  <span>{t("studio.vaccineVector")}</span>
                  <select value={vaccineVectorId} onChange={(e) => setVaccineVectorId(e.currentTarget.value)} disabled={busy}>
                    <option value="">{t("studio.noneOption")}</option>
                    {(overview?.vectors ?? []).map((v) => (
                      <option key={v.vector_id} value={v.vector_id}>{v.trait} ({v.vector_id})</option>
                    ))}
                  </select>
                </label>
              </div>
            </details>
            <div className="d5-actions">
              <button
                type="button"
                className="primary-action"
                disabled={busy || !manifestId || !baseModel.trim()}
                onClick={() => void runBusy(async () => {
                  const res = await desktopIpc.studioFinetuneLaunch({
                    baseModel: baseModel.trim(),
                    manifestArtifactId: manifestId,
                    epochs,
                    loraR,
                    learningRate,
                    runtimeSpec: defaultSpec,
                    executionMode,
                    vaccineVectorId,
                    ...(Number(lisaLayers) > 0 ? { lisaLayers } : {}),
                  });
                  setNotice(`${t("studio.runCreated")}: ${res.run.run_id} (${res.run.status})`);
                })}
              >
                {t("studio.launchFinetune")}
              </button>
              {((overview?.vectors.length ?? 0) > 0 || hasCompletedFinetune) && (
                <a className="secondary-action" href="#/eval">{t("studio.openEvalLab")}</a>
              )}
            </div>
          </>
        )}
      </ColabCell>
      )}

      {(activeCell === "all" || activeCell === "steering") && (
      <ColabCell
        index={3}
        status={(overview?.vectors.length ?? 0) > 0 ? "done" : pairs.length > 0 ? "active" : "idle"}
        ariaLabelledBy="steering-extract-title"
      >
        <details className="d5-advanced studio-optional-panel" open={pairs.length > 0}>
          <summary>{t("studio.optionalSteeringSummary")}</summary>
        <div className="d5-toolbar">
          <div>
            <h2 id="steering-extract-title">{t("studio.steeringTitle")}</h2>
            <p className="d5-subcopy">{t("studio.steeringSubtitle")}</p>
          </div>
          <span className="d5-badge">{t("studio.pairsCount", { count: pairs.length })}</span>
        </div>
        <div className="studio-form-grid">
          <label className="studio-field">
            <span>{t("studio.trait")}</span>
            <input type="text" value={traitName} onChange={(e) => setTraitName(e.currentTarget.value)} disabled={busy} />
          </label>
          <label className="studio-field">
            <span>{t("studio.layerDepth", { value: layerFraction })}</span>
            <input
              type="range"
              min="0.2"
              max="0.9"
              step="0.05"
              value={layerFraction}
              onChange={(e) => setLayerFraction(e.currentTarget.value)}
              disabled={busy}
            />
          </label>
        </div>

        <div className="studio-form-grid">
          <label className="studio-field studio-span-full">
            <span>{t("studio.prompt")}</span>
            <input type="text" value={pairPrompt} onChange={(e) => setPairPrompt(e.currentTarget.value)} disabled={busy} />
          </label>
          <label className="studio-field">
            <span>{t("studio.positiveResponse")}</span>
            <textarea rows={3} value={positiveResp} onChange={(e) => setPositiveResp(e.currentTarget.value)} disabled={busy} />
          </label>
          <label className="studio-field">
            <span>{t("studio.negativeResponse")}</span>
            <textarea rows={3} value={negativeResp} onChange={(e) => setNegativeResp(e.currentTarget.value)} disabled={busy} />
          </label>
        </div>

        <div className="d5-actions">
          <button
            type="button"
            className="secondary-action"
            disabled={busy || !traitName.trim() || !pairPrompt.trim() || !positiveResp.trim() || !negativeResp.trim()}
            onClick={() => void runBusy(async () => {
              await desktopIpc.studioPairsAdd(traitName.trim(), pairPrompt.trim(), positiveResp.trim(), negativeResp.trim());
              setPairPrompt("");
              setPositiveResp("");
              setNegativeResp("");
              setNotice(t("studio.pairAdded"));
            })}
          >
            {t("studio.addPair")}
          </button>
          <button
            type="button"
            className="secondary-action"
            disabled={busy || !manifestId || !traitName.trim()}
            onClick={() => void runBusy(async () => {
              const res = await desktopIpc.studioPairsFromDataset(manifestId, traitName.trim());
              setNotice(t("studio.pairsImported", { count: res.imported_count }));
            })}
          >
            {t("studio.importPairs")}
          </button>
          <button
            type="button"
            className="primary-action"
            disabled={busy || pairs.length === 0 || !traitName.trim()}
            onClick={() => void runBusy(async () => {
              const res = await desktopIpc.studioSteeringExtract({
                baseModel: baseModel.trim(),
                traitName: traitName.trim(),
                layerFraction,
                runtimeSpec: defaultSpec,
                executionMode,
              });
              setNotice(`${t("studio.vectorExtracted")}: ${res.vector.vector_id}`);
            })}
          >
            {t("studio.extractVector")}
          </button>
        </div>

        {pairs.length > 0 && (
          <ul className="studio-pair-list">
            {pairs.slice(0, 8).map((pair) => (
              <li key={pair.pair_id} className="studio-pair-item">
                <div>
                  <strong>[{pair.trait}]</strong> {pair.prompt}
                  <div className="studio-pair-diff">
                    <span>+ {pair.positive_response}</span>
                    <span>− {pair.negative_response}</span>
                  </div>
                </div>
                <button
                  type="button"
                  className="text-action danger-action"
                  disabled={busy}
                  onClick={() => void runBusy(async () => {
                    await desktopIpc.studioPairsDelete(pair.pair_id);
                  })}
                >
                  {t("studio.delete")}
                </button>
              </li>
            ))}
          </ul>
        )}
        </details>
      </ColabCell>
      )}

      {hasRuns && (activeCell === "all" || activeCell === "runs") && (
        <ColabCell
          index={4}
          status={hasActiveRun ? "active" : "done"}
          ariaLabelledBy="studio-runs-title"
        >
          <div className="d5-toolbar">
            <h2 id="studio-runs-title">{t("studio.recentRuns")}</h2>
            <div className="welcome-actions-row">
              {hasActiveRun && <span className="d5-badge">{t("studio.activeRunPolling")}</span>}
              <button
                type="button"
                className="secondary-action"
                disabled={busy}
                onClick={() => void refreshAll()}
              >
                {t("studio.refreshRuns")}
              </button>
            </div>
          </div>
          <ul className="studio-run-list">
            {overview!.runs.slice(0, 8).map((run) => {
              const events = Array.isArray(run.events) ? run.events : [];
              const liveLossEv = [...events]
                .reverse()
                .find((ev) => ev.stage === "train_step" && typeof ev.loss === "number");
              const trainLoss = run.config_summary?.train_loss ?? liveLossEv?.loss;
              const fallbackUsed = run.config_summary?.gpu_fallback_used === true;
              const autoShutdown = run.config_summary?.gpu_auto_shutdown === true;
              const durationLabel = formatRunDuration(run.created_at, run.updated_at);
              const extractedVecId =
                run.kind === "steering_extract" && typeof run.config_summary?.vector_id === "string"
                  ? run.config_summary.vector_id
                  : "";
              const localRunHint =
                typeof run.config_summary?.local_run_hint === "string"
                  ? run.config_summary.local_run_hint
                  : "";
              const latestStage =
                events.length > 0 ? String(events[events.length - 1]?.stage ?? "event") : "";
              return (
                <li key={run.run_id} className="studio-run-item">
                  <div className="studio-run-meta">
                    <div>
                      <code>{run.run_id}</code> · <strong>{run.kind}</strong> · <span>{formatRunStatus(run.status, t)}</span>
                      {durationLabel && <span> · <span className="d5-badge">{durationLabel}</span></span>}
                      {autoShutdown && (
                        <span> · <span className="d5-badge">{t("studio.gpuAutoShutdownBadge")}</span></span>
                      )}
                      {fallbackUsed && (
                        <span> · <span className="d5-badge">{t("studio.gpuFallbackUsed")}: {run.runtime_spec}</span></span>
                      )}
                      {trainLoss !== undefined && trainLoss !== null && (
                        <span> · {t("studio.trainLossLabel")}: <strong>{String(trainLoss)}</strong></span>
                      )}
                    </div>
                    {run.artifacts.adapter_zip_path && (
                      <div className="studio-path">
                        {t("studio.adapterDownloaded")}: <code>{run.artifacts.adapter_zip_path}</code>{" "}
                        {run.kind === "finetune" && (
                          <a className="secondary-action" href={`#/eval?run=${encodeURIComponent(run.run_id)}`}>
                            {t("studio.testAdapterInEval")}
                          </a>
                        )}
                      </div>
                    )}
                    {extractedVecId && (
                      <div className="studio-path">
                        <a className="secondary-action" href={`#/eval?vector=${encodeURIComponent(extractedVecId)}`}>
                          {t("studio.openVectorInEval")}
                        </a>
                      </div>
                    )}
                    {run.artifacts.exported_model_path && (
                      <div className="studio-path">
                        {t("studio.exportArtifactPath")}: <code>{run.artifacts.exported_model_path}</code>
                      </div>
                    )}
                    {localRunHint && (
                      <div className="studio-path">
                        {t("studio.localRunHint")}: <code>{localRunHint}</code>
                      </div>
                    )}
                    {run.artifacts.notebook_path && (
                      <code className="studio-path">{run.artifacts.notebook_path}</code>
                    )}
                    {events.length > 0 && (
                      <details
                        className="studio-telemetry-details"
                        open={ACTIVE_RUN_STATUSES.has(run.status)}
                      >
                        <summary>
                          {t("studio.telemetrySummary", {
                            count: events.length,
                            latest: latestStage,
                          })}
                        </summary>
                        <ul className="studio-telemetry-list">
                          {events.slice(-12).map((ev, idx) => (
                            <li key={`${run.run_id}-ev-${idx}`}>
                              {formatTelemetryEvent(ev)}
                            </li>
                          ))}
                        </ul>
                      </details>
                    )}
                    {run.error && <div className="action-error">{run.error}</div>}
                  </div>
                </li>
              );
            })}
          </ul>
        </ColabCell>
      )}
    </div>
  );
}

export function EvalLabPage({
  ready,
  workspace,
  backend,
  onChooseWorkspace,
  onInitializeWorkspace,
}: StudioPageProps) {
  const { t } = useI18n();
  const [vectors, setVectors] = useState<StudioVector[]>([]);
  const [finetuneRuns, setFinetuneRuns] = useState<StudioRun[]>([]);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [adapterPrompt, setAdapterPrompt] = useState("");
  const [adapterBatchMode, setAdapterBatchMode] = useState(false);
  const [adapterComparison, setAdapterComparison] = useState<StudioAdapterComparison | null>(null);
  const [selectedVectorId, setSelectedVectorId] = useState("");
  const [prompt, setPrompt] = useState("");
  const [steeringBatchMode, setSteeringBatchMode] = useState(false);
  const [alpha, setAlpha] = useState("1.0");
  const [bakeMode, setBakeMode] = useState<StudioBakeMode>("none");
  const [executionMode, setExecutionMode] = useState<StudioExecutionMode>("notebook_fallback");
  const [comparison, setComparison] = useState<StudioComparison | null>(null);
  const [exportRunId, setExportRunId] = useState("");
  const [exportVectorId, setExportVectorId] = useState("");
  const [exportFormat, setExportFormat] = useState<StudioExportFormat>("gguf_q4_k_m");
  const [exportBakeMode, setExportBakeMode] = useState<StudioBakeMode>("none");
  const [exportOutputName, setExportOutputName] = useState("");
  const [exportResult, setExportResult] = useState<StudioModelExportResult | null>(null);
  const [streamSourcePath, setStreamSourcePath] = useState("");
  const [streamMode, setStreamMode] = useState<StudioStreamSurgeryMode>("orthogonalize");
  const [streamVectorId, setStreamVectorId] = useState("");
  const [streamAlpha, setStreamAlpha] = useState("1.0");
  const [streamLayerScale, setStreamLayerScale] = useState("1.0");
  const [streamLayersText, setStreamLayersText] = useState("");
  const [streamSubmodules, setStreamSubmodules] = useState<string[]>(["o_proj", "down_proj"]);
  const [streamOutputName, setStreamOutputName] = useState("");
  const [streamResult, setStreamResult] = useState<StudioStreamBakeResult | null>(null);
  const [streamingBusy, setStreamingBusy] = useState(false);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeCell, setActiveCell] = useState<"all" | "adapters" | "surgery" | "steering" | "export">("all");

  const refreshOverview = useCallback(async (preserveError = false) => {
    try {
      const ov = await desktopIpc.studioOverview();
      setVectors(ov.vectors);
      const ftRuns = ov.runs.filter((run) => run.kind === "finetune");
      setFinetuneRuns(ftRuns);
      setExecutionMode(ov.colab.execution_mode);
      const hashVector = readQueryParamFromHash("vector");
      setSelectedVectorId((prev) => {
        if (hashVector && ov.vectors.some((v) => v.vector_id === hashVector)) return hashVector;
        if (prev && ov.vectors.some((v) => v.vector_id === prev)) return prev;
        return ov.vectors[0]?.vector_id ?? "";
      });
      setStreamVectorId((prev) => {
        if (prev && ov.vectors.some((v) => v.vector_id === prev)) return prev;
        return ov.vectors[0]?.vector_id ?? "";
      });
      const selectable = ftRuns.filter((run) => Boolean(run.artifacts.adapter_zip_path));
      const hashRun = readQueryParamFromHash("run");
      const preferredRunId =
        hashRun && selectable.some((run) => run.run_id === hashRun)
          ? hashRun
          : selectable[0]?.run_id ?? "";
      setSelectedRunId((prev) => {
        if (hashRun && selectable.some((run) => run.run_id === hashRun)) return hashRun;
        if (prev && selectable.some((run) => run.run_id === prev)) return prev;
        return preferredRunId;
      });
      setExportRunId((prev) => {
        if (prev && selectable.some((run) => run.run_id === prev)) return prev;
        return preferredRunId;
      });
    } catch {
      if (!preserveError) setErrorMsg(t("common.error.action"));
    }
  }, [t]);

  useEffect(() => {
    if (!ready) return;
    void refreshOverview();
  }, [ready, refreshOverview]);

  useEffect(() => {
    const syncHashParams = () => {
      const hashRun = readQueryParamFromHash("run");
      if (hashRun) {
        setSelectedRunId(hashRun);
        setExportRunId(hashRun);
      }
      const hashVector = readQueryParamFromHash("vector");
      if (hashVector) setSelectedVectorId(hashVector);
    };
    window.addEventListener("hashchange", syncHashParams);
    return () => window.removeEventListener("hashchange", syncHashParams);
  }, []);

  async function runAdapterCompare() {
    if (!selectedRunId || !adapterPrompt.trim() || busy) return;
    const batchLines = adapterBatchMode ? parseBatchLines(adapterPrompt) : [];
    const primaryPrompt = batchLines[0] ?? adapterPrompt.trim();
    if (!primaryPrompt) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioAdapterCompare({
        runId: selectedRunId,
        prompt: primaryPrompt,
        ...(adapterBatchMode && batchLines.length > 0 ? { prompts: JSON.stringify(batchLines) } : {}),
        runtimeSpec: "",
        executionMode,
      });
      setAdapterComparison(res.comparison);
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setBusy(false);
      void refreshOverview(true);
    }
  }

  async function runCompare() {
    if (!selectedVectorId || !prompt.trim() || busy) return;
    const batchLines = steeringBatchMode ? parseBatchLines(prompt) : [];
    const primaryPrompt = batchLines[0] ?? prompt.trim();
    if (!primaryPrompt) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioSteeringCompare({
        vectorId: selectedVectorId,
        prompt: primaryPrompt,
        ...(steeringBatchMode && batchLines.length > 0 ? { prompts: JSON.stringify(batchLines) } : {}),
        alpha,
        bakeMode,
        executionMode,
      });
      setComparison(res.comparison);
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setBusy(false);
      void refreshOverview(true);
    }
  }

  async function runModelExport() {
    if (busy) return;
    const selectedAdapter = finetuneRuns.find((r) => r.run_id === exportRunId);
    const seq2seqExport = selectedAdapter ? isSeq2SeqModelName(selectedAdapter.base_model) : false;
    const effectiveVecId = seq2seqExport ? "" : exportVectorId;
    const effectiveFormat: StudioExportFormat = seq2seqExport ? "hf_merged" : exportFormat;
    const effectiveBake: StudioBakeMode =
      !effectiveVecId || seq2seqExport
        ? "none"
        : exportBakeMode === "none"
          ? "bias_shift"
          : exportBakeMode;
    if (!exportRunId && !effectiveVecId) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioModelExport({
        ...(exportRunId ? { runId: exportRunId } : {}),
        ...(effectiveVecId ? { vectorId: effectiveVecId } : {}),
        exportFormat: effectiveFormat,
        bakeMode: effectiveBake,
        alpha,
        ...(exportOutputName.trim() ? { outputName: exportOutputName.trim() } : {}),
        runtimeSpec: "",
        executionMode,
      });
      setExportResult(res);
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setBusy(false);
      void refreshOverview(true);
    }
  }

  async function runStreamSurgery() {
    if (!streamSourcePath.trim() || streamSubmodules.length === 0 || busy || streamingBusy) return;
    if (streamMode !== "layer_scale" && !streamVectorId) return;
    const rawTokens = streamLayersText
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    const parsedLayers: number[] = [];
    for (const token of rawTokens) {
      const n = Number(token);
      if (!Number.isInteger(n) || n < 0) {
        setErrorMsg(t("common.error.action"));
        return;
      }
      parsedLayers.push(n);
    }
    setStreamingBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioWeightsStreamBake({
        sourcePath: streamSourcePath.trim(),
        mode: streamMode,
        ...(streamMode !== "layer_scale" && streamVectorId ? { vectorId: streamVectorId } : {}),
        ...(streamOutputName.trim() ? { outputName: streamOutputName.trim() } : {}),
        ...(streamMode !== "layer_scale" ? { alpha: streamAlpha } : { layerScale: streamLayerScale }),
        ...(parsedLayers.length > 0 ? { layerIndices: JSON.stringify(parsedLayers) } : {}),
        targetSubmodules: JSON.stringify(streamSubmodules),
      });
      setStreamResult(res);
      void refreshOverview(true);
    } catch (err) {
      setErrorMsg(formatStudioError(err, t));
    } finally {
      setStreamingBusy(false);
    }
  }

  if (!ready) {
    return (
      <ColabCell index={1} status="idle">
        <p className="d5-empty">{t("empty.eval.body")}</p>
        {onChooseWorkspace && (
          <div className="studio-empty-actions">
            <button
              className="primary-action"
              type="button"
              onClick={onChooseWorkspace}
              disabled={backend ? backend.state !== "connected" : false}
            >
              {t("home.openWorkspace")}
            </button>
            {workspace?.state === "missing" && onInitializeWorkspace && (
              <button
                className="secondary-action"
                type="button"
                onClick={onInitializeWorkspace}
              >
                {t("home.createWorkspace")}
              </button>
            )}
          </div>
        )}
      </ColabCell>
    );
  }

  const downloadedAdapters = finetuneRuns.filter(
    (run) => Boolean(run.artifacts.adapter_zip_path) || run.status === "completed",
  );
  const selectableAdapters = finetuneRuns.filter((run) => Boolean(run.artifacts.adapter_zip_path));
  const selectedExportAdapter = selectableAdapters.find((run) => run.run_id === exportRunId);
  const exportIsSeq2Seq = selectedExportAdapter
    ? isSeq2SeqModelName(selectedExportAdapter.base_model)
    : false;
  const effectiveExportFormat: StudioExportFormat = exportIsSeq2Seq ? "hf_merged" : exportFormat;
  const effectiveExportVectorId = exportIsSeq2Seq ? "" : exportVectorId;
  const adapterBatchRows = adapterComparison?.batch_results ?? [];
  const steeringBatchRows = comparison?.batch_results ?? [];
  const evalTabs: { id: "all" | "adapters" | "surgery" | "steering" | "export"; label: string }[] = [
    { id: "all", label: t("studio.cellAll") },
    { id: "adapters", label: t("eval.cellAdapters") },
    { id: "surgery", label: t("eval.cellSurgery") },
    { id: "steering", label: t("eval.cellSteering") },
    { id: "export", label: t("eval.cellExport") },
  ];

  return (
    <div className="studio-stack">
      <NotebookToolbar
        tabs={evalTabs}
        active={activeCell}
        onSelect={setActiveCell}
        ariaLabel={t("eval.cellsAria")}
        runtimeBadge={`${downloadedAdapters.length} adapters · ${vectors.length} vectors`}
      />
      {errorMsg && <div className="action-error" role="alert">{errorMsg}</div>}
      {(activeCell === "all" || activeCell === "adapters") && (
      <>
      <ColabCell
        index={1}
        status={adapterComparison ? "done" : selectableAdapters.length > 0 ? "active" : "idle"}
        ariaLabelledBy="eval-adapters-title"
      >
        <h2 id="eval-adapters-title">{t("eval.adaptersTitle")}</h2>
        {downloadedAdapters.length === 0 ? (
          <p className="d5-subcopy">{t("eval.adaptersEmpty")}</p>
        ) : (
          <>
            <ul className="studio-run-list">
              {downloadedAdapters.map((run) => (
                <li key={run.run_id} className="studio-run-item">
                  <div className="studio-run-meta">
                    <div>
                      <code>{run.run_id}</code> · <strong>{run.base_model}</strong> · <span>{formatRunStatus(run.status, t)}</span>
                      {run.config_summary?.train_loss !== undefined && (
                        <span> · {t("studio.trainLossLabel")}: <strong>{String(run.config_summary.train_loss)}</strong></span>
                      )}
                    </div>
                    {run.artifacts.adapter_zip_path && (
                      <div className="studio-path">
                        {t("eval.adapterZipLabel")}: <code>{run.artifacts.adapter_zip_path}</code>
                      </div>
                    )}
                  </div>
                </li>
              ))}
            </ul>
            {selectableAdapters.length > 0 && (
              <div className="studio-stack studio-adapter-compare">
                <div className="studio-form-grid">
                  <label className="studio-field">
                    <span>{t("eval.adapterSelect")}</span>
                    <select
                      value={selectedRunId}
                      onChange={(e) => setSelectedRunId(e.currentTarget.value)}
                      disabled={busy}
                    >
                      {selectableAdapters.map((run) => (
                        <option key={run.run_id} value={run.run_id}>
                          {run.run_id} · {run.base_model}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="studio-field">
                    <span>{t("eval.executionMode")}</span>
                    <select
                      value={executionMode}
                      onChange={(e) => setExecutionMode(e.currentTarget.value as StudioExecutionMode)}
                      disabled={busy}
                    >
                      <option value="notebook_fallback">{t("studio.modeNotebook")}</option>
                      <option value="colab_api">{t("studio.modeColabApi")}</option>
                      <option value="local">{t("studio.modeLocal")}</option>
                    </select>
                  </label>
                </div>
                <label className="studio-field studio-span-full">
                  <span>{t("eval.adapterPromptLabel")}</span>
                  <textarea
                    rows={adapterBatchMode ? 4 : 3}
                    value={adapterPrompt}
                    placeholder={adapterBatchMode ? t("eval.batchPromptPlaceholder") : t("eval.adapterPromptPlaceholder")}
                    onChange={(e) => setAdapterPrompt(e.currentTarget.value)}
                    disabled={busy}
                  />
                </label>
                <label className="studio-checkbox">
                  <input
                    type="checkbox"
                    checked={adapterBatchMode}
                    onChange={(e) => setAdapterBatchMode(e.currentTarget.checked)}
                    disabled={busy}
                  />
                  <span>{t("eval.batchModeToggle")}</span>
                </label>
                <div className="d5-actions">
                  <button
                    type="button"
                    className="primary-action"
                    disabled={busy || !selectedRunId || !adapterPrompt.trim()}
                    onClick={() => void runAdapterCompare()}
                  >
                    {t("eval.adapterRunCompare")}
                  </button>
                </div>
                {adapterComparison && (
                  <div className="studio-stack" aria-live="polite">
                    <div className="d5-toolbar">
                      <h3>{t("eval.adapterComparisonTitle")}</h3>
                      <div className="welcome-actions-row">
                        <span className="d5-badge">{adapterComparison.mode}</span>
                        {adapterComparison.batch_summary && adapterBatchRows.length > 1 && (
                          <span className="d5-badge">
                            {t("eval.batchSummaryLine", {
                              count: adapterComparison.batch_summary.evaluated_count,
                              changed: adapterComparison.batch_summary.changed_count,
                              pct: adapterComparison.batch_summary.changed_vs_base_pct,
                            })}
                          </span>
                        )}
                      </div>
                    </div>
                    {adapterBatchRows.length > 1 ? (
                      <div className="eval-batch-table-wrap">
                        <table className="eval-batch-table">
                          <thead>
                            <tr>
                              <th>{t("eval.batchColPrompt")}</th>
                              <th>{t("eval.batchColBase")}</th>
                              <th>{t("eval.batchColAfter")}</th>
                              <th>{t("eval.batchColDelta")}</th>
                            </tr>
                          </thead>
                          <tbody>
                            {adapterBatchRows.map((row) => (
                              <tr key={`adp-batch-${row.index}`}>
                                <td><pre className="eval-batch-pre">{row.prompt}</pre></td>
                                <td><pre className="eval-batch-pre">{row.base_output}</pre></td>
                                <td><pre className="eval-batch-pre">{row.finetuned_output}</pre></td>
                                <td>
                                  <span className="d5-badge">
                                    {row.changed ? t("eval.changedYes") : t("eval.changedNo")}
                                  </span>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <div className="eval-ab-grid">
                        <article className="eval-card">
                          <h3>{t("eval.baseOutput")}</h3>
                          <pre className="eval-pre">{adapterComparison.base_output}</pre>
                        </article>
                        <article className="eval-card eval-card-steered">
                          <h3>{t("eval.finetunedOutput")}</h3>
                          <pre className="eval-pre">{adapterComparison.finetuned_output}</pre>
                        </article>
                      </div>
                    )}
                    {adapterComparison.notebook_path && (
                      <p className="d5-subcopy">
                        {t("eval.generatedNotebook")}: <code>{adapterComparison.notebook_path}</code>
                      </p>
                    )}
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </ColabCell>
      <WeightInspectorSection
        runs={finetuneRuns}
        selectedAdapterRunId={selectedRunId}
        onOverviewChanged={refreshOverview}
        onAdapterEdited={(id) => setSelectedRunId(id)}
        busy={busy}
      />
      </>
      )}
      {(activeCell === "all" || activeCell === "surgery") && (
      <ColabCell
        index={2}
        status={streamResult ? "done" : streamingBusy ? "active" : "idle"}
        ariaLabelledBy="stream-surgery-title"
      >
        <div className="d5-toolbar">
          <div>
            <h2 id="stream-surgery-title">{t("eval.streamSurgeryTitle")}</h2>
            <p className="d5-subcopy">{t("eval.streamSurgerySubtitle")}</p>
          </div>
          <span className="d5-badge">{t("studio.localReadySurgery")}</span>
        </div>
        <div className="studio-form-grid">
          <label className="studio-field studio-span-full">
            <span>{t("eval.streamSourcePath")}</span>
            <input
              type="text"
              value={streamSourcePath}
              placeholder={t("eval.streamSourcePlaceholder")}
              onChange={(e) => setStreamSourcePath(e.currentTarget.value)}
              disabled={busy || streamingBusy}
            />
          </label>
          <label className="studio-field">
            <span>{t("eval.streamMode")}</span>
            <select
              value={streamMode}
              onChange={(e) => setStreamMode(e.currentTarget.value as StudioStreamSurgeryMode)}
              disabled={busy || streamingBusy}
            >
              <option value="orthogonalize">{t("eval.streamModeOrthogonalize")}</option>
              <option value="bias_shift">{t("eval.streamModeBiasShift")}</option>
              <option value="layer_scale">{t("eval.streamModeLayerScale")}</option>
            </select>
          </label>
          {streamMode !== "layer_scale" ? (
            <>
              <label className="studio-field">
                <span>{t("eval.streamVector")}</span>
                <select
                  value={streamVectorId}
                  onChange={(e) => setStreamVectorId(e.currentTarget.value)}
                  disabled={busy || streamingBusy}
                >
                  <option value="">{t("eval.chooseVector")}</option>
                  {vectors.map((v) => (
                    <option key={`stream-v-${v.vector_id}`} value={v.vector_id}>
                      {v.trait} · {v.base_model}
                    </option>
                  ))}
                </select>
              </label>
              <label className="studio-field">
                <span>{t("eval.streamAlpha")}</span>
                <input
                  type="text"
                  value={streamAlpha}
                  onChange={(e) => setStreamAlpha(e.currentTarget.value)}
                  disabled={busy || streamingBusy}
                />
              </label>
            </>
          ) : (
            <label className="studio-field">
              <span>{t("eval.streamLayerScale")}</span>
              <input
                type="text"
                value={streamLayerScale}
                onChange={(e) => setStreamLayerScale(e.currentTarget.value)}
                disabled={busy || streamingBusy}
              />
            </label>
          )}
          <label className="studio-field">
            <span>{t("eval.streamLayers")}</span>
            <input
              type="text"
              value={streamLayersText}
              placeholder={t("eval.streamLayersPlaceholder")}
              onChange={(e) => setStreamLayersText(e.currentTarget.value)}
              disabled={busy || streamingBusy}
            />
          </label>
          <label className="studio-field">
            <span>{t("eval.streamOutputName")}</span>
            <input
              type="text"
              value={streamOutputName}
              onChange={(e) => setStreamOutputName(e.currentTarget.value)}
              disabled={busy || streamingBusy}
            />
          </label>
        </div>
        <div className="wvi-submodules-block">
          <span className="wvi-visual-label">{t("eval.streamSubmodules")}</span>
          <div className="wvi-submodule-checks">
            {["o_proj", "down_proj", "c_proj", "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"].map((sub) => (
              <label key={`stream-sub-${sub}`} className="studio-checkbox">
                <input
                  type="checkbox"
                  aria-label={`stream:${sub}`}
                  checked={streamSubmodules.includes(sub)}
                  disabled={busy || streamingBusy}
                  onChange={() =>
                    setStreamSubmodules((prev) =>
                      prev.includes(sub) ? prev.filter((item) => item !== sub) : [...prev, sub],
                    )
                  }
                />
                <span>{sub}</span>
              </label>
            ))}
          </div>
        </div>
        {streamMode === "bias_shift" && (
          <div className="wvi-notice" data-testid="stream-bias-shift-notice">
            {t("eval.streamBiasShiftNotice")}
          </div>
        )}
        <div className="d5-actions">
          <button
            type="button"
            className="primary-action"
            disabled={
              busy ||
              streamingBusy ||
              !streamSourcePath.trim() ||
              streamSubmodules.length === 0 ||
              (streamMode !== "layer_scale" && !streamVectorId)
            }
            onClick={() => void runStreamSurgery()}
          >
            {streamingBusy ? t("eval.streamRunning") : t("eval.streamRunBtn")}
          </button>
        </div>
        {streamResult && (
          <div className="studio-stack" data-testid="stream-surgery-result" aria-live="polite">
            <p className="d5-subcopy">
              <strong>{t("eval.streamResultSaved")}:</strong> <code>{streamResult.output_dir}</code>
            </p>
            <p className="d5-subcopy">
              shards {streamResult.surgery.modified_shards}/{streamResult.surgery.shard_count} · untouched{" "}
              {streamResult.surgery.copied_untouched_shards} · tensors {streamResult.surgery.modified_tensors} ·
              synthesized biases {streamResult.surgery.synthesized_biases} · TBW{" "}
              {streamResult.surgery.estimated_ssd_tbw_pct_of_600tbw}%
            </p>
            {streamResult.surgery.warnings && streamResult.surgery.warnings.length > 0 && (
              <div className="wvi-notice" role="alert" data-testid="stream-surgery-warnings">
                {streamResult.surgery.warnings.map((warn, idx) => (
                  <div key={`sw-${idx}`}>{warn}</div>
                ))}
              </div>
            )}
          </div>
        )}
      </ColabCell>
      )}
      {(activeCell === "all" || activeCell === "steering") && (
      <>
      <ColabCell
        index={3}
        status={comparison ? "done" : selectedVectorId ? "active" : "idle"}
        ariaLabelledBy="eval-controls-title"
      >
        <h2 id="eval-controls-title">{t("eval.controlsTitle")}</h2>
        <div className="studio-form-grid">
          <label className="studio-field">
            <span>{t("eval.vector")}</span>
            <select
              value={selectedVectorId}
              onChange={(e) => setSelectedVectorId(e.currentTarget.value)}
              disabled={busy}
            >
              <option value="">{t("eval.chooseVector")}</option>
              {vectors.map((v) => (
                <option key={v.vector_id} value={v.vector_id}>
                  {v.trait} · {v.base_model}
                </option>
              ))}
            </select>
          </label>
          <label className="studio-field">
            <span>{t("eval.alphaSlider", { alpha })}</span>
            <input
              type="range"
              min="-20.0"
              max="20.0"
              step="0.25"
              value={alpha}
              onChange={(e) => setAlpha(e.currentTarget.value)}
              disabled={busy}
            />
          </label>
          <label className="studio-field">
            <span>{t("eval.bakeMode")}</span>
            <select
              value={bakeMode}
              onChange={(e) => setBakeMode(e.currentTarget.value as StudioBakeMode)}
              disabled={busy}
            >
              <option value="none">{t("eval.bakeNone")}</option>
              <option value="orthogonalize">{t("eval.bakeOrthogonalize")}</option>
              <option value="bias_shift">{t("eval.bakeBiasShift")}</option>
            </select>
          </label>
        </div>
        <label className="studio-field studio-span-full">
          <span>{t("eval.promptLabel")}</span>
          <textarea
            rows={steeringBatchMode ? 4 : 3}
            value={prompt}
            placeholder={steeringBatchMode ? t("eval.batchPromptPlaceholder") : t("eval.promptPlaceholder")}
            onChange={(e) => setPrompt(e.currentTarget.value)}
            disabled={busy}
          />
        </label>
        <label className="studio-checkbox">
          <input
            type="checkbox"
            checked={steeringBatchMode}
            onChange={(e) => setSteeringBatchMode(e.currentTarget.checked)}
            disabled={busy}
          />
          <span>{t("eval.batchModeToggle")}</span>
        </label>
        <div className="d5-actions">
          <button
            type="button"
            className="primary-action"
            disabled={busy || !selectedVectorId || !prompt.trim()}
            onClick={() => void runCompare()}
          >
            {t("eval.runCompare")}
          </button>
        </div>
      </ColabCell>
      <VectorInspectorSection
        selectedVectorId={selectedVectorId}
        onOverviewChanged={refreshOverview}
        onVectorCreated={(id) => setSelectedVectorId(id)}
        busy={busy}
      />

      {comparison && (
        <section className="d5-panel" aria-labelledby="eval-results-title">
          <div className="d5-toolbar">
            <h2 id="eval-results-title">{t("eval.comparisonTitle")}</h2>
            <div className="welcome-actions-row">
              <span className="d5-badge">
                {comparison.mode} · Δ {comparison.trait_score_delta >= 0 ? `+${comparison.trait_score_delta}` : comparison.trait_score_delta}
              </span>
              {comparison.batch_summary && steeringBatchRows.length > 1 && (
                <span className="d5-badge">
                  {t("eval.batchSummaryLine", {
                    count: comparison.batch_summary.evaluated_count,
                    changed: comparison.batch_summary.changed_count,
                    pct: comparison.batch_summary.changed_vs_base_pct,
                  })}
                </span>
              )}
            </div>
          </div>
          {steeringBatchRows.length > 1 ? (
            <div className="eval-batch-table-wrap">
              <table className="eval-batch-table">
                <thead>
                  <tr>
                    <th>{t("eval.batchColPrompt")}</th>
                    <th>{t("eval.batchColBase")}</th>
                    <th>{t("eval.batchColAfter")}</th>
                    <th>{t("eval.batchColDelta")}</th>
                  </tr>
                </thead>
                <tbody>
                  {steeringBatchRows.map((row) => (
                    <tr key={`steer-batch-${row.index}`}>
                      <td><pre className="eval-batch-pre">{row.prompt}</pre></td>
                      <td><pre className="eval-batch-pre">{row.base_output}</pre></td>
                      <td><pre className="eval-batch-pre">{row.steered_output}</pre></td>
                      <td>
                        <span className="d5-badge">
                          {row.trait_score_delta >= 0 ? `+${row.trait_score_delta}` : row.trait_score_delta}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="eval-ab-grid">
              <article className="eval-card">
                <h3>{t("eval.baseOutput")} ({comparison.trait_score_base})</h3>
                <pre className="eval-pre">{comparison.base_output}</pre>
              </article>
              <article className="eval-card eval-card-steered">
                <h3>{t("eval.steeredOutput")} (α={comparison.alpha}, {comparison.trait_score_steered})</h3>
                <pre className="eval-pre">{comparison.steered_output}</pre>
              </article>
            </div>
          )}
          {comparison.top_neurons.length > 0 && (
            <div className="eval-neurons">
              <strong>{t("eval.topNeurons")}</strong>
              <div className="eval-neuron-chips">
                {comparison.top_neurons.map((n) => (
                  <span key={n.neuron_index} className="d5-badge">
                    #{n.neuron_index} ({n.weight >= 0 ? `+${n.weight}` : n.weight})
                  </span>
                ))}
              </div>
            </div>
          )}
          {comparison.notebook_path && (
            <p className="d5-subcopy">
              {t("eval.generatedNotebook")}: <code>{comparison.notebook_path}</code>
            </p>
          )}
        </section>
      )}
      </>
      )}

      {(activeCell === "all" || activeCell === "export") && (
      <ColabCell
        index={4}
        status={exportResult ? "done" : exportRunId || effectiveExportVectorId ? "active" : "idle"}
        ariaLabelledBy="eval-export-title"
      >
        <div className="d5-toolbar">
          <div>
            <h2 id="eval-export-title">{t("eval.exportTitle")}</h2>
            <p className="d5-subcopy">{t("eval.exportSubtitle")}</p>
          </div>
        </div>
        <div className="studio-form-grid">
          <label className="studio-field">
            <span>{t("eval.exportAdapterLabel")}</span>
            <select
              value={exportRunId}
              onChange={(e) => {
                const nextRun = e.currentTarget.value;
                setExportRunId(nextRun);
                const matched = selectableAdapters.find((r) => r.run_id === nextRun);
                if (matched && isSeq2SeqModelName(matched.base_model)) {
                  setExportFormat("hf_merged");
                  setExportVectorId("");
                  setExportBakeMode("none");
                }
              }}
              disabled={busy}
            >
              <option value="">{t("eval.exportNoneOption")}</option>
              {selectableAdapters.map((run) => (
                <option key={`exp-${run.run_id}`} value={run.run_id}>
                  {run.run_id} · {run.base_model}
                </option>
              ))}
            </select>
          </label>
          <label className="studio-field">
            <span>{t("eval.exportVectorLabel")}</span>
            <select
              value={effectiveExportVectorId}
              onChange={(e) => {
                const nextVec = e.currentTarget.value;
                setExportVectorId(nextVec);
                if (nextVec && exportBakeMode === "none") {
                  setExportBakeMode("bias_shift");
                } else if (!nextVec) {
                  setExportBakeMode("none");
                }
              }}
              disabled={busy || exportIsSeq2Seq}
            >
              <option value="">{t("eval.exportNoneOption")}</option>
              {vectors.map((v) => (
                <option key={`exp-v-${v.vector_id}`} value={v.vector_id}>
                  {v.trait} · {v.base_model}
                </option>
              ))}
            </select>
          </label>
          <label className="studio-field">
            <span>{t("eval.exportFormatLabel")}</span>
            <select
              value={effectiveExportFormat}
              onChange={(e) => setExportFormat(e.currentTarget.value as StudioExportFormat)}
              disabled={busy}
            >
              {!exportIsSeq2Seq && (
                <>
                  <option value="gguf_q4_k_m">{t("eval.exportFormatGgufQ4")}</option>
                  <option value="gguf_q8_0">{t("eval.exportFormatGgufQ8")}</option>
                  <option value="gguf_f16">{t("eval.exportFormatGgufF16")}</option>
                </>
              )}
              <option value="hf_merged">{t("eval.exportFormatHfMerged")}</option>
            </select>
          </label>
          <label className="studio-field">
            <span>{t("eval.exportBakeLabel", { alpha })}</span>
            <select
              value={effectiveExportVectorId ? (exportBakeMode === "none" ? "bias_shift" : exportBakeMode) : "none"}
              onChange={(e) => setExportBakeMode(e.currentTarget.value as StudioBakeMode)}
              disabled={busy || !effectiveExportVectorId}
            >
              {!effectiveExportVectorId && <option value="none">{t("eval.exportNoneOption")}</option>}
              <option value="bias_shift">{t("eval.bakeBiasShift")}</option>
              <option value="orthogonalize">{t("eval.bakeOrthogonalize")}</option>
            </select>
          </label>
          <label className="studio-field">
            <span>{t("eval.exportOutputNameLabel")}</span>
            <input
              type="text"
              value={exportOutputName}
              placeholder={t("eval.exportOutputNamePlaceholder")}
              onChange={(e) => setExportOutputName(e.currentTarget.value)}
              disabled={busy}
            />
          </label>
        </div>
        {exportIsSeq2Seq && <p className="d5-subcopy">{t("eval.exportSeq2SeqNotice")}</p>}
        {!exportRunId && !effectiveExportVectorId && <p className="d5-subcopy">{t("eval.exportNeedSource")}</p>}
        <div className="d5-actions">
          <button
            type="button"
            className="primary-action"
            disabled={busy || (!exportRunId && !effectiveExportVectorId)}
            onClick={() => void runModelExport()}
          >
            {t("eval.exportAction")}
          </button>
        </div>
        {exportResult && (
          <div className="eval-export-hint" role="status" aria-live="polite">
            <div>
              <strong>{t("eval.exportResultReady")}</strong> · <span className="d5-badge">{exportResult.run.status}</span> · <span className="d5-badge">{exportResult.export_format}</span>
            </div>
            {exportResult.exported_model_path && (
              <div>
                {t("studio.exportArtifactPath")}: <code>{exportResult.exported_model_path}</code>
              </div>
            )}
            {exportResult.download_skipped_reason && exportResult.remote_artifact_path && (
              <div className="d5-subcopy">
                {t("eval.exportDownloadSkippedNotice", { path: exportResult.remote_artifact_path })}
              </div>
            )}
            {exportResult.notebook_path && (
              <div>
                {t("eval.generatedNotebook")}: <code>{exportResult.notebook_path}</code>
              </div>
            )}
            <div>
              {t("eval.exportLocalHintLabel")} <code>{exportResult.local_run_hint}</code>
            </div>
          </div>
        )}
      </ColabCell>
      )}
    </div>
  );
}
