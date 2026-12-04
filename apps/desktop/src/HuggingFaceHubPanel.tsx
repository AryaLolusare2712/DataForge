import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  DesktopIpcError,
  desktopIpc,
  type StudioHfArtifactKind,
  type StudioHfPullResult,
  type StudioHfPushResult,
  type StudioHfSearchItem,
  type StudioHfStatus,
  type StudioRun,
  type StudioVector,
} from "./desktopIpc";
import { useI18n } from "./i18n";
import { pushToast } from "./workbenchBus";
import { redactSensitiveText } from "./cliRedaction";

function formatError(err: unknown, fallback: string): string {
  if (err instanceof DesktopIpcError) {
    return redactSensitiveText(`${err.diagnostic.code}: ${err.diagnostic.summary}`);
  }
  if (err instanceof Error && err.message.trim()) return redactSensitiveText(err.message);
  return fallback;
}

function formatBytesCompact(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

type SearchPullProps = {
  ready: boolean;
  onSelectBaseModel: (modelIdOrPath: string) => void;
};

export function HuggingFaceHubSearchPullPanel({ ready, onSelectBaseModel }: SearchPullProps) {
  const { t } = useI18n();
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const [status, setStatus] = useState<StudioHfStatus | null>(null);
  const [tokenInput, setTokenInput] = useState("");
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState<"model" | "dataset">("model");
  const [safetensorsOnly, setSafetensorsOnly] = useState(true);
  const [results, setResults] = useState<StudioHfSearchItem[]>([]);
  const [manualRepoId, setManualRepoId] = useState("");
  const [manualRevision, setManualRevision] = useState("");
  const [lastPull, setLastPull] = useState<StudioHfPullResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const refreshStatus = useCallback(async (verify = false) => {
    try {
      const next = await desktopIpc.studioHfStatus(verify);
      if (!mounted.current) return;
      if (next && typeof next === "object") {
        setStatus(next);
      }
    } catch {
      // Ignore silent background status refresh errors when workspace is not initialized.
    }
  }, []);

  useEffect(() => {
    if (!ready) { setTokenInput(""); return; }
    void refreshStatus(false);
  }, [ready, refreshStatus]);

  async function handleSaveToken() {
    const cleaned = tokenInput.trim();
    if (!cleaned) return;
    setTokenInput("");
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await desktopIpc.studioHfAuth("set", cleaned);
      if (!mounted.current) return;
      setTokenInput("");
      setStatus(next);
      pushToast({ kind: "success", title: t("studio.hf.tokenSaved") });
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
  }

  async function handleVerifyToken() {
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await desktopIpc.studioHfAuth("verify");
      if (!mounted.current) return;
      setStatus(next);
      pushToast({
        kind: "success",
        title: t("studio.hf.tokenVerified", { username: next.username || "user" }),
      });
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
  }

  async function handleClearToken() {
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await desktopIpc.studioHfAuth("clear");
      if (!mounted.current) return;
      setTokenInput("");
      setStatus(next);
      pushToast({ kind: "info", title: t("studio.hf.tokenCleared") });
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
  }

  async function handleSearch() {
    const cleaned = query.trim();
    if (!cleaned) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioHfSearch({
        query: cleaned,
        kind,
        limit: 10,
        safetensorsOnly: kind === "model" ? safetensorsOnly : false,
      });
      if (!mounted.current) return;
      setResults(Array.isArray(res?.results) ? res.results : []);
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
  }

  async function handlePull(repoId: string, revision: string, pullKind: "model" | "dataset") {
    const cleanRepo = repoId.trim();
    const cleanRev = revision.trim();
    if (!cleanRepo || !/^[0-9a-f]{40}$/.test(cleanRev)) {
      setErrorMsg(t("studio.hf.pinShaRequired"));
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioHfPull({
        repoId: cleanRepo,
        revision: cleanRev,
        kind: pullKind,
      });
      if (!mounted.current) return;
      setLastPull(res);
      await refreshStatus(false);
      if (!mounted.current) return;
      pushToast({ kind: "success", title: t("studio.hf.pullSuccess", { repo: cleanRepo }) });
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
  }

  const pulledModels = Array.isArray(status?.pulled_models) ? status.pulled_models : [];
  const pulledDatasets = Array.isArray(status?.pulled_datasets) ? status.pulled_datasets : [];

  return (
    <div className="d5-summary-card" style={{ marginTop: "14px" }} data-testid="hf-hub-search-pull">
      <div className="d5-card-head">
        <div>
          <strong>{t("studio.hf.title")}</strong>
          <p className="d5-subcopy" style={{ margin: "2px 0 0" }}>
            {t("studio.hf.subtitle")}
          </p>
        </div>
        <span className="d5-badge">
          {status?.authenticated
            ? t("studio.hf.authConnected", {
                target: status.username || status.token_masked || "Keychain",
              })
            : t("studio.hf.authDisconnected")}
        </span>
      </div>

      {errorMsg && (
        <div className="d5-alert-error" role="alert" style={{ marginTop: "8px" }}>
          {errorMsg}
        </div>
      )}

      <div className="d5-form-grid" style={{ marginTop: "10px" }}>
        <label className="d5-field">
          <span>{t("studio.hf.tokenLabel")}</span>
          <input
            className="d5-input"
            type="password"
            value={tokenInput}
            placeholder={status?.token_masked ? `${status.token_masked} (${status.token_backend})` : "hf_..."}
            autoComplete="off"
            spellCheck={false}
            disabled={busy || !ready}
            onChange={(e) => setTokenInput(e.target.value)}
          />
        </label>
        <div className="d5-actions" style={{ alignItems: "flex-end" }}>
          <button
            type="button"
            className="d5-btn-primary"
            disabled={!ready || busy || !tokenInput.trim()}
            onClick={() => void handleSaveToken()}
          >
            {t("studio.hf.saveToken")}
          </button>
          <button
            type="button"
            className="bottom-panel-btn"
            disabled={!ready || busy || !status?.authenticated}
            onClick={() => void handleVerifyToken()}
          >
            {t("studio.hf.verifyToken")}
          </button>
          <button
            type="button"
            className="bottom-panel-btn"
            disabled={!ready || busy || !status?.authenticated}
            onClick={() => void handleClearToken()}
          >
            {t("studio.hf.clearToken")}
          </button>
        </div>
      </div>

      <div className="d5-form-grid" style={{ marginTop: "10px" }}>
        <label className="d5-field">
          <span>{t("studio.hf.searchLabel")}</span>
          <input
            className="d5-input"
            value={query}
            placeholder={t("studio.hf.searchPlaceholder")}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
        <label className="d5-field">
          <span>{t("studio.hf.kindLabel")}</span>
          <select
            className="d5-select"
            value={kind}
            onChange={(e) => setKind(e.target.value as "model" | "dataset")}
          >
            <option value="model">{t("studio.hf.kindModel")}</option>
            <option value="dataset">{t("studio.hf.kindDataset")}</option>
          </select>
        </label>
        {kind === "model" && (
          <label className="d5-field" style={{ flexDirection: "row", alignItems: "center", gap: "8px" }}>
            <input
              type="checkbox"
              checked={safetensorsOnly}
              onChange={(e) => setSafetensorsOnly(e.target.checked)}
            />
            <span>{t("studio.hf.safetensorsOnlyLabel")}</span>
          </label>
        )}
        <div className="d5-actions" style={{ alignItems: "flex-end" }}>
          <button
            type="button"
            className="d5-btn-primary"
            disabled={!ready || busy || !query.trim()}
            onClick={() => void handleSearch()}
          >
            {t("studio.hf.searchAction")}
          </button>
        </div>
      </div>

      {results.length > 0 && (
        <div style={{ marginTop: "10px", display: "grid", gap: "8px" }}>
          {results.map((item) => {
            const hasValidSha = /^[0-9a-f]{40}$/.test(item.sha);
            const canPull =
              hasValidSha && (item.kind === "dataset" || item.has_safetensors);
            return (
              <div
                key={`${item.kind}:${item.repo_id}`}
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: "10px",
                  padding: "8px 10px",
                  borderRadius: "8px",
                  border: "1px solid var(--border-subtle, rgba(148,163,184,0.22))",
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <div style={{ display: "flex", gap: "6px", alignItems: "center", flexWrap: "wrap" }}>
                    <code>{item.repo_id}</code>
                    {item.kind === "model" && (
                      <span className="d5-badge">
                        {item.has_safetensors
                          ? t("studio.hf.safetensorsReady")
                          : t("studio.hf.unsafeWeightsOnly")}
                      </span>
                    )}
                    {hasValidSha && (
                      <span className="d5-badge" title={item.sha}>
                        SHA {item.sha.slice(0, 10)}
                      </span>
                    )}
                    {item.license && <span className="d5-badge">{item.license}</span>}
                  </div>
                  <div className="d5-subcopy" style={{ marginTop: "3px" }}>
                    ↓ {item.downloads.toLocaleString()} · ♥ {item.likes.toLocaleString()}
                    {item.total_safetensors_bytes > 0
                      ? ` · ${formatBytesCompact(item.total_safetensors_bytes)}`
                      : ""}
                  </div>
                </div>
                <button
                  type="button"
                  className="bottom-panel-btn"
                  disabled={!ready || busy || !canPull}
                  onClick={() => void handlePull(item.repo_id, item.sha, item.kind)}
                >
                  {t("studio.hf.pullPinnedAction")}
                </button>
              </div>
            );
          })}
        </div>
      )}

      <div className="d5-form-grid" style={{ marginTop: "10px" }}>
        <label className="d5-field">
          <span>{t("studio.hf.manualRepoLabel")}</span>
          <input
            className="d5-input"
            value={manualRepoId}
            placeholder="Qwen/Qwen2.5-0.5B-Instruct"
            onChange={(e) => setManualRepoId(e.target.value)}
          />
        </label>
        <label className="d5-field">
          <span>{t("studio.hf.manualShaLabel")}</span>
          <input
            className="d5-input"
            value={manualRevision}
            placeholder="40-char lowercase Commit-SHA"
            onChange={(e) => setManualRevision(e.target.value)}
          />
        </label>
        <div className="d5-actions" style={{ alignItems: "flex-end" }}>
          <button
            type="button"
            className="bottom-panel-btn"
            disabled={!ready || busy || !manualRepoId.trim() || !manualRevision.trim()}
            onClick={() => void handlePull(manualRepoId, manualRevision, kind)}
          >
            {t("studio.hf.pullManualAction")}
          </button>
        </div>
      </div>

      {lastPull && (
        <div className="d5-subcopy" style={{ marginTop: "8px" }}>
          <strong>{t("studio.hf.pullSuccess", { repo: lastPull.repo_id })}</strong> ·{" "}
          <code>{lastPull.local_dir}</code> ({lastPull.files.length} files,{" "}
          {formatBytesCompact(lastPull.total_bytes)})
        </div>
      )}

      {(pulledModels.length > 0 || pulledDatasets.length > 0) && (
        <div style={{ marginTop: "10px", display: "grid", gap: "6px" }}>
          <strong style={{ fontSize: "0.85rem" }}>{t("studio.hf.pulledTitle")}</strong>
          {pulledModels.map((item) => (
            <div
              key={`pulled-model:${item.repo_id}:${item.revision}`}
              style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}
            >
              <span className="d5-subcopy">
                <code>{item.repo_id}</code> @ <code>{item.revision.slice(0, 10)}</code> ·{" "}
                {formatBytesCompact(item.total_bytes)}
              </span>
              <button
                type="button"
                className="bottom-panel-btn"
                onClick={() => onSelectBaseModel(item.local_dir)}
              >
                {t("studio.hf.useAsBaseModel")}
              </button>
            </div>
          ))}
          {pulledDatasets.map((item) => (
            <div key={`pulled-ds:${item.repo_id}:${item.revision}`} className="d5-subcopy">
              Dataset <code>{item.repo_id}</code> @ <code>{item.revision.slice(0, 10)}</code> →{" "}
              <code>{item.local_dir}</code>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

type PushProps = {
  ready: boolean;
  runs: StudioRun[];
  vectors: StudioVector[];
};

export function HuggingFaceHubPushPanel({ ready, runs, vectors }: PushProps) {
  const { t } = useI18n();
  const [artifactKind, setArtifactKind] = useState<StudioHfArtifactKind>("lora_adapter");
  const [runId, setRunId] = useState("");
  const [vectorId, setVectorId] = useState("");
  const [sourcePath, setSourcePath] = useState("");
  const [repoId, setRepoId] = useState("");
  const [isPrivate, setIsPrivate] = useState(true);
  const [licenseId, setLicenseId] = useState("apache-2.0");
  const [commitMessage, setCommitMessage] = useState("");
  const [confirmedTarget, setConfirmedTarget] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [pushResult, setPushResult] = useState<StudioHfPushResult | null>(null);

  const matchingRuns = useMemo(() => {
    if (artifactKind === "lora_adapter") {
      return runs.filter((r) => r.kind === "finetune");
    }
    if (artifactKind === "gguf" || artifactKind === "hf_merged") {
      return runs.filter((r) => r.kind === "model_export");
    }
    return [];
  }, [artifactKind, runs]);

  useEffect(() => {
    if (!vectors.some((vector) => vector.vector_id === vectorId)) {
      setVectorId(vectors[0]?.vector_id ?? "");
    }
    if (!matchingRuns.some((run) => run.run_id === runId)) {
      setRunId(matchingRuns[0]?.run_id ?? "");
    }
  }, [matchingRuns, runId, vectorId, vectors]);

  const hasSource = Boolean(sourcePath.trim()) || (artifactKind === "steering_vector"
    ? vectors.some((vector) => vector.vector_id === vectorId)
    : matchingRuns.some((run) => run.run_id === runId));

  const pushTarget = JSON.stringify([artifactKind, runId, vectorId, sourcePath.trim(), repoId.trim(), isPrivate, licenseId, commitMessage.trim()]);
  const confirmed = confirmedTarget === pushTarget;
  // A changed target must require new consent, even if the user later restores it.
  useEffect(() => { setConfirmedTarget(null); }, [pushTarget, ready]);

  async function handlePush() {
    const cleanRepo = repoId.trim();
    if (!ready || busy || !cleanRepo || !confirmed || !hasSource) return;
    setConfirmedTarget(null);
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await desktopIpc.studioHfPush({
        repoId: cleanRepo,
        artifactKind,
        runId: artifactKind !== "steering_vector" && matchingRuns.some((run) => run.run_id === runId) ? runId : "",
        vectorId: artifactKind === "steering_vector" && vectors.some((vector) => vector.vector_id === vectorId) ? vectorId : "",
        sourcePath: sourcePath.trim(),
        private: isPrivate,
        license: licenseId,
        commitMessage: commitMessage.trim(),
        confirmation: "PUSH_HUGGINGFACE_HUB",
      });
      setPushResult(res);
      pushToast({ kind: "success", title: t("studio.hf.pushSuccess", { repo: res.repo_id }) });
    } catch (err) {
      setErrorMsg(formatError(err, t("common.error.action")));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="d5-summary-card" style={{ marginTop: "14px" }} data-testid="hf-hub-push">
      <div className="d5-card-head">
        <div>
          <strong>{t("studio.hf.pushTitle")}</strong>
          <p className="d5-subcopy" style={{ margin: "2px 0 0" }}>
            {t("studio.hf.pushSubtitle")}
          </p>
        </div>
      </div>

      {errorMsg && (
        <div className="d5-alert-error" role="alert" style={{ marginTop: "8px" }}>
          {errorMsg}
        </div>
      )}

      <div className="d5-form-grid" style={{ marginTop: "10px" }}>
        <label className="d5-field">
          <span>{t("studio.hf.artifactKindLabel")}</span>
          <select
            className="d5-select"
            value={artifactKind}
            onChange={(e) => setArtifactKind(e.target.value as StudioHfArtifactKind)}
          >
            <option value="lora_adapter">{t("studio.hf.kindLora")}</option>
            <option value="steering_vector">{t("studio.hf.kindSteering")}</option>
            <option value="gguf">{t("studio.hf.kindGguf")}</option>
            <option value="hf_merged">{t("studio.hf.kindHfMerged")}</option>
          </select>
        </label>

        {artifactKind === "steering_vector" ? (
          <label className="d5-field">
            <span>{t("eval.exportVectorLabel")}</span>
            <select
              className="d5-select"
              value={vectorId}
              onChange={(e) => setVectorId(e.target.value)}
            >
              <option value="">{t("eval.exportNoneOption")}</option>
              {vectors.map((v) => (
                <option key={v.vector_id} value={v.vector_id}>
                  {v.trait} ({v.vector_id})
                </option>
              ))}
            </select>
          </label>
        ) : (
          <label className="d5-field">
            <span>{t("studio.hf.sourceRunLabel")}</span>
            <select
              className="d5-select"
              value={runId}
              onChange={(e) => setRunId(e.target.value)}
            >
              <option value="">{t("eval.exportNoneOption")}</option>
              {matchingRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} · {r.base_model}
                </option>
              ))}
            </select>
          </label>
        )}

        <label className="d5-field">
          <span>{t("studio.hf.sourcePathLabel")}</span>
          <input
            className="d5-input"
            value={sourcePath}
            placeholder="/abs/path/to/artifact (optional)"
            onChange={(e) => setSourcePath(e.target.value)}
          />
        </label>

        <label className="d5-field">
          <span>{t("studio.hf.targetRepoLabel")}</span>
          <input
            className="d5-input"
            value={repoId}
            placeholder="username/my-dataforge-model"
            onChange={(e) => setRepoId(e.target.value)}
          />
        </label>

        <label className="d5-field">
          <span>{t("studio.hf.licenseLabel")}</span>
          <select
            className="d5-select"
            value={licenseId}
            onChange={(e) => setLicenseId(e.target.value)}
          >
            <option value="apache-2.0">Apache-2.0</option>
            <option value="mit">MIT</option>
            <option value="other">Other</option>
          </select>
        </label>

        <label className="d5-field">
          <span>{t("studio.hf.commitMessageLabel")}</span>
          <input
            className="d5-input"
            value={commitMessage}
            placeholder="Upload verified artifact from DataForge Studio"
            onChange={(e) => setCommitMessage(e.target.value)}
          />
        </label>
      </div>

      <div className="d5-actions" style={{ marginTop: "10px", justifyContent: "space-between", flexWrap: "wrap" }}>
        <div style={{ display: "flex", gap: "14px", alignItems: "center", flexWrap: "wrap" }}>
          <label style={{ display: "inline-flex", gap: "6px", alignItems: "center" }}>
            <input
              type="checkbox"
              checked={isPrivate}
              onChange={(e) => setIsPrivate(e.target.checked)}
            />
            <span>{t("studio.hf.privateRepoLabel")}</span>
          </label>
          <label style={{ display: "inline-flex", gap: "6px", alignItems: "center" }}>
            <input
              type="checkbox"
              checked={confirmed}
              onChange={(e) => setConfirmedTarget(e.target.checked ? pushTarget : null)}
            />
            <span>{t("studio.hf.confirmPushLabel")}</span>
          </label>
        </div>
        <button
          type="button"
          className="d5-btn-primary"
          disabled={!ready || busy || !repoId.trim() || !confirmed || !hasSource}
          onClick={() => void handlePush()}
        >
          {t("studio.hf.pushAction")}
        </button>
      </div>

      {pushResult && (
        <div className="d5-summary-card" style={{ marginTop: "10px" }}>
          <div>
            <strong>{t("studio.hf.pushSuccess", { repo: pushResult.repo_id })}</strong> ·{" "}
            <code>{pushResult.commit_url}</code> ({pushResult.uploaded_files.length} files,{" "}
            {formatBytesCompact(pushResult.total_bytes)})
          </div>
          {pushResult.model_card_preview && (
            <details style={{ marginTop: "6px" }}>
              <summary>{t("studio.hf.modelCardPreviewLabel")}</summary>
              <pre style={{ whiteSpace: "pre-wrap", fontSize: "0.78rem", marginTop: "6px" }}>
                {pushResult.model_card_preview}
              </pre>
            </details>
          )}
        </div>
      )}
    </div>
  );
}
