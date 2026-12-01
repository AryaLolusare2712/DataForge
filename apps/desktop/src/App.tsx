import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  DesktopIpcError,
  desktopIpc,
  type BackendStatus,
  type JobDetail,
  type PluginInspection,
  type PluginManagerResult,
  type PluginView,
  type ProfileCapability,
  type SelectedFile,
  type SourceIngestResult,
  type StudioSftImportResult,
  type UrlInspection,
  type WorkspaceResult,
} from "./desktopIpc";
import { DatasetsPage, HomeDataSummary, ReviewPage } from "./DatasetReviewPages";
import { DiagnosticsPage, ExportPage, SearchPage } from "./D5Pages";
import { EvalLabPage, ModelStudioPage } from "./StudioPages";
import { ContextHelpDialog, type HelpRoute } from "./ContextHelp";
import { LanguageProvider, useI18n } from "./i18n";
import type { TranslationKey } from "./i18n";

type Theme = "system" | "light" | "dark";
type OnboardingStep = "welcome" | "workspace" | "readiness" | null;
type RouteId =
  | "home"
  | "sources"
  | "jobs"
  | "datasets"
  | "review"
  | "search"
  | "export"
  | "studio"
  | "eval"
  | "diagnostics"
  | "settings";

type StepGroup = "start" | "step1" | "step2" | "step3" | "system";

type Route = {
  id: RouteId;
  label: string;
  group: "workspace" | "data" | "system";
  stepGroup: StepGroup;
  stepNumber?: "1" | "2" | "3" | "4";
  secondary?: boolean;
  description: string;
  icon: string;
  emptyTitle: string;
  emptyBody: string;
};

const routes: Route[] = [
  {
    id: "home",
    label: "Overview",
    group: "workspace",
    stepGroup: "start",
    description: "Your local data workspace, at a glance.",
    icon: "home",
    emptyTitle: "Your workspace is ready",
    emptyBody: "Open a local workspace to see recent processing and prepared datasets.",
  },
  {
    id: "sources",
    label: "Import",
    group: "workspace",
    stepGroup: "step1",
    stepNumber: "1",
    description: "Bring local material into a DataForge run.",
    icon: "source",
    emptyTitle: "No source activity yet",
    emptyBody: "Choose a local workspace before adding a source file.",
  },
  {
    id: "jobs",
    label: "Jobs",
    group: "workspace",
    stepGroup: "step1",
    secondary: true,
    description: "Follow processing runs from start to finish.",
    icon: "jobs",
    emptyTitle: "Run history is unavailable",
    emptyBody: "When connected, DataForge runs will appear here with their real status.",
  },
  {
    id: "datasets",
    label: "Datasets",
    group: "data",
    stepGroup: "step2",
    stepNumber: "2",
    description: "Explore prepared data and its lineage.",
    icon: "datasets",
    emptyTitle: "No dataset index is connected",
    emptyBody: "Dataset names and counts will appear only after they are read from DataForge.",
  },
  {
    id: "review",
    label: "Review",
    group: "data",
    stepGroup: "step2",
    secondary: true,
    description: "Inspect items that need a human decision.",
    icon: "review",
    emptyTitle: "Review is not connected",
    emptyBody: "No review items are loaded. The shell does not create sample decisions.",
  },
  {
    id: "search",
    label: "Search",
    group: "data",
    stepGroup: "step2",
    secondary: true,
    description: "Find material in your local data workspace.",
    icon: "search",
    emptyTitle: "Choose a workspace to search",
    emptyBody: "Search needs a connected local index. Nothing is sent to a remote service.",
  },
  {
    id: "export",
    label: "Export",
    group: "data",
    stepGroup: "step2",
    secondary: true,
    description: "Create a verified export from accepted data.",
    icon: "export",
    emptyTitle: "No verified export is available",
    emptyBody: "Export controls remain unavailable until DataForge can validate a dataset.",
  },
  {
    id: "studio",
    label: "Model Studio",
    group: "data",
    stepGroup: "step3",
    stepNumber: "3",
    description: "Fine-tune with Unsloth on Google Colab and extract Anthropic-style steering vectors.",
    icon: "spark",
    emptyTitle: "Model Studio needs a workspace",
    emptyBody: "Open a valid local workspace to configure Google Colab, Unsloth fine-tuning, and Steering.",
  },
  {
    id: "eval",
    label: "Eval Lab",
    group: "data",
    stepGroup: "step3",
    stepNumber: "4",
    description: "Compare Base vs Steered vs Fine-tuned outputs side-by-side and bake directions.",
    icon: "diagnostics",
    emptyTitle: "Eval Lab needs a workspace",
    emptyBody: "Open a valid local workspace and extract at least one steering vector first.",
  },
  {
    id: "diagnostics",
    label: "Diagnostics",
    group: "system",
    stepGroup: "system",
    description: "Understand what is available on this device.",
    icon: "diagnostics",
    emptyTitle: "Desktop shell is running",
    emptyBody: "System checks appear here when a local workspace is open.",
  },
  {
    id: "settings",
    label: "Settings",
    group: "system",
    stepGroup: "system",
    description: "Adjust this desktop interface.",
    icon: "settings",
    emptyTitle: "Interface preferences",
    emptyBody: "These settings affect only the appearance of this desktop shell.",
  },
];

const stepGroupHeadings: Record<StepGroup, TranslationKey> = {
  start: "nav.stepStart",
  step1: "nav.step1",
  step2: "nav.step2",
  step3: "nav.step3",
  system: "nav.system",
};

const DEFAULT_OPEN_TABS: RouteId[] = ["home", "sources", "datasets", "studio", "eval"];

const themeKey = "dataforge.desktop.theme";

const routeKeys: Record<RouteId, { label: TranslationKey; description: TranslationKey; emptyTitle: TranslationKey; emptyBody: TranslationKey }> = {
  home: { label: "nav.overview", description: "route.overview.description", emptyTitle: "empty.overview.title", emptyBody: "empty.overview.body" },
  sources: { label: "nav.import", description: "route.import.description", emptyTitle: "empty.import.title", emptyBody: "empty.import.body" },
  jobs: { label: "nav.jobs", description: "route.jobs.description", emptyTitle: "empty.jobs.title", emptyBody: "empty.jobs.body" },
  datasets: { label: "nav.datasets", description: "route.datasets.description", emptyTitle: "empty.datasets.title", emptyBody: "empty.datasets.body" },
  review: { label: "nav.review", description: "route.review.description", emptyTitle: "empty.review.title", emptyBody: "empty.review.body" },
  search: { label: "nav.search", description: "route.search.description", emptyTitle: "empty.search.title", emptyBody: "empty.search.body" },
  export: { label: "nav.export", description: "route.export.description", emptyTitle: "empty.export.title", emptyBody: "empty.export.body" },
  studio: { label: "nav.studio", description: "route.studio.description", emptyTitle: "empty.studio.title", emptyBody: "empty.studio.body" },
  eval: { label: "nav.eval", description: "route.eval.description", emptyTitle: "empty.eval.title", emptyBody: "empty.eval.body" },
  diagnostics: { label: "nav.diagnostics", description: "route.diagnostics.description", emptyTitle: "empty.diagnostics.title", emptyBody: "empty.diagnostics.body" },
  settings: { label: "nav.settings", description: "route.settings.description", emptyTitle: "empty.settings.title", emptyBody: "empty.settings.body" },
};

function readTheme(): Theme {
  try {
    const saved = window.localStorage.getItem(themeKey);
    if (saved === "light" || saved === "dark" || saved === "system") return saved;
  } catch {
    // The shell remains usable if local preference storage is unavailable.
  }
  return "system";
}

function currentRoute(): RouteId {
  const id = window.location.hash.replace(/^#\/?/, "").split("?")[0] as RouteId;
  return routes.some((route) => route.id === id) ? id : "home";
}

function stateForError(error: unknown): BackendStatus["state"] {
  if (!(error instanceof DesktopIpcError)) return "disconnected";
  return ["DF620", "DF621", "DF622", "DF623"].includes(error.diagnostic.code)
    ? "unavailable"
    : "disconnected";
}

function workspaceStateLabel(state: WorkspaceResult["state"], t: (key: TranslationKey) => string): string {
  return t(({ not_selected: "status.workspaceNotSelected", missing: "status.workspaceMissing", valid: "status.workspaceReady", invalid: "status.workspaceInvalid", version_mismatch: "status.versionMismatch" } as const)[state]);
}

function serviceStateLabel(state: BackendStatus["state"], t: (key: TranslationKey) => string): string {
  return t(({ starting: "status.starting", connected: "status.ready", unavailable: "status.needsAttention", disconnected: "status.notReady" } as const)[state]);
}

function profileLabel(profile: ProfileCapability["id"], t: (key: TranslationKey) => string): string {
  return t(({ text: "profile.text", subtitle: "profile.subtitle", document: "profile.document", media: "profile.media" } as const)[profile]);
}

function urlClassLabel(urlClass: string, t: (key: TranslationKey) => string): string {
  return urlClass === "DIRECT_FILE" ? t("import.urlClass.direct") : t("import.urlClass.web");
}

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
  };

  const paths: Record<string, ReactNode> = {
    home: <><path d="m3 10 9-7 9 7" /><path d="M5 9v11h14V9" /><path d="M9 20v-6h6v6" /></>,
    source: <><path d="M12 16V4" /><path d="m7 9 5-5 5 5" /><path d="M4 16v4h16v-4" /></>,
    jobs: <><rect x="3" y="4" width="18" height="16" rx="3" /><path d="M8 9h8M8 13h5" /></>,
    datasets: <><ellipse cx="12" cy="5" rx="8" ry="3" /><path d="M4 5v7c0 1.7 3.6 3 8 3s8-1.3 8-3V5" /><path d="M4 12v7c0 1.7 3.6 3 8 3 2 0 3.9-.3 5.3-.9" /></>,
    review: <><path d="M8 4h12v16H8z" /><path d="M4 8H3v12h12v-1" /><path d="m11 12 2 2 4-4" /></>,
    search: <><circle cx="10.8" cy="10.8" r="6.8" /><path d="m16 16 5 5" /></>,
    export: <><path d="M12 15V3" /><path d="m7 8 5-5 5 5" /><path d="M4 14v6h16v-6" /></>,
    diagnostics: <><path d="M4 12h3l2-6 4 12 2-6h5" /><circle cx="12" cy="12" r="9" /></>,
    settings: <><circle cx="12" cy="12" r="3" /><path d="m19.4 15 .1.1 1.1 1.8-1.7 2.9-2.1-.5a8 8 0 0 1-1.7 1l-.4 2.2h-3.4l-.4-2.2a8 8 0 0 1-1.7-1l-2.1.5-1.7-2.9 1.1-1.8A8 8 0 0 1 6 13l-2-1 1-3.3 2.2-.2a8 8 0 0 1 1-1.7l-.6-2.1 3-1.7 1.7 1.3a8 8 0 0 1 2 0l1.7-1.3 3 1.7-.6 2.1a8 8 0 0 1 1 1.7l2.2.2 1 3.3-2 1a8 8 0 0 1-.3 2Z" transform="translate(-1 -1) scale(.92)" /></>,
    chevron: <path d="m9 18 6-6-6-6" />,
    close: <path d="M6 6l12 12M18 6 6 18" />,
    plus: <path d="M12 5v14M5 12h14" />,
    folder: <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z" />,
    brand: <path d="M2.5 8.5 H8 V7 H21.5 V9.5 H18 C16.5 11.5 16.5 14.5 17.8 16.5 H19.5 V18.5 H5.5 V16.5 H7.2 C8.5 14.5 8.5 12.5 7.4 11.2 C4.8 11 3.1 9.9 2.5 8.5 Z" />,
    sidebar: <><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M9 4v16" /></>,
    spark: <><path d="m12 3 1.6 6.4L20 11l-6.4 1.6L12 19l-1.6-6.4L4 11l6.4-1.6L12 3Z" /><path d="m19 16 .7 2.3L22 19l-2.3.7L19 22l-.7-2.3L16 19l2.3-.7L19 16Z" /></>,
  };

  return <svg {...common}>{paths[name] ?? paths.spark}</svg>;
}

function AppShell() {
  const { t, language, setLanguage } = useI18n();
  const [active, setActive] = useState<RouteId>(currentRoute);
  const [openTabs, setOpenTabs] = useState<RouteId[]>(() => {
    const initial = currentRoute();
    return DEFAULT_OPEN_TABS.includes(initial) ? [...DEFAULT_OPEN_TABS] : [...DEFAULT_OPEN_TABS, initial];
  });
  const [tabMenuOpen, setTabMenuOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [theme, setTheme] = useState<Theme>(readTheme);
  const [backend, setBackend] = useState<BackendStatus>({ state: "starting", diagnostic: null });
  const [workspace, setWorkspace] = useState<WorkspaceResult>({ state: "not_selected" });
  const [workspaceLoaded, setWorkspaceLoaded] = useState(false);
  const [onboardingStep, setOnboardingStep] = useState<OnboardingStep>(null);
  const [workspaceIntent, setWorkspaceIntent] = useState<"open" | "create" | null>(null);
  const [jobs, setJobs] = useState<JobDetail[]>([]);
  const [selectedFile, setSelectedFile] = useState<SelectedFile | null>(null);
  const [profiles, setProfiles] = useState<ProfileCapability[]>([]);
  const [selectedProfile, setSelectedProfile] = useState<string>("");
  const [sourceResult, setSourceResult] = useState<SourceIngestResult | null>(null);
  const [sftImportResult, setSftImportResult] = useState<StudioSftImportResult | null>(null);
  const [urlDraft, setUrlDraft] = useState("");
  const [urlInspection, setUrlInspection] = useState<UrlInspection | null>(null);
  const [urlProfiles, setUrlProfiles] = useState<ProfileCapability[]>([]);
  const [selectedUrlProfile, setSelectedUrlProfile] = useState("");
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);
  const route = routes.find((item) => item.id === active) ?? routes[0];
  const headingRef = useRef<HTMLHeadingElement>(null);
  const previousView = useRef<string | null>(null);
  const tabMenuRef = useRef<HTMLDivElement>(null);
  const showingOnboarding = active === "home" && onboardingStep !== null;
  const routeLabel = t(routeKeys[route.id].label);
  const helpRoute = (route.id === "home" ? "overview" : route.id === "sources" ? "import" : route.id) as HelpRoute;
  const closeHelp = useCallback(() => setHelpOpen(false), []);

  const refreshJobs = useCallback(async () => {
    if (workspace.state !== "valid") return;
    const result = await desktopIpc.listRecentJobs();
    setJobs(result.jobs);
  }, [workspace.state]);

  const refreshWorkspace = useCallback(async () => {
    const result = await desktopIpc.workspaceCheck();
    setWorkspace(result);
    return result;
  }, []);

  useEffect(() => {
    let active = true;
    const update = (status: BackendStatus) => {
      if (active) setBackend(status);
    };
    const connect = async () => {
      try {
        update(await desktopIpc.initializeBackend());
        await desktopIpc.healthPing();
        const currentWorkspace = await desktopIpc.workspaceCheck();
        if (active) {
          setWorkspace(currentWorkspace);
          setWorkspaceLoaded(true);
          setOnboardingStep(currentWorkspace.state === "valid" ? null : currentWorkspace.state === "not_selected" ? "welcome" : "workspace");
        }
        if (currentWorkspace.state === "valid") {
          const recent = await desktopIpc.listRecentJobs();
          if (active) setJobs(recent.jobs);
        }
        update({ state: "connected", diagnostic: null });
      } catch (error) {
        if (active) setWorkspaceLoaded(true);
        update({
          state: stateForError(error),
          diagnostic: error instanceof DesktopIpcError ? error.diagnostic : null,
        });
      }
    };
    void connect();

    const timer = window.setInterval(() => {
      void desktopIpc.healthPing()
        .then(() => update({ state: "connected", diagnostic: null }))
        .catch((error: unknown) => update({ state: stateForError(error), diagnostic: error instanceof DesktopIpcError ? error.diagnostic : null }));
    }, 5000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (backend.state !== "connected" || workspace.state !== "valid") return;
    const timer = window.setInterval(() => {
      void refreshJobs().catch(() => undefined);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [backend.state, workspace.state, refreshJobs]);

  useEffect(() => {
    const syncRoute = () => setActive(currentRoute());
    window.addEventListener("hashchange", syncRoute);
    return () => window.removeEventListener("hashchange", syncRoute);
  }, []);

  useEffect(() => {
    setOpenTabs((prev) => (prev.includes(active) ? prev : [...prev, active]));
  }, [active]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const isEditable = target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "b" && !isEditable) {
        event.preventDefault();
        setSidebarCollapsed((prev) => !prev);
      } else if (event.key === "Escape") {
        setTabMenuOpen(false);
      }
    };
    const onPointerDown = (event: MouseEvent) => {
      if (tabMenuRef.current && !tabMenuRef.current.contains(event.target as Node)) {
        setTabMenuOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("mousedown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("mousedown", onPointerDown);
    };
  }, []);

  useEffect(() => {
    const view = `${active}:${showingOnboarding ? onboardingStep : "app"}`;
    if (previousView.current !== null && previousView.current !== view) {
      headingRef.current?.focus();
      const pageScroll = document.querySelector<HTMLElement>(".page-scroll");
      if (pageScroll) pageScroll.scrollTop = 0;
    }
    previousView.current = view;
  }, [active, onboardingStep, showingOnboarding]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem(themeKey, theme);
    } catch {
      // Appearance still works for this session if storage is unavailable.
    }
  }, [theme]);

  const link = (id: RouteId) => `#/${id}`;
  const closedRoutes = routes.filter((item) => !openTabs.includes(item.id));
  const tabMenuRoutes = closedRoutes.length > 0 ? closedRoutes : routes;

  function navigateTo(id: RouteId) {
    window.location.hash = `#/${id}`;
    setActive(id);
    setOpenTabs((prev) => (prev.includes(id) ? prev : [...prev, id]));
    setTabMenuOpen(false);
  }

  function closeTab(id: RouteId) {
    if (openTabs.length <= 1) return;
    const idx = openTabs.indexOf(id);
    const nextTabs = openTabs.filter((item) => item !== id);
    setOpenTabs(nextTabs);
    if (active === id) {
      const nextId = nextTabs[Math.min(idx, nextTabs.length - 1)] ?? "home";
      window.location.hash = `#/${nextId}`;
      setActive(nextId);
    }
  }

  function cycleTheme() {
    setTheme((prev) => (prev === "system" ? "light" : prev === "light" ? "dark" : "system"));
  }

  function toggleLanguage() {
    setLanguage(language === "en" ? "vi" : "en");
  }

  async function runAction(action: () => Promise<void>) {
    if (busy) return;
    setBusy(true);
    setActionError(null);
    try {
      await action();
    } catch (error) {
      setActionError(error instanceof DesktopIpcError
        ? `${t("common.error.action")} (${error.diagnostic.code})`
        : t("common.error.action"));
    } finally {
      setBusy(false);
    }
  }

  async function chooseWorkspace(intent?: "open" | "create") {
    setWorkspaceIntent(intent ?? null);
    await runAction(async () => {
      const result = await desktopIpc.selectWorkspace();
      setWorkspace(result);
      setJobs([]);
      setSelectedFile(null);
      setProfiles([]);
      setSourceResult(null);
      setSftImportResult(null);
      setUrlInspection(null);
      setUrlProfiles([]);
      setSelectedUrlProfile("");
      if (result.state === "valid") {
        if (onboardingStep) setOnboardingStep("readiness");
        const recent = await desktopIpc.listRecentJobs();
        setJobs(recent.jobs);
      } else if (onboardingStep) {
        setOnboardingStep("workspace");
      }
    });
  }

  async function initializeWorkspace() {
    await runAction(async () => {
      const result = await desktopIpc.initializeWorkspace();
      setWorkspace(result);
      if (result.state === "valid") {
        if (onboardingStep) setOnboardingStep("readiness");
        const recent = await desktopIpc.listRecentJobs();
        setJobs(recent.jobs);
      }
    });
  }

  async function chooseSource() {
    await runAction(async () => {
      const selected = await desktopIpc.selectSourceFile();
      if (!selected) return;
      setSelectedFile(selected);
      setSourceResult(null);
      const result = await desktopIpc.listProfiles();
      setProfiles(result.profiles);
      setSelectedProfile(result.profiles.find((item) => item.available)?.id ?? "");
    });
  }

  async function importSftPairs() {
    await runAction(async () => {
      const imported = await desktopIpc.studioImportPairsFile();
      if (imported) {
        setSftImportResult(imported);
      }
    });
  }

  async function inspectUrl() {
    const requestedUrl = urlDraft.trim();
    if (!requestedUrl || workspace.state !== "valid") return;
    await runAction(async () => {
      setUrlInspection(null);
      setUrlProfiles([]);
      setSelectedUrlProfile("");
      const inspected = await desktopIpc.inspectUrl(requestedUrl);
      const availableProfiles = await desktopIpc.listProfilesForSuffix(inspected.logicalSuffix);
      setUrlInspection(inspected);
      setUrlProfiles(availableProfiles.profiles);
      setSelectedUrlProfile(availableProfiles.profiles.find((item) => item.available)?.id ?? "");
    });
  }

  function changeUrl(value: string) {
    setUrlDraft(value);
    setUrlInspection(null);
    setUrlProfiles([]);
    setSelectedUrlProfile("");
  }

  async function importUrlAndStart() {
    if (!urlInspection || !selectedUrlProfile) return;
    await runAction(async () => {
      const imported = await desktopIpc.ingestUrl(urlInspection.canonicalUrl);
      setSourceResult(imported);
      await desktopIpc.submitJob(imported.materializationId, selectedUrlProfile);
      await refreshJobs();
      window.location.hash = "#/jobs";
    });
  }

  async function importAndStart() {
    if (!selectedFile || !selectedProfile) return;
    await runAction(async () => {
      const imported = sourceResult ?? await desktopIpc.ingestSelectedFile();
      setSourceResult(imported);
      await desktopIpc.submitJob(imported.materializationId, selectedProfile);
      await refreshJobs();
      window.location.hash = "#/jobs";
    });
  }

  async function changeJob(jobId: string, operation: "cancel" | "resume" | "retry") {
    await runAction(async () => {
      if (operation === "cancel") await desktopIpc.cancelJob(jobId);
      else if (operation === "resume") await desktopIpc.resumeJob(jobId);
      else await desktopIpc.retryJob(jobId);
      await refreshJobs();
    });
  }

  return (
    <div className={`desktop-shell${sidebarCollapsed ? " sidebar-collapsed" : ""}`}>
      <aside className={`sidebar${sidebarCollapsed ? " collapsed" : ""}`} aria-label={t("app.localWorkspace")}>
        <a className="brand" href={link("home")} aria-label={t("nav.overview")}>
          <span className="brand-mark" aria-hidden="true"><Icon name="brand" size={16} /></span>
          <span className="brand-copy">
            <span className="brand-name">DataForge</span>
          </span>
        </a>

        <div className={`connection-card connection-${backend.state}`} role="status" aria-live="polite">
          <span className="connection-icon"><span className="connection-dot" /></span>
          <span className="connection-copy">
            <strong>{serviceStateLabel(backend.state, t)}</strong>
            <span>{backend.state === "connected" ? workspace.state === "valid" ? workspace.displayName ?? t("status.workspaceReady") : workspaceStateLabel(workspace.state, t) : t("status.openDiagnostics")}</span>
          </span>
        </div>

        <nav className="primary-nav" aria-label={t("app.mainNavigation")}>
          {(["start", "step1", "step2", "step3", "system"] as const).map((group) => {
            const groupRoutes = routes.filter((item) => item.stepGroup === group);
            const title = t(stepGroupHeadings[group]);
            return (
              <div className="nav-group" key={group}>
                <h2 className="nav-heading">{title}</h2>
                {groupRoutes.map((item) => (
                  <a
                    key={item.id}
                    className={`nav-link${item.secondary ? " nav-link-secondary" : ""}${active === item.id ? " active" : ""}`}
                    href={link(item.id)}
                    aria-current={active === item.id ? "page" : undefined}
                  >
                    {item.stepNumber
                      ? <span className="nav-step-badge" aria-hidden="true">{item.stepNumber}</span>
                      : <Icon name={item.icon} />}
                    <span>{t(routeKeys[item.id].label)}</span>
                    {active === item.id && <span className="nav-active-mark" aria-hidden="true" />}
                  </a>
                ))}
              </div>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-footer">
            <span className="footer-mark">DF</span>
            <span>{t("app.desktopShell")} <span className="version-label">0.1</span></span>
            <span className="footer-spacer" />
            <span className="footer-state">{t("app.shellReady")}</span>
          </div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="editor-tabs-bar">
          <button
            type="button"
            className="sidebar-toggle"
            aria-label={t("app.toggleSidebar")}
            title="⌘B"
            aria-expanded={!sidebarCollapsed}
            onClick={() => setSidebarCollapsed((prev) => !prev)}
          >
            <Icon name="sidebar" size={16} />
          </button>

          <div className="editor-tabs-list" role="tablist" aria-label={t("app.openTabs")}>
            {openTabs.map((tabId) => {
              const tabRoute = routes.find((item) => item.id === tabId) ?? routes[0];
              const tabLabel = t(routeKeys[tabId].label);
              return (
                <div key={tabId} className={`editor-tab${active === tabId ? " active" : ""}`}>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={active === tabId}
                    className="editor-tab-trigger"
                    onClick={() => navigateTo(tabId)}
                  >
                    <Icon name={tabRoute.icon} size={13} />
                    <span>{tabLabel}</span>
                  </button>
                  {openTabs.length > 1 && (
                    <button
                      type="button"
                      className="editor-tab-close"
                      aria-label={t("app.closeTab", { label: tabLabel })}
                      onClick={(event) => {
                        event.stopPropagation();
                        closeTab(tabId);
                      }}
                    >
                      <Icon name="close" size={11} />
                    </button>
                  )}
                </div>
              );
            })}
          </div>

          <div className="editor-tab-add-wrap" ref={tabMenuRef}>
            <button
              type="button"
              className="editor-tab-add"
              aria-label={t("app.newTab")}
              aria-expanded={tabMenuOpen}
              aria-haspopup="menu"
              onClick={() => setTabMenuOpen((prev) => !prev)}
            >
              <Icon name="plus" size={13} />
            </button>
            {tabMenuOpen && (
              <div className="editor-tab-menu" role="menu" aria-label={t("app.newTab")}>
                {tabMenuRoutes.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    role="menuitem"
                    className={`editor-tab-menu-item${active === item.id ? " active" : ""}`}
                    onClick={() => navigateTo(item.id)}
                  >
                    <Icon name={item.icon} size={13} />
                    <span>{t(routeKeys[item.id].label)}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="topbar-right">
            <span className="local-badge"><span aria-hidden="true" />{t("app.localWorkspace")}</span>
            <span className="topbar-divider" aria-hidden="true" />
            <button
              type="button"
              className="topbar-settings"
              aria-label={t("app.openSettings")}
              onClick={() => navigateTo("settings")}
            >
              <Icon name="settings" size={16} />
            </button>
          </div>
        </header>

        <div className="breadcrumb-bar" aria-label={t("app.currentLocation")}>
          <div className="breadcrumb">
            <span>DataForge</span>
            <Icon name="chevron" size={12} />
            <span>{t(stepGroupHeadings[route.stepGroup])}</span>
            <Icon name="chevron" size={12} />
            <strong>{routeLabel}</strong>
          </div>
          {workspace.state === "valid" && workspace.displayName && (
            <span className="topbar-workspace-pill">{workspace.displayName}</span>
          )}
        </div>

        <div className="page-scroll">
          <section className="page-heading">
            <div>
              <div className="eyebrow">{showingOnboarding ? t("onboarding.gettingStarted") : route.group === "workspace" ? t("group.yourWorkspace") : route.group === "data" ? t("group.dataWorkflow") : t("group.preferences")}</div>
              <h1 ref={headingRef} tabIndex={-1}>{showingOnboarding ? onboardingStep === "welcome" ? t("onboarding.welcome") : onboardingStep === "workspace" ? t("onboarding.chooseWorkspace") : t("onboarding.systemCheck") : route.id === "home" ? t("home.title") : routeLabel}</h1>
              <p className="page-subtitle">{showingOnboarding ? t("onboarding.subtitle") : t(routeKeys[route.id].description)}</p>
            </div>
            <div className="page-heading-actions">
              <button className="help-trigger" type="button" aria-label={t("help.open")} title={t("help.open")} onClick={() => setHelpOpen(true)}>?</button>
            </div>
          </section>

          <ContextHelpDialog route={helpRoute} open={helpOpen} onClose={closeHelp} />

          {!showingOnboarding && workspace.state === "valid" && (["sources", "jobs", "datasets", "review", "studio", "eval"] as RouteId[]).includes(route.id) && (
            <FineTuneStepper active={route.id} go={link} />
          )}

          {actionError && <div className="action-error" role="alert">{actionError}</div>}

          {route.id === "home" ? !workspaceLoaded ? (
            <div className="empty-inline" role="status" aria-live="polite">{t("onboarding.connecting")}</div>
          ) : onboardingStep ? (
            <OnboardingPage
              step={onboardingStep}
              backend={backend}
              workspace={workspace}
              workspaceIntent={workspaceIntent}
              busy={busy}
              onBegin={() => setOnboardingStep("workspace")}
              onChooseWorkspace={chooseWorkspace}
              onInitializeWorkspace={initializeWorkspace}
              onOpenDataForge={() => setOnboardingStep(null)}
            />
          ) : (
            <HomePage go={link} backend={backend} workspace={workspace} jobs={jobs} onChooseWorkspace={chooseWorkspace} onInitializeWorkspace={initializeWorkspace} />
          ) : route.id === "sources" ? (
            <SourcesPage workspace={workspace} selectedFile={selectedFile} profiles={profiles} selectedProfile={selectedProfile} sourceResult={sourceResult} sftImportResult={sftImportResult} urlDraft={urlDraft} urlInspection={urlInspection} urlProfiles={urlProfiles} selectedUrlProfile={selectedUrlProfile} busy={busy} onUrlChange={changeUrl} onInspectUrl={inspectUrl} onSelectUrlProfile={setSelectedUrlProfile} onImportUrlAndStart={importUrlAndStart} onChooseWorkspace={chooseWorkspace} onInitializeWorkspace={initializeWorkspace} onChooseSource={chooseSource} onImportSftPairs={importSftPairs} onSelectProfile={setSelectedProfile} onImportAndStart={importAndStart} />
          ) : route.id === "jobs" ? (
            <JobsPage jobs={jobs} workspace={workspace} sourceResult={sourceResult} busy={busy} onRefresh={() => runAction(async () => { await refreshWorkspace(); await refreshJobs(); })} onChange={changeJob} />
          ) : route.id === "datasets" ? (
            <DatasetsPage ready={workspace.state === "valid" && backend.state === "connected"} />
          ) : route.id === "review" ? (
            <ReviewPage ready={workspace.state === "valid" && backend.state === "connected"} />
          ) : route.id === "search" ? (
            <SearchPage ready={workspace.state === "valid" && backend.state === "connected"} />
          ) : route.id === "export" ? (
            <ExportPage ready={workspace.state === "valid" && backend.state === "connected"} />
          ) : route.id === "studio" ? (
            <ModelStudioPage
              ready={workspace.state === "valid" && backend.state === "connected"}
              workspace={workspace}
              backend={backend}
              onChooseWorkspace={chooseWorkspace}
              onInitializeWorkspace={initializeWorkspace}
            />
          ) : route.id === "eval" ? (
            <EvalLabPage
              ready={workspace.state === "valid" && backend.state === "connected"}
              workspace={workspace}
              backend={backend}
              onChooseWorkspace={chooseWorkspace}
              onInitializeWorkspace={initializeWorkspace}
            />
          ) : route.id === "settings" ? (
            <SettingsPage theme={theme} setTheme={setTheme} language={language} setLanguage={setLanguage} />
          ) : route.id === "diagnostics" ? (
            <DiagnosticsPage backend={backend} workspace={workspace} />
          ) : (
            <EmptyPage route={route} />
          )}

          <footer className="page-footer">
            <span>DataForge Desktop</span><span className="footer-separator">·</span>
            <span>{t("app.localInterface")}</span><span className="footer-spacer" />
            <span className="footer-copyright">{t("app.builtForFocusedWork")}</span>
          </footer>
        </div>

        <div className="statusbar">
          <div className="statusbar-left">
            <button
              type="button"
              className={`statusbar-workspace${workspace.state === "valid" ? " is-valid" : ""}`}
              aria-label={t("statusbar.switchWorkspace")}
              disabled={backend.state !== "connected"}
              onClick={() => void chooseWorkspace("open")}
            >
              <Icon name="folder" size={12} />
              <span>{workspace.state === "valid" && workspace.displayName ? workspace.displayName : t("statusbar.noWorkspace")}</span>
            </button>
            <span className={`statusbar-engine statusbar-engine-${backend.state}`}>
              <span className="statusbar-dot" aria-hidden="true" />
              {backend.state === "connected"
                ? t("statusbar.engineConnected")
                : backend.state === "starting"
                  ? t("statusbar.engineStarting")
                  : t("statusbar.engineAttention")}
            </span>
          </div>
          <div className="statusbar-right">
            <button
              type="button"
              className="statusbar-item"
              aria-label={t("statusbar.toggleLanguage")}
              onClick={toggleLanguage}
            >
              {language.toUpperCase()}
            </button>
            <button
              type="button"
              className="statusbar-item"
              aria-label={t("statusbar.cycleTheme")}
              onClick={cycleTheme}
            >
              <span aria-hidden="true">{theme === "system" ? "Auto" : theme === "light" ? "Light" : "Dark"}</span>
            </button>
            <span className="statusbar-version">DataForge 0.1</span>
          </div>
        </div>
      </main>
    </div>
  );
}

function FineTuneStepper({ active, go }: { active: RouteId; go: (id: RouteId) => string }) {
  const { t } = useI18n();
  const activeStage = active === "sources" || active === "jobs" ? 1
    : active === "datasets" || active === "review" ? 2
      : active === "studio" ? 3
        : 4;
  const steps: { stage: number; target: RouteId; label: string }[] = [
    { stage: 1, target: "sources", label: t("flow.step1") },
    { stage: 2, target: "datasets", label: t("flow.step2") },
    { stage: 3, target: "studio", label: t("flow.step3") },
    { stage: 4, target: "eval", label: t("flow.step4") },
  ];
  return (
    <nav className="step-guide-bar" aria-label={t("flow.ariaLabel")}>
      {steps.map((step) => (
        <a
          key={step.target}
          href={go(step.target)}
          className={`step-guide-item${activeStage === step.stage ? " active" : activeStage > step.stage ? " done" : ""}`}
        >
          {step.label}
        </a>
      ))}
    </nav>
  );
}

function HomePage({
  go,
  backend,
  workspace,
  jobs,
  onChooseWorkspace,
  onInitializeWorkspace,
}: {
  go: (id: RouteId) => string;
  backend: BackendStatus;
  workspace: WorkspaceResult;
  jobs: JobDetail[];
  onChooseWorkspace: () => void;
  onInitializeWorkspace: () => void;
}) {
  const { t } = useI18n();
  const connectionMessage = backend.state === "connected"
    ? workspace.state === "valid"
      ? `${workspaceStateLabel(workspace.state, t)}${workspace.displayName ? `: ${workspace.displayName}` : "."}`
      : workspace.state === "not_selected"
        ? t("home.chooseLocalWorkspace")
        : `${workspaceStateLabel(workspace.state, t)}. ${t("home.noChanges")}`
    : backend.state === "starting"
      ? t("home.checkingService")
      : t("home.serviceUnavailable");
  const connectionTitle = serviceStateLabel(backend.state, t);

  return (
    <div className="home-content">
      <section className="welcome-panel" aria-labelledby="welcome-title">
        <div className="welcome-copy">
          <div className="welcome-kicker"><span className="welcome-kicker-dot" /> {t("home.localWorkspace")}</div>
          <h2 id="welcome-title">{t("home.heroTitle")}<br /><em>{t("home.heroEmphasis")}</em></h2>
          <p>{connectionMessage}</p>
          <div className="welcome-actions-row">
            <button className="primary-action" type="button" onClick={onChooseWorkspace} disabled={backend.state !== "connected"}>{t("home.openWorkspace")}</button>
            {workspace.state === "valid" && (
              <a className="secondary-action" href={jobs.length === 0 ? go("sources") : go("studio")}>
                {jobs.length === 0 ? t("home.startStep1") : t("home.openStep3")}
              </a>
            )}
          </div>
          {workspace.state === "missing" && <button className="secondary-action" type="button" onClick={onInitializeWorkspace}>{t("home.createWorkspace")}</button>}
        </div>
      </section>

      <section className="section-block" aria-labelledby="start-heading">
        <div className="section-title-row">
          <div><div className="eyebrow">{t("home.workspace")}</div><h2 id="start-heading">{t("home.chooseWhereToBegin")}</h2></div>
          <span className="section-caption">{workspaceStateLabel(workspace.state, t)}{workspace.displayName ? ` · ${workspace.displayName}` : ""}</span>
        </div>
        <div className="workflow-grid">
          <WorkflowCard number="01" title={t("nav.import")} body={t("home.importBody")} icon="source" href={go("sources")} />
          <WorkflowCard number="02" title={t("nav.datasets")} body={t("home.datasetsBody")} icon="datasets" href={go("datasets")} />
          <WorkflowCard number="03" title={t("nav.studio")} body={t("home.studioBody")} icon="spark" href={go("studio")} />
          <WorkflowCard number="04" title={t("nav.eval")} body={t("home.evalBody")} icon="diagnostics" href={go("eval")} />
        </div>
      </section>

      <section className="recent-jobs" aria-labelledby="recent-jobs-title">
      <div className="section-title-row"><div><div className="eyebrow">{t("home.processingActivity")}</div><h2 id="recent-jobs-title">{t("home.recentJobs")}</h2></div><a className="banner-link" href={go("jobs")}>{t("home.openList")} <Icon name="chevron" size={14} /></a></div>
        {workspace.state !== "valid" ? <p className="muted-copy">{t("home.selectValidWorkspace")}</p> : jobs.length === 0 ? <p className="muted-copy">{t("home.noJobs")}</p> : jobs.slice(0, 3).map((job) => <JobRow key={job.jobId} job={job} />)}
      </section>

      <HomeDataSummary ready={workspace.state === "valid" && backend.state === "connected"} />

      <section className="connection-banner" aria-label={t("home.dataForgeStatus")}>
        <span className="banner-symbol"><Icon name="diagnostics" size={18} /></span>
        <div><strong>{connectionTitle}</strong><p>{connectionMessage}</p></div>
        <a href={go("diagnostics")} className="banner-link">{t("home.viewDetails")} <Icon name="chevron" size={14} /></a>
      </section>
    </div>
  );
}

function OnboardingPage({
  step,
  backend,
  workspace,
  workspaceIntent,
  busy,
  onBegin,
  onChooseWorkspace,
  onInitializeWorkspace,
  onOpenDataForge,
}: {
  step: Exclude<OnboardingStep, null>;
  backend: BackendStatus;
  workspace: WorkspaceResult;
  workspaceIntent: "open" | "create" | null;
  busy: boolean;
  onBegin: () => void;
  onChooseWorkspace: (intent: "open" | "create") => void;
  onInitializeWorkspace: () => void;
  onOpenDataForge: () => void;
}) {
  const { t } = useI18n();
  return (
    <section className="onboarding-surface" aria-labelledby="onboarding-title">
      {step === "welcome" ? <>
        <div className="eyebrow">{t("onboarding.dataStaysLocal")}</div>
        <h2 id="onboarding-title">{t("onboarding.clearPlace")}</h2>
        <p>{t("onboarding.explainer")}</p>
        <button className="primary-action" type="button" onClick={onBegin}>{t("onboarding.getStarted")}</button>
      </> : step === "workspace" ? <>
        <div className="eyebrow">{t("onboarding.step1")}</div>
        <h2 id="onboarding-title">{t("onboarding.openOrCreate")}</h2>
        <p>{t("onboarding.existingWorkspace")}</p>
        <div className="onboarding-actions">
          <button className="primary-action" type="button" onClick={() => onChooseWorkspace("open")} disabled={busy || backend.state !== "connected"}>{t("onboarding.openExisting")}</button>
          <button className="secondary-action" type="button" onClick={() => onChooseWorkspace("create")} disabled={busy || backend.state !== "connected"}>{t("onboarding.chooseNewFolder")}</button>
        </div>
        {workspace.state === "missing" && <div className="onboarding-note" role="status">
          <p>{t(workspaceIntent === "open" ? "onboarding.notWorkspaceOpen" : "onboarding.notWorkspaceCreate")} {t("onboarding.nothingChanged")}</p>
          <button className="primary-action" type="button" onClick={onInitializeWorkspace} disabled={busy}>{t("onboarding.createHere")}</button>
          <button className="secondary-action" type="button" onClick={() => onChooseWorkspace("open")} disabled={busy || backend.state !== "connected"}>{t("onboarding.chooseAnother")}</button>
        </div>}
        {backend.state !== "connected" && <p className="onboarding-note" role="status">{t("onboarding.serviceNotReady")}</p>}
      </> : <>
        <div className="eyebrow">{t("onboarding.step2")}</div>
        <h2 id="onboarding-title">{t("onboarding.yourWorkspaceReady")}</h2>
        <div className="readiness-card" role="status" aria-live="polite">
          <strong>{backend.state === "connected" ? t("onboarding.serviceConnected") : backend.state === "starting" ? t("onboarding.checkingService") : t("onboarding.serviceUnavailable")}</strong>
          <span>{workspace.displayName ?? t("onboarding.workspaceOnMac")}</span>
        </div>
        <p>{t("onboarding.optionalFeatures")}</p>
        <div className="onboarding-actions">
          <a className="secondary-action" href="#/diagnostics">{t("onboarding.viewSystemStatus")}</a>
          <button className="primary-action" type="button" onClick={onOpenDataForge}>{t("onboarding.openDataForge")}</button>
        </div>
      </>}
    </section>
  );
}

function SourcesPage({
  workspace,
  selectedFile,
  profiles,
  selectedProfile,
  sourceResult,
  sftImportResult,
  urlDraft,
  urlInspection,
  urlProfiles,
  selectedUrlProfile,
  busy,
  onChooseWorkspace,
  onInitializeWorkspace,
  onChooseSource,
  onImportSftPairs,
  onSelectProfile,
  onImportAndStart,
  onUrlChange,
  onInspectUrl,
  onSelectUrlProfile,
  onImportUrlAndStart,
}: {
  workspace: WorkspaceResult;
  selectedFile: SelectedFile | null;
  profiles: ProfileCapability[];
  selectedProfile: string;
  sourceResult: SourceIngestResult | null;
  sftImportResult: StudioSftImportResult | null;
  urlDraft: string;
  urlInspection: UrlInspection | null;
  urlProfiles: ProfileCapability[];
  selectedUrlProfile: string;
  busy: boolean;
  onChooseWorkspace: () => void;
  onInitializeWorkspace: () => void;
  onChooseSource: () => void;
  onImportSftPairs: () => void;
  onSelectProfile: (profile: string) => void;
  onImportAndStart: () => void;
  onUrlChange: (value: string) => void;
  onInspectUrl: () => void;
  onSelectUrlProfile: (profile: string) => void;
  onImportUrlAndStart: () => void;
}) {
  const { t } = useI18n();
  return (
      <section className="workflow-surface" aria-labelledby="sources-title">
      <div className="workflow-step"><span className="step-number">1</span><div><h2 id="sources-title">{t("import.workspace")}</h2><p>{workspace.state === "valid" ? t("import.using", { name: workspace.displayName ?? t("import.localWorkspace") }) : workspaceStateLabel(workspace.state, t)}</p></div><button className="secondary-action" type="button" onClick={onChooseWorkspace} disabled={busy}>{t("import.openWorkspace")}</button></div>
      {workspace.state === "missing" && <div className="inline-note">{t("import.folderMissing")}</div>}
      {workspace.state === "missing" && <button className="primary-action" type="button" onClick={onInitializeWorkspace} disabled={busy}>{t("import.createInFolder")}</button>}
      {workspace.state === "valid" ? (
        <>
          <div className="workflow-step sft-quick-import">
            <span className="step-number">★</span>
            <div>
              <h2>{t("import.sftTitle")}</h2>
              <p>{t("import.sftBody")}</p>
            </div>
            <button className="primary-action" type="button" onClick={onImportSftPairs} disabled={busy}>
              {t("import.sftButton")}
            </button>
          </div>
          {sftImportResult && (
            <div className="source-result" role="status">
              <strong>{t("import.sftReady")}: {sftImportResult.display_name}</strong>
              <span>{t("import.sftSummary", { accepted: sftImportResult.accepted_count, format: sftImportResult.source_format.toUpperCase() })}</span>
              {(sftImportResult.qa_warnings?.length ?? 0) > 0 && (
                <div className="sft-qa-warnings">
                  <strong>{t("import.sftQaTitle")}</strong>
                  <ul>
                    {sftImportResult.qa_warnings!.map((warn) => (
                      <li key={warn.code} className={warn.severity === "warning" ? "qa-warn" : "qa-info"}>
                        <code>{warn.code}</code>: {warn.message}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              <div className="welcome-actions-row">
                <a
                  className="primary-action"
                  href={`#/studio?dataset=${encodeURIComponent(sftImportResult.manifest_artifact_id)}`}
                >
                  {t("import.sftGoToStudio")}
                </a>
              </div>
            </div>
          )}
          <div className="workflow-step"><span className="step-number">2</span><div><h2>{t("import.oneFile")}</h2><p>{selectedFile ? `${selectedFile.displayName} · ${formatBytes(selectedFile.sizeBytes)} · ${selectedFile.suffix}` : t("import.fileHint")}</p></div><button className="secondary-action" type="button" onClick={onChooseSource} disabled={busy}>{t("import.chooseFile")}</button></div>
          {selectedFile && <div className="profile-picker"><div><h2>{t("import.options")}</h2><p>{t("import.optionsHelp")}</p></div>{profiles.length === 0 ? <p className="muted-copy">{t("import.noOptions")}</p> : <div className="profile-options">{profiles.map((profile) => <label className={`profile-option${profile.available ? "" : " unavailable"}`} key={profile.id}><input type="radio" name="profile" value={profile.id} checked={selectedProfile === profile.id} disabled={!profile.available || busy} onChange={() => onSelectProfile(profile.id)} /><span><strong>{profileLabel(profile.id, t)}</strong><small>{profile.available ? t("import.ready") : profile.reason === "optional_runtime_unavailable" ? t("import.optionalNotInstalled") : t("import.notConfigured")}</small></span></label>)}</div>}</div>}
          {sourceResult && <div className="source-result" role="status"><strong>{t("import.sourcePrepared")}</strong><span>{sourceResult.reused ? t("import.verifiedReused") : t("import.addedToWorkspace")}</span><details><summary>{t("import.technicalDetails")}</summary><dl><dt>{t("import.sourceId")}</dt><dd><code>{sourceResult.sourceAssetId}</code></dd><dt>{t("import.contentHash")}</dt><dd><code>{sourceResult.contentHash}</code></dd></dl></details></div>}
          {selectedFile && <button className="primary-action" type="button" onClick={onImportAndStart} disabled={busy || !selectedProfile}>{busy ? t("import.sending") : t("import.start")}</button>}
          <section className="url-import" aria-labelledby="url-import-title">
            <div><h2 id="url-import-title">{t("import.fromUrl")}</h2><p>{t("import.urlHelp")}</p></div>
            <label className="url-input-label" htmlFor="source-url">{t("import.urlLabel")}</label>
            <div className="url-import-controls">
              <input id="source-url" type="url" autoComplete="url" placeholder="https://example.com/file.txt" value={urlDraft} onChange={(event) => onUrlChange(event.currentTarget.value)} disabled={busy} />
              <button className="secondary-action" type="button" onClick={onInspectUrl} disabled={busy || !urlDraft.trim()}>{busy ? t("import.checkingUrl") : t("import.analyzeUrl")}</button>
            </div>
            {urlInspection && <div className="url-inspection" role="status">
              <strong>{t("import.urlReady", { kind: urlClassLabel(urlInspection.urlClass, t) })}</strong>
              <code>{urlInspection.canonicalUrl}</code>
              <span>{t("import.urlHandler", { plugin: urlInspection.pluginId, version: urlInspection.pluginVersion })}</span>
              <span>{t("import.urlContent", { type: urlInspection.contentType, suffix: urlInspection.logicalSuffix, length: urlInspection.contentLength === null ? t("import.unknownSize") : formatBytes(urlInspection.contentLength) })}</span>
              <span>{t("import.urlPermissions", { permissions: urlInspection.permissions.join(", ") })}</span>
              {urlProfiles.length === 0 ? <p>{t("import.noOptions")}</p> : <div className="profile-options">{urlProfiles.map((profile) => <label className={`profile-option${profile.available ? "" : " unavailable"}`} key={profile.id}><input type="radio" name="url-profile" value={profile.id} checked={selectedUrlProfile === profile.id} disabled={!profile.available || busy} onChange={() => onSelectUrlProfile(profile.id)} /><span><strong>{profileLabel(profile.id, t)}</strong><small>{profile.available ? t("import.ready") : profile.reason === "optional_runtime_unavailable" ? t("import.optionalNotInstalled") : t("import.notConfigured")}</small></span></label>)}</div>}
              {urlProfiles.some((profile) => profile.available) && <button className="primary-action" type="button" onClick={onImportUrlAndStart} disabled={busy || !selectedUrlProfile}>{busy ? t("import.sending") : t("import.importUrl")}</button>}
            </div>}
          </section>
        </>
      ) : <div className="empty-inline"><p>{t("import.chooseWorkspaceFirst")}</p></div>}
    </section>
  );
}

function JobsPage({ jobs, workspace, sourceResult, busy, onRefresh, onChange }: {
  jobs: JobDetail[];
  workspace: WorkspaceResult;
  sourceResult: SourceIngestResult | null;
  busy: boolean;
  onRefresh: () => void;
  onChange: (jobId: string, operation: "cancel" | "resume" | "retry") => void;
}) {
  const { t } = useI18n();
  return (
    <section className="jobs-surface" aria-labelledby="jobs-title">
      <div className="jobs-toolbar"><div><h2 id="jobs-title">{t("jobs.processingStatus")}</h2><p>{t("jobs.statusHelp")}</p></div><button className="secondary-action" type="button" onClick={onRefresh} disabled={busy}>{t("jobs.refresh")}</button></div>
      {sourceResult && <div className="source-result" role="status"><strong>{t("jobs.sourceReady")}</strong><span>{sourceResult.reused ? t("import.verifiedReused") : t("import.addedToWorkspace")}</span><details><summary>{t("import.technicalDetails")}</summary><dl><dt>{t("import.sourceId")}</dt><dd><code>{sourceResult.sourceAssetId}</code></dd><dt>{t("import.contentHash")}</dt><dd><code>{sourceResult.contentHash}</code></dd></dl></details></div>}
      {workspace.state !== "valid" ? <div className="empty-inline">{t("jobs.noWorkspace")}</div> : jobs.length === 0 ? <div className="empty-inline">{t("jobs.none")}</div> : <div className="job-list">{jobs.map((job) => <article className="job-card" key={job.jobId}><JobRow job={job} /><details className="job-technical-details"><summary>{t("jobs.workDetails")}</summary><div className="job-counts">{Object.entries(job.counts).filter(([, count]) => count > 0).map(([state, count]) => <span key={state}>{state}: {count}</span>)}</div><div className="job-tasks">{job.tasks.map((task) => <div className="task-row" key={task.taskId}><span>{task.taskKind}</span><strong>{task.state}</strong><span>{t("jobs.attempts", { count: task.attemptCount })}</span>{task.diagnosticCode && <code>{task.diagnosticCode}</code>}</div>)}</div>{job.tasksTruncated && <p>{t("jobs.onlyFirstItems")}</p>}</details><div className="job-actions">{job.canCancel && <button type="button" className="text-action danger-action" disabled={busy} onClick={() => onChange(job.jobId, "cancel")}>{t("jobs.cancel")}</button>}{job.canResume && <button type="button" className="text-action" disabled={busy} onClick={() => onChange(job.jobId, "resume")}>{t("jobs.resume")}</button>}{job.canRetry && <button type="button" className="text-action" disabled={busy} onClick={() => onChange(job.jobId, "retry")}>{t("jobs.retry")}</button>}{["COMPLETE", "SUCCEEDED", "COMPLETED"].includes(job.state) && <><a className="secondary-action" href="#/datasets">{t("jobs.openDatasets")}</a><a className="primary-action" href="#/studio">{t("jobs.openStudio")}</a></>}</div></article>)}</div>}
    </section>
  );
}

function JobRow({ job }: { job: JobDetail }) {
  const { t, language } = useI18n();
  const labels: Record<string, TranslationKey> = {
    QUEUED: "jobs.queued",
    RUNNING: "jobs.running",
    CANCELLING: "jobs.stopping",
    CANCELLED: "jobs.cancelled",
    FAILED: "jobs.failed",
    COMPLETE: "jobs.completed",
    SUCCEEDED: "jobs.completed",
    COMPLETED: "jobs.completed",
    PARTIAL: "jobs.attention",
  };
  return <div className="job-row"><span className={`job-state state-${job.state.toLowerCase()}`}>{t(labels[job.state] ?? "jobs.statusUnavailable")}</span><div className="job-summary"><strong>{t(job.expectedTaskCount === 1 ? "jobs.oneStep" : "jobs.manySteps", { count: job.expectedTaskCount })}</strong><span>{job.updatedAt ? t("jobs.updated", { date: new Date(job.updatedAt).toLocaleString(language === "vi" ? "vi-VN" : "en-US") }) : t("jobs.reportedByDataForge")}</span><details><summary>{t("import.technicalDetails")}</summary><dl><dt>{t("jobs.jobId")}</dt><dd><code>{job.jobId}</code></dd><dt>{t("jobs.backendState")}</dt><dd><code>{job.state}</code></dd><dt>{t("jobs.expectedWorkItems")}</dt><dd>{job.expectedTaskCount}</dd></dl></details></div></div>;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function WorkflowCard({ number, title, body, icon, href }: { number: string; title: string; body: string; icon: string; href: string }) {
  return (
    <a className="workflow-card" href={href}>
      <span className="workflow-icon"><Icon name={icon} size={19} /></span>
      <span className="workflow-number">{number}</span>
      <strong>{title}</strong><span className="workflow-body">{body}</span>
      <span className="workflow-arrow" aria-hidden="true"><Icon name="chevron" size={17} /></span>
    </a>
  );
}

function EmptyPage({ route }: { route: Route }) {
  const { t } = useI18n();
  const keys = routeKeys[route.id];
  return (
    <section className="empty-surface" aria-labelledby="empty-title">
      <div className="empty-icon"><Icon name={route.icon} size={22} /></div>
      <div className="empty-eyebrow">{t("common.emptyEyebrow")}</div>
      <h2 id="empty-title">{t(keys.emptyTitle)}</h2>
      <p>{t(keys.emptyBody)}</p>
      <div className="empty-divider" />
      <div className="empty-footnote"><span className="mini-status" /> {t("common.nothingImported")}</div>
    </section>
  );
}

function SettingsPage({ theme, setTheme, language, setLanguage }: { theme: Theme; setTheme: (value: Theme) => void; language: "en" | "vi"; setLanguage: (value: "en" | "vi") => void }) {
  const { t } = useI18n();
  const choices: { id: Theme; label: TranslationKey; detail: TranslationKey }[] = [
    { id: "system", label: "settings.system", detail: "settings.followSystem" },
    { id: "light", label: "settings.light", detail: "settings.bright" },
    { id: "dark", label: "settings.dark", detail: "settings.lowLight" },
  ];

  return (
    <section className="settings-surface" aria-label={t("settings.title")}>
      <article className="settings-card" aria-labelledby="appearance-title">
        <div className="settings-section-heading"><div><div className="eyebrow">{t("settings.display")}</div><h2 id="appearance-title">{t("settings.appearance")}</h2></div><span className="settings-ui-only">{t("settings.thisDevice")}</span></div>
        <p className="settings-intro">{t("settings.appearanceHelp")}</p>
        <div className="theme-options" role="group" aria-label={t("settings.appearanceTheme")}>
          {choices.map((choice) => (
            <button key={choice.id} className={`theme-choice${theme === choice.id ? " selected" : ""}`} type="button" aria-pressed={theme === choice.id} onClick={() => setTheme(choice.id)}>
              <span className={`theme-preview ${choice.id}`} aria-hidden="true"><span /><span /><span /></span>
              <span className="theme-choice-copy"><strong>{t(choice.label)}</strong><span>{t(choice.detail)}</span></span>
              <span className="theme-check" aria-hidden="true">{theme === choice.id ? "✓" : ""}</span>
            </button>
          ))}
        </div>
      </article>
      <article className="settings-card settings-language-card" aria-labelledby="language-title">
        <div className="settings-section-heading"><div><div className="eyebrow">{t("settings.language")}</div><h2 id="language-title">{t("settings.applicationLanguage")}</h2></div><span className="settings-ui-only">{t("settings.thisDevice")}</span></div>
        <p className="settings-intro">{t("settings.languageHelp")}</p>
        <div className="language-options" role="group" aria-label={t("settings.applicationLanguage")}>
          {(["en", "vi"] as const).map((choice) => (
            <button key={choice} className={`language-choice${language === choice ? " selected" : ""}`} type="button" aria-pressed={language === choice} onClick={() => setLanguage(choice)}>
              <strong>{choice === "en" ? "English" : "Tiếng Việt"}</strong>
              <span>{t(choice === "en" ? "language.english" : "language.vietnamese")}</span>
              <span className="theme-check" aria-hidden="true">{language === choice ? "✓" : ""}</span>
            </button>
          ))}
        </div>
      </article>
      <PluginManagerSection />
      <div className="settings-note"><span className="settings-note-mark">i</span><span>{t("settings.themeSaved")}</span></div>
    </section>
  );
}

function PluginManagerSection() {
  const { t } = useI18n();
  const [manager, setManager] = useState<PluginManagerResult | null>(null);
  const [repositoryUrl, setRepositoryUrl] = useState("");
  const [inspection, setInspection] = useState<PluginInspection | null>(null);
  const [installConfirmed, setInstallConfirmed] = useState(false);
  const [installOperationId, setInstallOperationId] = useState<string | null>(null);
  const [installState, setInstallState] = useState("PREPARING");
  const [capabilityWarning, setCapabilityWarning] = useState<"documents" | "asr" | null>(null);
  const [capabilityInstallConfirmed, setCapabilityInstallConfirmed] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [technicalDetail, setTechnicalDetail] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [developerWarning, setDeveloperWarning] = useState(false);
  const [developerConfirmed, setDeveloperConfirmed] = useState(false);
  const [trustingPlugin, setTrustingPlugin] = useState<string | null>(null);
  const [trustConfirmed, setTrustConfirmed] = useState(false);
  const [removingPlugin, setRemovingPlugin] = useState<string | null>(null);
  const [removeConfirmed, setRemoveConfirmed] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setManager(await desktopIpc.listPlugins());
      setMessage(null);
      setTechnicalDetail(null);
    } catch {
      setMessage(t("plugins.loadFailed"));
    }
  }, [t]);

  useEffect(() => { void refresh(); }, [refresh]);

  useEffect(() => {
    if (!installOperationId) return;
    let stopped = false;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const operation = await desktopIpc.pluginInstallStatus(installOperationId);
        if (stopped) return;
        setInstallState(operation.state);
        if (operation.state === "READY" || operation.state === "FAILED") {
          setInstallOperationId(null);
          await refresh();
          setMessage(operation.state === "READY"
            ? operation.capability
              ? t("plugins.capabilityInstallDone", { capability: t(`plugins.${operation.capability}` as TranslationKey) })
              : t("plugins.installedBlocked")
            : t("plugins.installFailed", { code: operation.error_code ?? "DF910" }));
          setTechnicalDetail(operation.state === "FAILED" ? operation.technical_detail ?? null : null);
        } else {
          timer = window.setTimeout(poll, 500);
        }
      } catch {
        if (stopped) return;
        setInstallOperationId(null);
        setMessage(t("plugins.actionFailed"));
      }
    };
    void poll();
    return () => { stopped = true; if (timer !== undefined) window.clearTimeout(timer); };
  }, [installOperationId, refresh, t]);

  const run = async (action: () => Promise<unknown>, success: string) => {
    setBusy(true);
    setMessage(null);
    try {
      await action();
      await refresh();
      setMessage(success);
    } catch {
      setMessage(t("plugins.actionFailed"));
    } finally {
      setBusy(false);
    }
  };

  const runE4Diagnostic = async (pluginId: string) => {
    setBusy(true);
    setMessage(null);
    setTechnicalDetail(null);
    try {
      const result = await desktopIpc.invokePlugin(pluginId, { text: "hello" });
      setMessage(t("plugins.e4DiagnosticResult", { result: JSON.stringify(result) }));
    } catch (reason) {
      setMessage(reason instanceof DesktopIpcError
        ? `${t("common.error.operation")} (${reason.diagnostic.code})`
        : t("common.error.operation"));
    } finally {
      setBusy(false);
    }
  };

  const inspect = async () => {
    setBusy(true);
    setMessage(null);
    setInspection(null);
    setInstallConfirmed(false);
    try {
      const result = await desktopIpc.inspectPluginRepository(repositoryUrl.trim());
      setInspection(result);
      setMessage(result.status === "ADAPTER_REQUIRED" ? t("plugins.adapterRequired") : null);
    } catch {
      setMessage(t("plugins.inspectFailed"));
    } finally {
      setBusy(false);
    }
  };

  const plugins = manager?.plugins ?? [];
  const e4Fixture = manager?.developer_mode
    ? plugins.find((plugin) => plugin.id === "dataforge-e4-fixture"
      && plugin.repository_url === "https://github.com/rikkurea-boop/dataforge-plugin-fixture-e4"
      && plugin.revision === "26034880e4d2359e0c2406ef40754f4ca28e82c4"
      && plugin.trusted_revision === plugin.revision
      && plugin.runtime_type === "python"
      && plugin.capabilities.includes("transform"))
    : undefined;
  const capabilities = [
    { id: "documents" as const, title: t("plugins.documents"), detail: t("plugins.documentsDetail"), statusId: "documents" },
    { id: "media" as const, title: t("plugins.media"), detail: t("plugins.mediaDetail"), statusId: "media" },
    { id: "asr" as const, title: t("plugins.asr"), detail: t("plugins.asrDetail"), statusId: "asr" },
  ];

  return (
    <article className="settings-card plugin-manager-card" aria-labelledby="plugins-title">
      <div className="settings-section-heading">
        <div><div className="eyebrow">{t("plugins.eyebrow")}</div><h2 id="plugins-title">{t("plugins.title")}</h2></div>
        <button className="secondary-action" type="button" onClick={() => void refresh()} disabled={busy || Boolean(installOperationId)}>{t("plugins.refresh")}</button>
      </div>
      <p className="settings-intro">{t("plugins.intro")}</p>
      {message && <p className="plugin-message" role="status">{message}</p>}
      {technicalDetail && <details className="plugin-technical-details">
        <summary>{t("plugins.technicalDetails")}</summary>
        <pre>{technicalDetail}</pre>
      </details>}
      {installOperationId && <div className="plugin-install-progress" role="status" aria-live="polite">
        <strong>{t(`plugins.phase.${installState.toLowerCase()}` as TranslationKey)}</strong>
        <ol>{(["preparing", "downloading", "installing", "verifying"] as const).map((phase) => <li key={phase} className={phase === installState.toLowerCase() ? "current" : ""}>{t(`plugins.phase.${phase}` as TranslationKey)}</li>)}</ol>
      </div>}

      <section className="plugin-section" aria-labelledby="installed-plugins-title">
        <h3 id="installed-plugins-title">{t("plugins.installed")}</h3>
        {manager === null ? <p>{t("plugins.loading")}</p> : plugins.length === 0 ? <p>{t("plugins.none")}</p> : (
          <div className="plugin-list">
            {plugins.map((plugin) => <PluginCard
              key={plugin.id}
              plugin={plugin}
              developerMode={manager.developer_mode}
              busy={busy}
              trusting={trustingPlugin === plugin.id}
              trustConfirmed={trustConfirmed}
              removing={removingPlugin === plugin.id}
              removeConfirmed={removeConfirmed}
              onTrust={() => { setTrustingPlugin(plugin.id); setTrustConfirmed(false); }}
              onTrustCancel={() => setTrustingPlugin(null)}
              onTrustConfirm={() => void run(async () => {
                if (!plugin.repository_url) throw new Error("missing repository identity");
                return desktopIpc.trustPluginRevision(plugin.id, plugin.repository_url, plugin.revision);
              }, t("plugins.trusted")).then(() => setTrustingPlugin(null))}
              onTrustCheck={setTrustConfirmed}
              onToggle={() => void run(() => desktopIpc.setPluginEnabled(plugin.id, !plugin.enabled), plugin.enabled ? t("plugins.disabled") : t("plugins.enabled"))}
              onRemove={() => { setRemovingPlugin(plugin.id); setRemoveConfirmed(false); }}
              onRemoveCancel={() => setRemovingPlugin(null)}
              onRemoveConfirm={() => void run(() => desktopIpc.removePlugin(plugin.id), t("plugins.removed")).then(() => setRemovingPlugin(null))}
              onRemoveCheck={setRemoveConfirmed}
              t={t}
            />)}
          </div>
        )}
        {e4Fixture && <button className="secondary-action" type="button" disabled={busy} onClick={() => void runE4Diagnostic(e4Fixture.id)}>{t("plugins.e4Diagnostic")}</button>}
      </section>

      <section className="plugin-section" aria-labelledby="capabilities-title">
        <h3 id="capabilities-title">{t("plugins.availableCapabilities")}</h3>
        <div className="plugin-capability-list">
          {capabilities.map((capability) => {
            const status = manager?.capabilities.find((item) => item.id === capability.statusId);
            return <div className="plugin-capability" key={capability.id}>
              <div><strong>{capability.title}</strong><p>{capability.detail}</p></div>
              <div className="plugin-capability-actions">
                <span className={`plugin-state-badge${status?.state === "READY" ? " is-ready" : ""}`}>{t(`plugins.capabilityState.${(status?.state ?? "NOT_INSTALLED").toLowerCase()}` as TranslationKey)}</span>
                {capability.id === "documents" && status?.state === "NOT_INSTALLED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => { setCapabilityWarning("documents"); setCapabilityInstallConfirmed(false); }}>{t("plugins.installDocuments")}</button>}
                {capability.id === "documents" && status?.state === "ASSETS_REQUIRED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => void desktopIpc.selectCapabilityPath("docling_artifacts").then(() => refresh()).catch(() => setMessage(t("plugins.assetSetupFailed")))}>{t("plugins.chooseDocumentAssets")}</button>}
                {capability.id === "media" && status?.state === "RUNTIME_REQUIRED" && <span className="plugin-inline-help">{t("plugins.ffmpegRequired")}</span>}
                {capability.id === "asr" && status?.state === "RUNTIME_REQUIRED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => { setCapabilityWarning("asr"); setCapabilityInstallConfirmed(false); }}>{t("plugins.installAsr")}</button>}
                {capability.id === "asr" && status?.state === "MODEL_REQUIRED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => void desktopIpc.selectCapabilityPath("asr_model").then(() => refresh()).catch(() => setMessage(t("plugins.assetSetupFailed")))}>{t("plugins.chooseAsrModel")}</button>}
              </div>
            </div>;
          })}
        </div>
        {capabilityWarning && <div className="plugin-warning" role="group" aria-label={t("plugins.capabilityInstallWarningTitle")}>
          <strong>{t("plugins.capabilityInstallWarningTitle")}</strong>
          <p>{t(capabilityWarning === "documents" ? "plugins.documentInstallNotice" : "plugins.asrInstallNotice")}</p>
          <label className="plugin-confirm"><input type="checkbox" checked={capabilityInstallConfirmed} onChange={(event) => setCapabilityInstallConfirmed(event.target.checked)} />{t("plugins.capabilityInstallConfirm")}</label>
          <button className="primary-action" type="button" disabled={busy || Boolean(installOperationId) || !capabilityInstallConfirmed} onClick={() => {
            const capability = capabilityWarning;
            setBusy(true);
            void desktopIpc.installCapability(capability, true).then((operation) => {
              setTechnicalDetail(null);
              setInstallOperationId(operation.install_id);
              setInstallState(operation.state);
              setCapabilityWarning(null);
              setCapabilityInstallConfirmed(false);
            }).catch(() => setMessage(t("plugins.actionFailed"))).finally(() => setBusy(false));
          }}>{t("plugins.installConfirmed")}</button>
          <button className="secondary-action" type="button" onClick={() => setCapabilityWarning(null)}>{t("plugins.cancel")}</button>
        </div>}
      </section>

      <section className="plugin-section" aria-labelledby="repository-title">
        <h3 id="repository-title">{t("plugins.installFromRepository")}</h3>
        <label className="plugin-field-label" htmlFor="plugin-repository-url">{t("plugins.repositoryUrl")}</label>
        <div className="plugin-repository-form">
          <input id="plugin-repository-url" type="url" value={repositoryUrl} onChange={(event) => { setRepositoryUrl(event.target.value); setInspection(null); }} placeholder="https://github.com/owner/plugin" autoComplete="url" />
          <button className="secondary-action" type="button" onClick={() => void inspect()} disabled={busy || Boolean(installOperationId) || !repositoryUrl.trim()}>{busy ? t("plugins.working") : t("plugins.inspect")}</button>
        </div>
        {inspection?.status === "READY_TO_REVIEW" && inspection.manifest && (
          <div className="plugin-review" aria-label={t("plugins.reviewSummary")}>
            <strong>{inspection.manifest.name} · {inspection.manifest.plugin_id}</strong>
            <span>{t("plugins.exactRevision")}: <code>{inspection.revision}</code></span>
            <span>{t("plugins.versionApi", { version: inspection.manifest.version, api: inspection.manifest.plugin_api })}</span>
            <span>{t("plugins.runtimeType")}: {inspection.manifest.runtime_type}</span>
            <span>{t("plugins.requestedPermissions")}: {inspection.manifest.permissions.join(", ") || t("plugins.noneDeclared")}</span>
            <span>{t("plugins.dependencies")}: {inspection.manifest.dependencies.join(", ") || t("plugins.noneDeclared")}</span>
            <span>{t("plugins.permissionDiff", {
              added: inspection.permission_diff?.added.join(", ") || t("plugins.none"),
              removed: inspection.permission_diff?.removed.join(", ") || t("plugins.none"),
            })}</span>
            <span>{t("plugins.codeHashes")}: <code>{inspection.manifest_sha256}</code> · <code>{inspection.tree_sha256}</code></span>
            <p>{t("plugins.repositoryInstallDetails")}</p>
            {inspection.existing_plugin ? <p>{t("plugins.updateReviewOnly")}</p> : <>
              <label className="plugin-confirm"><input type="checkbox" checked={installConfirmed} onChange={(event) => setInstallConfirmed(event.target.checked)} />{t("plugins.confirmInstall")}</label>
              <button className="primary-action" type="button" disabled={busy || Boolean(installOperationId) || !installConfirmed} onClick={() => {
                setBusy(true);
                void desktopIpc.installPluginRepository(inspection).then((operation) => {
                  setInstallOperationId(operation.install_id);
                  setInstallState(operation.state);
                  setInstallConfirmed(false);
                  setMessage(null);
                }).catch(() => setMessage(t("plugins.actionFailed"))).finally(() => setBusy(false));
              }}>{t("plugins.installPinned")}</button>
            </>}
          </div>
        )}
      </section>

      <section className="plugin-section plugin-advanced" aria-labelledby="developer-mode-title">
        <h3 id="developer-mode-title">{t("plugins.advanced")}</h3>
        <div className="plugin-developer-mode">
          <div><strong>{t("plugins.developerMode")}</strong><p>{t("plugins.developerModeHelp")}</p></div>
          <span className={manager?.developer_mode ? "plugin-warning-badge" : "plugin-state-badge"}>{manager?.developer_mode ? t("plugins.on") : t("plugins.off")}</span>
        </div>
        {manager?.developer_mode && <p className="plugin-warning" role="alert">{t("plugins.persistentWarning")}</p>}
        {developerWarning ? <div className="plugin-warning" role="group" aria-label={t("plugins.developerWarningTitle")}>
          <strong>{t("plugins.developerWarningTitle")}</strong>
          <p>{t("plugins.developerWarningBody")}</p>
          <label className="plugin-confirm"><input type="checkbox" checked={developerConfirmed} onChange={(event) => setDeveloperConfirmed(event.target.checked)} />{t("plugins.developerWarningConfirm")}</label>
          <button className="primary-action" type="button" disabled={busy || !developerConfirmed} onClick={() => void run(() => desktopIpc.setDeveloperMode(true), t("plugins.developerModeEnabled"))}>{t("plugins.enableDeveloperMode")}</button>
          <button className="secondary-action" type="button" onClick={() => setDeveloperWarning(false)}>{t("plugins.cancel")}</button>
        </div> : <button className="secondary-action" type="button" disabled={busy || manager === null} onClick={() => manager?.developer_mode ? void run(() => desktopIpc.setDeveloperMode(false), t("plugins.developerModeDisabled")) : (setDeveloperWarning(true), setDeveloperConfirmed(false))}>{manager?.developer_mode ? t("plugins.turnOffDeveloperMode") : t("plugins.turnOnDeveloperMode")}</button>}
      </section>
    </article>
  );
}

function PluginCard({ plugin, developerMode, busy, trusting, trustConfirmed, removing, removeConfirmed, onTrust, onTrustCancel, onTrustConfirm, onTrustCheck, onToggle, onRemove, onRemoveCancel, onRemoveConfirm, onRemoveCheck, t }: {
  plugin: PluginView; developerMode: boolean; busy: boolean; trusting: boolean; trustConfirmed: boolean; removing: boolean; removeConfirmed: boolean;
  onTrust: () => void; onTrustCancel: () => void; onTrustConfirm: () => void; onTrustCheck: (value: boolean) => void;
  onToggle: () => void; onRemove: () => void; onRemoveCancel: () => void; onRemoveConfirm: () => void; onRemoveCheck: (value: boolean) => void;
  t: ReturnType<typeof useI18n>["t"];
}) {
  const verified = plugin.trust_class === "DATAFORGE_VERIFIED";
  const trustedExactRevision = developerMode && plugin.trusted_revision === plugin.revision;
  return <article className="plugin-card" aria-label={`${plugin.name} · ${plugin.id}`}>
    <div className="plugin-card-heading"><div><h4>{plugin.name}</h4><code>{plugin.id}</code></div><span className="plugin-state-badge">{t(`plugins.trust.${plugin.trust_class}` as TranslationKey)}</span></div>
    <div className="plugin-facts">
      <span>{t("plugins.version")}: {plugin.version}</span><span>{t("plugins.revision")}: <code>{plugin.revision}</code></span>
      <span>{t("plugins.source")}: {plugin.source}{plugin.repository_url ? ` · ${plugin.repository_url}` : ""}</span>
      <span>{t("plugins.runtimeType")}: {plugin.runtime_type}</span><span>{t("plugins.state")}: {plugin.state}</span>
      <span>{t("plugins.health")}: {plugin.health}</span><span>{t("plugins.enabledState")}: {plugin.enabled ? t("plugins.on") : t("plugins.off")}</span>
      <span>{t("plugins.capabilities")}: {plugin.capabilities.join(", ") || t("plugins.none")}</span>
      <span>{t("plugins.declaredPermissions")}: {plugin.permissions.join(", ") || t("plugins.noneDeclared")}</span>
    </div>
    <p className="plugin-boundary-note">{t(plugin.permission_semantics === "DECLARED_NOT_OS_ENFORCED" ? "plugins.permissionsInformative" : "plugins.permissionsMediated")} {t("plugins.processNotSandboxed")}</p>
    {!verified && plugin.trust_class === "COMMUNITY" && <p className="plugin-boundary-note">{t("plugins.communityNotAudited")}</p>}
    <div className="plugin-actions">
      {plugin.state === "BLOCKED_BY_TRUST" && developerMode && <button className="primary-action" type="button" disabled={busy} onClick={onTrust}>{t("plugins.reviewTrust")}</button>}
      {plugin.state === "DISABLED" && (verified || trustedExactRevision) && <button className="secondary-action" type="button" disabled={busy} onClick={onToggle}>{t("plugins.enable")}</button>}
      {plugin.enabled && <button className="secondary-action" type="button" disabled={busy} onClick={onToggle}>{t("plugins.disable")}</button>}
      {!verified && <button className="secondary-action" type="button" disabled={busy} onClick={onRemove}>{t("plugins.removeRuntime")}</button>}
    </div>
    {trusting && <div className="plugin-warning" role="group" aria-label={t("plugins.trustWarningTitle")}>
      <strong>{t("plugins.trustWarningTitle")}</strong><p>{t("plugins.trustWarningBody", { revision: plugin.revision })}</p>
      <label className="plugin-confirm"><input type="checkbox" checked={trustConfirmed} onChange={(event) => onTrustCheck(event.target.checked)} />{t("plugins.trustWarningConfirm")}</label>
      <button className="primary-action" type="button" disabled={busy || !trustConfirmed || !plugin.repository_url} onClick={onTrustConfirm}>{t("plugins.trustRevision")}</button>
      <button className="secondary-action" type="button" onClick={onTrustCancel}>{t("plugins.cancel")}</button>
    </div>}
    {removing && <div className="plugin-warning" role="group" aria-label={t("plugins.removeWarningTitle")}>
      <strong>{t("plugins.removeWarningTitle")}</strong><p>{t("plugins.removeWarningBody")}</p>
      <label className="plugin-confirm"><input type="checkbox" checked={removeConfirmed} onChange={(event) => onRemoveCheck(event.target.checked)} />{t("plugins.removeWarningConfirm")}</label>
      <button className="primary-action" type="button" disabled={busy || !removeConfirmed} onClick={onRemoveConfirm}>{t("plugins.removeRuntime")}</button>
      <button className="secondary-action" type="button" onClick={onRemoveCancel}>{t("plugins.cancel")}</button>
    </div>}
  </article>;
}

function App() {
  return <LanguageProvider><AppShell /></LanguageProvider>;
}

export { App, routes, themeKey };
export default App;
