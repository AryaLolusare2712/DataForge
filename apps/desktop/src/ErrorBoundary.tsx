import { Component, Fragment } from "react";
import type { ErrorInfo, ReactNode } from "react";
import { languageKey, translationCatalogs, useI18n } from "./i18n";
import { appendOutput } from "./workbenchBus";
import { redactSensitiveText } from "./cliRedaction";

export type ErrorBoundaryScope = "app" | "pane" | "split";

export interface ErrorBoundaryProps {
  scope: ErrorBoundaryScope;
  resetKey?: string;
  title: string;
  body: string;
  reloadLabel: string;
  homeLabel?: string;
  copyLabel: string;
  copiedLabel: string;
  detailsLabel: string;
  onReturnHome?: () => void;
  onError?: (error: Error, info: ErrorInfo) => void;
  children: ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
  componentStack: string;
  copied: boolean;
  retryNonce: number;
}

const MAX_ERROR_DETAILS_CHARS = 1200;

/** Redact OS user home directories and truncate long traces before rendering in UI/clipboard. */
export function sanitizeErrorText(input: string): string {
  const redacted = redactSensitiveText(input)
    .replace(/\/Users\/[^/\s:)"']+/g, "/<local>")
    .replace(/\/home\/[^/\s:)"']+/g, "/<local>")
    .replace(/[A-Za-z]:\\Users\\[^\\\s:)"']+/g, "<local>");
  if (redacted.length <= MAX_ERROR_DETAILS_CHARS) {
    return redacted;
  }
  return `${redacted.slice(0, MAX_ERROR_DETAILS_CHARS)}…`;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = {
    error: null,
    componentStack: "",
    copied: false,
    retryNonce: 0,
  };

  static getDerivedStateFromError(error: Error): Partial<ErrorBoundaryState> {
    return { error, copied: false };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    const cleanMsg = sanitizeErrorText(error.message || error.name || "Render error");
    const cleanStack = sanitizeErrorText(info.componentStack ?? "");
    this.setState({ componentStack: cleanStack });
    appendOutput({
      level: "error",
      source: "ui",
      message: `${this.props.scope}: ${cleanMsg}`,
    });
    this.props.onError?.(error, info);
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (this.state.error && prevProps.resetKey !== this.props.resetKey) {
      this.setState({
        error: null,
        componentStack: "",
        copied: false,
      });
    }
  }

  private handleReload = () => {
    this.setState((prev) => ({
      error: null,
      componentStack: "",
      copied: false,
      retryNonce: prev.retryNonce + 1,
    }));
  };

  private handleReturnHome = () => {
    this.setState(
      {
        error: null,
        componentStack: "",
        copied: false,
      },
      () => {
        this.props.onReturnHome?.();
      },
    );
  };

  private handleCopy = async () => {
    const details = this.formattedDetails();
    try {
      if (!navigator.clipboard?.writeText) return;
      await navigator.clipboard.writeText(details);
      this.setState({ copied: true });
    } catch {
      // Clipboard access is optional inside constrained webviews/tests.
    }
  };

  private formattedDetails(): string {
    const { error, componentStack } = this.state;
    const message = error ? sanitizeErrorText(`${error.name}: ${error.message}`) : "Unknown UI error";
    return componentStack ? `${message}\n${componentStack.trim()}` : message;
  }

  render() {
    if (!this.state.error) {
      return <Fragment key={this.state.retryNonce}>{this.props.children}</Fragment>;
    }
    const { scope, homeLabel, onReturnHome } = this.props;
    let { title, body, reloadLabel, copyLabel, copiedLabel, detailsLabel } = this.props;
    if (scope === "app") {
      const catalog = currentAppCatalog();
      title = catalog["resilience.appErrorTitle"];
      body = catalog["resilience.paneErrorBody"];
      reloadLabel = catalog["resilience.reloadApp"];
      copyLabel = catalog["resilience.copyDetails"];
      copiedLabel = catalog["resilience.copiedDetails"];
      detailsLabel = catalog["resilience.technicalDetails"];
    }
    return (
      <section
        className={`error-boundary-card error-boundary-card-${scope}`}
        role="alert"
        data-testid={`error-boundary-${scope}`}
      >
        <h2>{title}</h2>
        <p className="error-boundary-body">{body}</p>
        <div className="error-boundary-actions">
          <button type="button" className="primary-action" onClick={this.handleReload}>
            {reloadLabel}
          </button>
          {onReturnHome && homeLabel && (
            <button type="button" className="secondary-action" onClick={this.handleReturnHome}>
              {homeLabel}
            </button>
          )}
          <button type="button" className="secondary-action" onClick={this.handleCopy}>
            {this.state.copied ? copiedLabel : copyLabel}
          </button>
        </div>
        <details className="error-boundary-details">
          <summary>{detailsLabel}</summary>
          <pre className="error-boundary-pre">{this.formattedDetails()}</pre>
        </details>
      </section>
    );
  }
}

export function PaneErrorBoundary({
  scope,
  resetKey,
  onReturnHome,
  children,
}: {
  scope: "pane" | "split";
  resetKey: string;
  onReturnHome?: () => void;
  children: ReactNode;
}) {
  const { t } = useI18n();
  return (
    <ErrorBoundary
      scope={scope}
      resetKey={resetKey}
      title={t("resilience.paneErrorTitle")}
      body={t("resilience.paneErrorBody")}
      reloadLabel={t("resilience.reloadPane")}
      homeLabel={onReturnHome ? t("resilience.returnHome") : undefined}
      copyLabel={t("resilience.copyDetails")}
      copiedLabel={t("resilience.copiedDetails")}
      detailsLabel={t("resilience.technicalDetails")}
      onReturnHome={onReturnHome}
    >
      {children}
    </ErrorBoundary>
  );
}

function currentAppCatalog() {
  let lang: "en" | "vi" = "en";
  try {
    if (typeof window !== "undefined" && window.localStorage?.getItem(languageKey) === "vi") {
      lang = "vi";
    }
  } catch {
    lang = "en";
  }
  return translationCatalogs()[lang];
}

/** Standalone shell boundary placed above LanguageProvider to prevent full-window white screens. */
export function AppErrorBoundary({ children }: { children: ReactNode }) {
  const catalog = currentAppCatalog();
  return (
    <ErrorBoundary
      scope="app"
      title={catalog["resilience.appErrorTitle"]}
      body={catalog["resilience.paneErrorBody"]}
      reloadLabel={catalog["resilience.reloadApp"]}
      copyLabel={catalog["resilience.copyDetails"]}
      copiedLabel={catalog["resilience.copiedDetails"]}
      detailsLabel={catalog["resilience.technicalDetails"]}
    >
      {children}
    </ErrorBoundary>
  );
}
