import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { redactSensitiveText } from "./cliRedaction";
import { AppErrorBoundary } from "./ErrorBoundary";
import "./styles.css";

function logSanitizedError(error: unknown) {
  const message = error instanceof Error ? `${error.name}: ${error.message}` : String(error ?? "");
  console.error(redactSensitiveText(message));
}

ReactDOM.createRoot(document.getElementById("root")!, {
  onCaughtError: logSanitizedError,
  onUncaughtError: logSanitizedError,
  onRecoverableError: logSanitizedError,
}).render(
  <React.StrictMode>
    <AppErrorBoundary>
      <App />
    </AppErrorBoundary>
  </React.StrictMode>,
);
