import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BottomPanel, CommandPalette } from "./WorkbenchOverlays";
import type { CliCommandRunResult } from "./desktopIpc";
import { getCliFeed, resetWorkbenchBus } from "./workbenchBus";

const secret = "terminal-secret-sentinel";
const cases = [
  { name: "OAuth fragment", mode: "single", command: `src url-inspect 'https://example.org/callback#access_token=${secret}'` },
  { name: "private key block", mode: "single", command: String.raw`rpc plugin.invoke '{"text":"-----BEGIN OPENSSH PRIVATE KEY-----\n${secret}\n-----END OPENSSH PRIVATE KEY-----"}'` },
  { name: "unlabelled HF token", mode: "single", command: `rpc plugin.invoke '{"text":"hf_${"a".repeat(32)}"}'` },
  ...[
    `https://alice:${secret}@example.org/file`,
    `https://example.org/file?access_token=${secret}`,
    `https://example.org/file?token=${secret}`,
    `https://example.org/file?key=${secret}`,
    `https://example.org/file?sig=${secret}`,
    `https://example.org/file?X-Amz-Signature=${secret}`,
    `https://example.org/file?%61ccess_token=${secret}`,
    `https://example.org/file?X-Amz-Security-Token=${secret}`,
    `https://example.org:invalid-port/file?%61ccess_token=${secret}`,
    `https://alice:${secret}@example.org:invalid-port/file`,
  ].map((url) => ({ name: url, mode: "single" as const, command: `src url-inspect '${url}'` })),
  { name: "secret RPC", mode: "single", command: `rpc secrets.set '{"slot":"ssh_key:test","value":"${secret}"}'` },
  { name: "nested sensitive fields", mode: "single", command: `rpc plugin.invoke '{"payload":{"headers":{"Authorization":"Bearer ${secret}"}}}'` },
  { name: "malformed payload", mode: "single", command: `rpc studio.colab.configure '{"client_secret":"${secret}` },
  { name: "escaped shell JSON", mode: "single", command: `rpc studio.hf.auth "{\\"token\\":\\"${secret}\\"}"` },
  { name: "inline batch", mode: "single", command: `batch '[{"method":"secrets.set","payload":{"slot":"hf","value":"${secret}"}}]'` },
  { name: "JSON batch", mode: "batch", command: JSON.stringify([
    { method: "studio.overview", payload: {} },
    { method: "plugin.invoke", payload: { credentials: { access_token: secret } } },
  ]) },
  { name: "NDJSON batch", mode: "batch", command: `{"method":"studio.overview"}\n{"method":"secrets.set","payload":{"value":"${secret}"}}` },
  { name: "command batch", mode: "batch", command: `st\nrpc secrets.set '{"slot":"ssh_key:test","value":"${secret}"}'` },
] as const;

function result(command: string, mode: "single" | "batch", ok = true, output = "done"): CliCommandRunResult {
  return { command, mode, ok, output, method: mode === "batch" ? "live.batch" : "rpc", exitCode: ok ? 0 : 1, durationMs: 1, data: null };
}

describe("embedded terminal secret retention", () => {
  beforeEach(() => resetWorkbenchBus());
  afterEach(() => cleanup());

  for (const outcome of ["success", "failure", "exception"] as const) {
    it.each(cases)(`protects $name on ${outcome} without changing execution`, async ({ command, mode }) => {
      const runner = vi.fn(async (text: string, runMode: "single" | "batch") => {
        if (text === "st") return result(text, runMode);
        // Backends can echo credentials without a field name, even in an error.
        if (outcome === "exception") throw new Error(`Rejected ${secret}: ${text}`);
        return result(text, runMode, outcome === "success", `Echo: ${secret}\n${text}`);
      });
      render(<BottomPanel
        open activeTab="terminal" jobs={[]} workspaceReady
        onSelectTab={vi.fn()} onClose={vi.fn()} onResizeStart={vi.fn()}
        onResetHeight={vi.fn()} onAdjustHeight={vi.fn()}
        onNavigate={vi.fn()} onChangeJob={vi.fn()} onRunCliCommand={runner}
      />);

      const input = screen.getByRole("textbox", { name: "CLI Terminal" });
      fireEvent.change(input, { target: { value: "st" } });
      fireEvent.click(screen.getByRole("button", { name: "Run" }));
      await waitFor(() => expect(getCliFeed()).toHaveLength(1));

      if (mode === "batch") fireEvent.click(screen.getByRole("button", { name: "Batch" }));
      const editor = screen.getByRole("textbox", { name: mode === "batch" ? "Batch" : "CLI Terminal" });
      fireEvent.change(editor, { target: { value: command } });
      fireEvent.click(screen.getByRole("button", { name: "Run" }));
      await waitFor(() => expect(getCliFeed()).toHaveLength(2));

      expect(runner).toHaveBeenLastCalledWith(command, mode);
      expect(getCliFeed()[1]).toMatchObject({ command: "[REDACTED]", output: "[REDACTED]", ok: outcome === "success" });
      expect(JSON.stringify(getCliFeed())).not.toContain(secret);
      expect(screen.getByRole("log")).not.toHaveTextContent(secret);
      expect(editor).toHaveValue("");

      if (mode === "batch") fireEvent.click(screen.getByRole("button", { name: "Single" }));
      const recallInput = screen.getByRole("textbox", { name: "CLI Terminal" });
      fireEvent.keyDown(recallInput, { key: "ArrowUp" });
      expect(recallInput).toHaveValue("st");
      fireEvent.keyDown(recallInput, { key: "ArrowUp" });
      expect(recallInput).toHaveValue("st");
      fireEvent.keyDown(recallInput, { key: "ArrowDown" });
      expect(recallInput).toHaveValue("");
    });
  }
});


describe("Command Palette keyboard focus", () => {
  afterEach(cleanup);
  it("wraps Tab in both directions and restores the opener on close", async () => {
    const opener = document.createElement("button");
    document.body.append(opener);
    opener.focus();
    const commands = ["First", "Last"].map((label) => ({ id: label, label, group: "Test", run: vi.fn() }));
    const close = vi.fn();
    const { rerender } = render(<CommandPalette open onClose={close} commands={commands} />);
    const input = screen.getByRole("combobox");
    await waitFor(() => expect(input).toHaveFocus());
    fireEvent.keyDown(input, { key: "Tab", shiftKey: true });
    expect(screen.getByRole("option", { name: "Test Last" })).toHaveFocus();
    fireEvent.keyDown(document.activeElement!, { key: "Tab" });
    expect(input).toHaveFocus();
    fireEvent.keyDown(screen.getByRole("option", { name: "Test First" }), { key: "Escape" });
    expect(close).toHaveBeenCalledTimes(1);
    rerender(<CommandPalette open={false} onClose={close} commands={commands} />);
    expect(opener).toHaveFocus();
    opener.remove();
  });
});
