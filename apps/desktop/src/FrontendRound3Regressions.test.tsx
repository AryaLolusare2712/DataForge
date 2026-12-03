import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ModelStudioPage, EvalLabPage } from "./StudioPages";
import { ReviewPage } from "./DatasetReviewPages";
import { clearStudioDrafts, loadStudioDraft } from "./studioDrafts";
import { dispatchAgentSync, getOutputEntries, getToasts, resetWorkbenchBus } from "./workbenchBus";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

function deferred<T = unknown>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function overview(active = false) {
  return {
    pillars: {}, frozen_modules: [], base_models: [],
    colab: {
      connected: true, execution_mode: "colab_api", default_spec: "gpu_t4",
      client_id: "client", has_refresh_token: true, expires_at: null, scopes: [],
      active_runtime: { active, runtime_name: "runtime-1", idle_timeout_minutes: 0 },
    },
    datasets: [{ manifestArtifactId: "dataset", displayName: "Dataset", counts: { accepted: 1 } }],
    vectors: [], counts: { datasets: 1, pairs: 0, vectors: 0, runs: active ? 1 : 0 },
    runs: active ? [{
      run_id: "run-1", kind: "finetune", status: "running_training", base_model: "model",
      runtime_spec: "gpu_t4", execution_mode: "colab_api", config_summary: {}, artifacts: {}, events: [],
      created_at: "2026-12-03T00:00:00Z", updated_at: "2026-12-03T00:00:00Z",
    }] : [],
  };
}

function review(id: string) {
  return {
    reviewId: id, candidateId: `candidate-${id}`, qaResultId: `qa-${id}`,
    qaStatus: "SUSPICIOUS", mode: "source_only", sourcePreview: `Preview ${id}`,
    state: "OPEN", version: 1, updatedAt: "2026-12-03T00:00:00Z",
    candidate: { mode: "source_only", inputPreview: `Source ${id}`, editableInput: `Source ${id}`, editAvailable: true, targetPreview: null, targetIsNull: true, lineage: {} },
    qa: { status: "SUSPICIOUS", qaResultId: `qa-${id}`, policyId: "policy", findings: [] },
    decision: null, replacement: null, events: [], provenance: { candidateArtifactId: `candidate-${id}` },
  };
}

describe("Auditor 3 round 3 frontend regressions", () => {
  beforeEach(() => {
    resetWorkbenchBus();
    clearStudioDrafts();
    window.sessionStorage.clear();
    window.location.hash = "#/studio";
    invokeMock.mockReset();
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") return overview();
      if (command === "studio_colab_specs") return { specs: [] };
      if (command === "studio_pairs_list") return { pairs: [], traits: [], total: 0 };
      return {};
    });
  });
  afterEach(() => cleanup());

  it.each(["cancel", "disconnect", "configure", "success"])("confirms GPU shutdown only after every backend step succeeds: %s", async (outcome) => {
    const cancel = deferred();
    const disconnect = deferred();
    const configure = deferred();
    const baseMock = invokeMock.getMockImplementation()!;
    invokeMock.mockImplementation(async (command: string) => {
      if (command === "studio_overview") return overview(true);
      if (command === "studio_run_cancel") return cancel.promise;
      if (command === "studio_colab_disconnect") return disconnect.promise;
      if (command === "studio_colab_configure") return configure.promise;
      return baseMock(command);
    });
    render(<ModelStudioPage ready />);
    await screen.findByRole("option", { name: "Dataset (1)" });
    const toggle = screen.getByTestId("gpu-power-toggle");
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-pressed", "true");
    expect(toggle).toBeDisabled();
    expect(screen.queryByTestId("gpu-off-indicator")).not.toBeInTheDocument();
    fireEvent.click(toggle);
    expect(invokeMock.mock.calls.filter(([command]) => command === "studio_run_cancel")).toHaveLength(1);

    await act(async () => {
      if (outcome === "cancel") cancel.reject({ code: "DF099" });
      else cancel.resolve({ run: { run_id: "run-1", status: "cancelled" } });
    });
    if (outcome !== "cancel") {
      await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_colab_disconnect", { suppressErrors: false }));
      expect(toggle).toHaveAttribute("aria-pressed", "true");
      await act(async () => {
        if (outcome === "disconnect") disconnect.reject({ code: "DF099" });
        else disconnect.resolve({ disconnected: true, runtime_name: "runtime-1", colab_status: {} });
      });
    }
    if (outcome === "configure" || outcome === "success") {
      await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_colab_configure", expect.any(Object)));
      expect(toggle).toHaveAttribute("aria-pressed", "true");
      expect(toggle).toBeDisabled();
      await act(async () => {
        if (outcome === "configure") configure.reject({ code: "DF099" });
        else configure.resolve({ execution_mode: "notebook_fallback" });
      });
    }
    if (outcome === "success") {
      await screen.findByTestId("gpu-off-indicator");
      expect(screen.getByTestId("gpu-power-toggle")).toHaveAttribute("aria-pressed", "false");
      expect(getToasts().some((toast) => toast.title === "GPU turned off")).toBe(true);
      expect(loadStudioDraft("__default__").gpuPowerOn).toBe(false);
    } else {
      await screen.findByRole("alert");
      expect(toggle).toHaveAttribute("aria-pressed", "true");
      expect(toggle).not.toBeDisabled();
      expect(screen.queryByTestId("gpu-off-indicator")).not.toBeInTheDocument();
      expect(JSON.stringify([...getToasts(), ...getOutputEntries()])).not.toContain("GPU turned off");
      expect(loadStudioDraft("__default__").gpuPowerOn).toBe(true);
      if (outcome === "cancel") expect(invokeMock.mock.calls.some(([command]) => command === "studio_colab_disconnect")).toBe(false);
      if (outcome !== "configure") expect(invokeMock.mock.calls.some(([command]) => command === "studio_colab_configure")).toBe(false);
    }
  });

  it("keeps Eval Lab hook order stable through repeated readiness transitions", async () => {
    const { rerender } = render(<EvalLabPage ready={false} />);
    for (let cycle = 0; cycle < 2; cycle += 1) {
      rerender(<EvalLabPage ready />);
      await screen.findByRole("tablist", { name: "Eval Lab cells" });
      await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("studio_overview", undefined));
      rerender(<EvalLabPage ready={false} />);
      expect(screen.queryByRole("tablist", { name: "Eval Lab cells" })).not.toBeInTheDocument();
    }
  });

  for (const action of ["Accept", "Reject", "Edit and run quality checks"] as const) {
    it.each([false, true])(`locks review navigation for ${action}, including conflict recovery (conflict=%s)`, async (conflict) => {
      window.location.hash = "#/review";
      const a = review("a");
      const b = review("b");
      const updated = { ...a, state: "DECIDED", version: 2 };
      const mutation = deferred();
      const latest = deferred();
      const queue = deferred();
      let recovering = false;
      invokeMock.mockImplementation(async (command: string, payload?: { reviewId?: string }) => {
        if (command === "review_list") return recovering ? queue.promise : { items: [a, b] };
        if (command === "review_get") return payload?.reviewId === "b" ? b : recovering ? latest.promise : a;
        if (["review_accept", "review_reject", "review_edit"].includes(command)) return mutation.promise;
        return {};
      });
      render(<ReviewPage ready />);
      await screen.findByText("Source a");
      fireEvent.click(screen.getByRole("button", { name: action }));
      fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
      const otherItem = screen.getByRole("button", { name: /Preview b/ });
      const filters = screen.getByRole("group", { name: "Review status" });
      const decided = within(filters).getByRole("button", { name: "Decision recorded" });
      expect(otherItem).toBeDisabled();
      expect(decided).toBeDisabled();
      fireEvent.click(otherItem);
      fireEvent.click(decided);
      act(() => {
        window.location.hash = "#/review?item=b";
        window.dispatchEvent(new HashChangeEvent("hashchange"));
        dispatchAgentSync({ opId: "review-refresh", actor: "test", phase: "completed", method: "review.list", summary: "", refreshScopes: ["review"], timestamp: new Date().toISOString() });
      });
      expect(screen.getByText("Source a", { selector: "pre" })).toBeInTheDocument();
      expect(invokeMock).not.toHaveBeenCalledWith("review_get", { reviewId: "b" });
      expect(invokeMock.mock.calls.filter(([command]) => command === "review_list")).toHaveLength(1);

      recovering = true;
      await act(async () => {
        if (conflict) mutation.reject({ code: "DF436" });
        else mutation.resolve(updated);
      });
      expect(otherItem).toBeDisabled();
      expect(decided).toBeDisabled();
      if (conflict) {
        await act(async () => latest.resolve(updated));
        expect(otherItem).toBeDisabled();
        expect(decided).toBeDisabled();
      }
      await act(async () => queue.resolve({ items: [b] }));
      await screen.findByText("Source b");
      expect(screen.queryByText("Source a")).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: /Preview b/ })).not.toBeDisabled();
      expect(within(filters).getByRole("button", { name: "Needs review" })).toHaveAttribute("aria-pressed", "true");
    });
  }
});
