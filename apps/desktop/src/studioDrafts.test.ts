import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearStudioDrafts, loadEvalDraft, loadStudioDraft, saveEvalDraft, saveStudioDraft } from "./studioDrafts";

describe("draft cache after storage quota failures", () => {
  beforeEach(() => { clearStudioDrafts(); window.sessionStorage.clear(); });
  afterEach(() => { vi.restoreAllMocks(); clearStudioDrafts(); });

  it("restores and merges the newest Studio draft while storage reads still return old text", () => {
    saveStudioDraft("workspace", { pairPrompt: "old text", epochs: "1" });
    const key = "dataforge.desktop.studioDraft.v1:workspace";
    const writes = vi.spyOn(Object.getPrototypeOf(window.sessionStorage), "setItem").mockImplementation(() => { throw new DOMException("Full", "QuotaExceededError"); });
    saveStudioDraft("workspace", { pairPrompt: "new unsaved text" });
    expect(writes).toHaveBeenCalled();
    expect(JSON.parse(window.sessionStorage.getItem(key)!)).toMatchObject({ pairPrompt: "old text" });
    expect(loadStudioDraft("workspace")).toMatchObject({ pairPrompt: "new unsaved text" });
    saveStudioDraft("workspace", { epochs: "3" });
    expect(loadStudioDraft("workspace")).toMatchObject({ pairPrompt: "new unsaved text", epochs: "3" });
    clearStudioDrafts("workspace");
    expect(loadStudioDraft("workspace")).toEqual({});
  });

  it("prefers the newest Eval draft and keeps workspace caches separate", () => {
    saveEvalDraft("a", { prompt: "old A" });
    saveEvalDraft("b", { prompt: "B text" });
    const writes = vi.spyOn(Object.getPrototypeOf(window.sessionStorage), "setItem").mockImplementation(() => { throw new DOMException("Full", "QuotaExceededError"); });
    saveEvalDraft("a", { prompt: "latest A" });
    expect(writes).toHaveBeenCalled();
    expect(JSON.parse(window.sessionStorage.getItem("dataforge.desktop.evalDraft.v1:a")!)).toMatchObject({ prompt: "old A" });
    saveEvalDraft("a", { alpha: "2" });
    expect(loadEvalDraft("a")).toMatchObject({ prompt: "latest A", alpha: "2" });
    expect(loadEvalDraft("b")).toMatchObject({ prompt: "B text" });
  });
});
