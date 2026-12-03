import { describe, expect, it } from "vitest";
import { computeWordDiff } from "./textDiff";

describe("computeWordDiff", () => {
  it("handles identical text and empty strings cleanly", () => {
    const empty = computeWordDiff("", "");
    expect(empty.left).toEqual([]);
    expect(empty.right).toEqual([]);
    expect(empty.stats).toEqual({ added: 0, removed: 0, unchanged: 0, changePct: 0 });

    const same = computeWordDiff("hello world", "hello world");
    expect(same.left).toEqual([{ kind: "equal", text: "hello world" }]);
    expect(same.right).toEqual([{ kind: "equal", text: "hello world" }]);
    expect(same.stats.changePct).toBe(0);
    expect(same.stats.unchanged).toBe(2);
  });

  it("highlights word-level deletions and insertions", () => {
    const res = computeWordDiff("The quick brown fox", "The fast silver fox");
    expect(res.left.some((s) => s.kind === "del" && s.text.includes("quick"))).toBe(true);
    expect(res.right.some((s) => s.kind === "ins" && s.text.includes("fast"))).toBe(true);
    expect(res.left.some((s) => s.kind === "equal" && s.text.includes("fox"))).toBe(true);
    expect(res.stats.removed).toBe(2);
    expect(res.stats.added).toBe(2);
    expect(res.stats.unchanged).toBe(2);
    expect(res.stats.changePct).toBeGreaterThan(0);
  });

  it("preserves multiline formatting and falls back to line diff on large inputs", () => {
    const multi = computeWordDiff("line one\nalpha", "line one\nbeta");
    expect(multi.left.map((s) => s.text).join("")).toBe("line one\nalpha");
    expect(multi.right.map((s) => s.text).join("")).toBe("line one\nbeta");

    const largeA = Array.from({ length: 600 }, (_, i) => `word${i}`).join(" ") + "\nshared line";
    const largeB = Array.from({ length: 600 }, (_, i) => `alt${i}`).join(" ") + "\nshared line";
    const fallback = computeWordDiff(largeA, largeB);
    expect(fallback.left.map((s) => s.text).join("")).toBe(largeA);
    expect(fallback.right.map((s) => s.text).join("")).toBe(largeB);
    expect(fallback.left.some((s) => s.kind === "equal" && s.text.includes("shared line"))).toBe(true);
  });
});
