import { describe, expect, it } from "vitest";
import { translationCatalogs } from "./i18n";

describe("desktop language catalogs", () => {
  it("has a non-empty English and Vietnamese value for every shared UI key", () => {
    const { en, vi } = translationCatalogs();
    const englishKeys = Object.keys(en).sort();
    const vietnameseKeys = Object.keys(vi).sort();
    expect(vietnameseKeys).toEqual(englishKeys);
    for (const key of englishKeys) {
      expect(en[key as keyof typeof en].trim(), `English: ${key}`).not.toBe("");
      expect(vi[key as keyof typeof vi].trim(), `Vietnamese: ${key}`).not.toBe("");
    }
  });
});
