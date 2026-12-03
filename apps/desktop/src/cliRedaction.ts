export const CLI_REDACTED = "[REDACTED]";

/** Detect secret RPCs, JSON fields and CLI flags, including shell/JSON escaping. */
export function hasSensitiveCliText(text: string): boolean {
  const normalized = text
    .replace(/\\u([0-9a-f]{4})/gi, (_, hex: string) => String.fromCharCode(parseInt(hex, 16)))
    .replace(/[\\'"]/g, "");
  return /\b(?:secrets[.\s]+set|sec\s+set|studio\.hf\.auth|hf-auth\s+set)\b/i.test(normalized)
    || /(?:^|[\s{[,])(?:--)?[\w-]*(?:secret|password|passphrase|token|credential|authorization|api[_-]?key|private[_-]?key)[\w-]*\s*(?::|=|\s)/i.test(normalized);
}
