export const CLI_REDACTED = "[REDACTED]";

/** Detect secret RPCs, JSON fields and CLI flags, including shell/JSON escaping. */
export function hasSensitiveCliText(text: string): boolean {
  const normalized = text
    .replace(/\\u([0-9a-f]{4})/gi, (_, hex: string) => String.fromCharCode(parseInt(hex, 16)))
    .replace(/[\\'"]/g, "");
  // Inspect even rejected URLs: an invalid host or port does not make credentials safe.
  for (const candidate of normalized.match(/\b[a-z][a-z0-9+.-]*:\/\/[^\s<>]+/gi) ?? []) {
    try {
      const url = new URL(candidate);
      if (url.username || url.password) return true;
    } catch {
      if (/^[a-z][a-z0-9+.-]*:\/\/[^/?#]*@/i.test(candidate)) return true;
    }
    const queryStart = candidate.indexOf("?");
    if (queryStart < 0) continue;
    const query = new URLSearchParams(candidate.slice(queryStart + 1).split("#", 1)[0]);
    for (const key of query.keys()) {
      if (/^(?:access[_-]?token|token|key|sig|signature|api[_-]?key|auth|authorization|password|credential|x-amz-signature|x-amz-credential|x-amz-security-token)$/i.test(key)) return true;
    }
  }
  return /\b(?:secrets[.\s]+set|sec\s+set|studio\.hf\.auth|hf-auth\s+set)\b/i.test(normalized)
    || /(?:^|[\s{[,])(?:--)?[\w-]*(?:secret|password|passphrase|token|credential|authorization|api[_-]?key|private[_-]?key)[\w-]*\s*(?::|=|\s)/i.test(normalized);
}
