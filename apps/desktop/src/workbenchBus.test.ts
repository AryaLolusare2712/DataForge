import { beforeEach, describe, expect, it, vi } from "vitest";
import { appendCliFeed, getCliFeed, resetWorkbenchBus, subscribeCliFeed } from "./workbenchBus";

describe("CLI feed redaction at the recording boundary", () => {
  beforeEach(() => resetWorkbenchBus());

  it.each([true, false])("redacts sensitive fields before notifying subscribers (ok=%s)", (ok) => {
    const listener = vi.fn();
    const unsubscribe = subscribeCliFeed(listener);
    try {
      appendCliFeed({
        source: "agent", actor: "agent", command: "live.batch", mode: "batch", ok,
        output: '{"result":{"payload":{"api_key":"feed-secret-sentinel"}}}',
      });
      expect(getCliFeed()[0]).toMatchObject({ command: "[REDACTED]", output: "[REDACTED]", ok });
      expect(JSON.stringify(listener.mock.calls)).not.toContain("feed-secret-sentinel");
    } finally {
      unsubscribe();
    }
  });

  it.each([
    'rpc secrets.set {"value":"sentinel"}',
    'rpc plugin.invoke {"nested":{"refreshToken":"sentinel"}}',
    'rpc plugin.invoke {"nested":{"private-key":"sentinel"}}',
    'rpc plugin.invoke {"nested":{"password":"sentinel"}}',
    'rpc plugin.invoke {"nested":{"passphrase":"sentinel"}}',
    'rpc plugin.invoke {"nested":{"clientSecret":"sentinel"}}',
    'src url-inspect https://user:sentinel@example.org/file',
    'src url-inspect https://example.org/file?X-Amz-Signature=sentinel',
    String.raw`rpc plugin.invoke '{"\u0074oken":"sentinel"}'`,
    String.raw`rpc se''crets.s''et '{"value":"sentinel"}'`,
    'studio hf-auth set --token=sentinel',
    'secrets set hf --value sentinel',
    'sec set hf --value sentinel',
  ])("withholds escaped, nested and invalid sensitive command: %s", (command) => {
    appendCliFeed({ source: "user", actor: "terminal", command, ok: false, output: "sentinel" });
    expect(JSON.stringify(getCliFeed())).not.toContain("sentinel");
  });

  it.each([true, false])("redacts credential URLs appearing only in backend output (ok=%s)", (ok) => {
    appendCliFeed({ source: "agent", actor: "agent", command: "st", ok, output: "Rejected https://example.org/file?token=sentinel" });
    expect(getCliFeed()[0]).toMatchObject({ command: "[REDACTED]", output: "[REDACTED]", ok });
    expect(JSON.stringify(getCliFeed())).not.toContain("sentinel");
  });

  it("keeps ordinary command and output available", () => {
    appendCliFeed({ source: "user", actor: "terminal", command: 'rpc job.status {"job_id":"job-1"}', ok: true, output: '{"state":"COMPLETED"}' });
    expect(getCliFeed()[0]).toMatchObject({ command: 'rpc job.status {"job_id":"job-1"}', output: '{"state":"COMPLETED"}' });
  });
});
