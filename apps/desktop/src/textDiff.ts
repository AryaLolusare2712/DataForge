export type DiffSegment = {
  kind: "equal" | "del" | "ins";
  text: string;
};

export type TextDiffResult = {
  left: DiffSegment[];
  right: DiffSegment[];
  stats: {
    added: number;
    removed: number;
    unchanged: number;
    changePct: number;
  };
};

const MAX_DP_CELLS = 250_000;

function pushMerged(list: DiffSegment[], kind: DiffSegment["kind"], text: string): void {
  if (!text) return;
  const last = list[list.length - 1];
  if (last && last.kind === kind) {
    last.text += text;
  } else {
    list.push({ kind, text });
  }
}

function isWhitespaceToken(token: string): boolean {
  return /^\s+$/.test(token);
}

function lcsDiffTokens(a: string[], b: string[]): { left: DiffSegment[]; right: DiffSegment[] } {
  const m = a.length;
  const n = b.length;
  const cols = n + 1;
  const dp = new Int32Array((m + 1) * cols);

  for (let i = m - 1; i >= 0; i -= 1) {
    const rowOffset = i * cols;
    const nextRowOffset = (i + 1) * cols;
    const ai = a[i];
    for (let j = n - 1; j >= 0; j -= 1) {
      if (ai === b[j]) {
        dp[rowOffset + j] = dp[nextRowOffset + j + 1] + 1;
      } else {
        const down = dp[nextRowOffset + j];
        const right = dp[rowOffset + j + 1];
        dp[rowOffset + j] = down >= right ? down : right;
      }
    }
  }

  const left: DiffSegment[] = [];
  const right: DiffSegment[] = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      pushMerged(left, "equal", a[i]);
      pushMerged(right, "equal", b[j]);
      i += 1;
      j += 1;
    } else if (dp[(i + 1) * cols + j] >= dp[i * cols + j + 1]) {
      pushMerged(left, "del", a[i]);
      i += 1;
    } else {
      pushMerged(right, "ins", b[j]);
      j += 1;
    }
  }
  while (i < m) {
    pushMerged(left, "del", a[i]);
    i += 1;
  }
  while (j < n) {
    pushMerged(right, "ins", b[j]);
    j += 1;
  }
  return { left, right };
}

function countNonWsUnits(segments: DiffSegment[], targetKind: DiffSegment["kind"]): number {
  let total = 0;
  for (const seg of segments) {
    if (seg.kind !== targetKind) continue;
    const words = seg.text.split(/\s+/).filter((w) => !isWhitespaceToken(w) && w.length > 0);
    total += words.length;
  }
  return total;
}

export function computeWordDiff(before: string, after: string): TextDiffResult {
  if (before === after) {
    const unchanged = before.trim() ? before.trim().split(/\s+/).length : 0;
    const segs: DiffSegment[] = before ? [{ kind: "equal", text: before }] : [];
    return {
      left: segs,
      right: segs.map((s) => ({ ...s })),
      stats: { added: 0, removed: 0, unchanged, changePct: 0 },
    };
  }

  const wordA = before.split(/(\s+)/).filter(Boolean);
  const wordB = after.split(/(\s+)/).filter(Boolean);

  let diff: { left: DiffSegment[]; right: DiffSegment[] };
  if (wordA.length * wordB.length <= MAX_DP_CELLS) {
    diff = lcsDiffTokens(wordA, wordB);
  } else {
    const lineA = before.split(/(\r?\n)/).filter(Boolean);
    const lineB = after.split(/(\r?\n)/).filter(Boolean);
    if (lineA.length * lineB.length <= MAX_DP_CELLS) {
      diff = lcsDiffTokens(lineA, lineB);
    } else {
      diff = {
        left: before ? [{ kind: "del", text: before }] : [],
        right: after ? [{ kind: "ins", text: after }] : [],
      };
    }
  }

  const removed = countNonWsUnits(diff.left, "del");
  const added = countNonWsUnits(diff.right, "ins");
  const unchanged = countNonWsUnits(diff.left, "equal");
  const denom = Math.max(1, added + removed + unchanged);
  const changePct = Math.round(((added + removed) / denom) * 100);

  return {
    left: diff.left,
    right: diff.right,
    stats: { added, removed, unchanged, changePct },
  };
}
