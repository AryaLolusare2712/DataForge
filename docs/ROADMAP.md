# Roadmap status

The original contract-review → S1–S6 → implementation sequence is historical
and superseded. Architecture v4.1 remains locked;
S1–S6 are completed validation gates. The current project checkpoint is
Single-node Usable-V1. The final stabilization gates through
`CLEANROOM-E2E-31` are PASS / CLOSED. `FINAL-PRODUCTION-AUDIT-32` completed
against implementation HEAD
`8cf305806af32c63037b5ed2cdfd34e95902aa59`; its evidence is handed off for
Lead / Manager review.

Task33 is PASS / CLOSED. Manager has separately authorized the M8 local-v1
multi-worker implementation. M8–M12 are PASS / CLOSED. The final
`FULL-ROADMAP-INTEGRATION-AUDIT-39` gate is OPEN; roadmap completion must not
be claimed until that audit passes and is closed. The M12 evidence trail is
Worker-executed / Lead-reviewed; an independent Lead repository rerun was not
performed before M12 closure. Milestone remains UNASSIGNED; native YouTube
provider acceptance remains HOLD / `YT-G02 OPEN`.

Older milestone review packets are point-in-time evidence. For example, an M8
packet saying M9+ remains closed predates the later M9–M12 closures and does
not override the current status above.

## 2026-11-17 `FULL-ROADMAP-INTEGRATION-AUDIT-39` Addendum

An independent verification pass was executed on `feat/v1.2-audit-39` against
base commit `258da2d` (see
`docs/audits/FULL_ROADMAP_INTEGRATION_AUDIT_39_EVIDENCE.md`). `ruff check`
passed across `src` and `tests`, and core M0–M3, M6–M8, M10–M12, `single_node`,
`review_repair`, `nllb_profile`, `subtitles`, `video`, `re`, `providers`,
`plugins`, `desktop` (6 skipped), and `youtube_companion` suites passed, along
with `tests/single_node/test_roadmap_audit_39_invariants.py` (32 passed).
`FULL-ROADMAP-INTEGRATION-AUDIT-39` remains **OPEN / HOLD RETAINED** due to:
missing optional extras in `.venv` (1 failure in `tests/m4`, 2 in `tests/m5`,
7 in `tests/m9`), `YT-G02 OPEN`, `RE00_P1_02` OS/sandbox containment `HOLD`,
`B-04`/`B-05` live runtime certification unperformed, `B-06` deferred, and
ad-hoc macOS signing (`DEVELOPER ID SIGNING = NOT ESTABLISHED`).

## 2026-11-28 `v2/studio-lean` Pivot Addendum

Active product development has pivoted onto branch `v2/studio-lean` (branched from
`v1.2/provider-foundation` @ `b27c0de`) to consolidate Data-Forge into a 5-pillar
All-in-One Studio (`Ingest -> Workbench -> Model Studio -> Eval Lab -> App Shell`)
with Google Colab OAuth / 1-click `.ipynb` execution for Unsloth LoRA fine-tuning
and Anthropic-style activation/persona/neuron steering. Historical Track B research
branches remain frozen as read-only archives. See `docs/V2_STUDIO_ARCHITECTURE.md`.

## Consolidated release plan

- **v0.3.0** is the baseline for the current desktop and Studio workflows.
- **v0.4.0** adds Training Intelligence, Eval & Resilience.
- **v1.0.0** is the Production GA milestone.

Freeze the RPC interface and its schemas once per milestone so the desktop,
CLI, and other clients can validate against one contract for that release.
