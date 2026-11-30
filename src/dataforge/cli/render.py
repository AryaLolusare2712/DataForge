from __future__ import annotations

from dataforge.diagnostics.report import DiagnosticReport


def render_human(report: DiagnosticReport) -> str:
    status = "HEALTHY" if report.ok else "UNHEALTHY"
    counts = report.summary
    count_text = ", ".join(
        f"{counts[name]} {name}"
        for name in ("critical", "error", "warning", "info")
        if counts[name]
    ) or "0 findings"
    lines = [
        f"DataForge {report.command}",
        f"Status: {status}",
        f"Findings: {count_text}",
    ]
    for finding in report.findings:
        severity = finding.severity.name
        lines.append(f"\n[{finding.code}][{severity}] {finding.safe_summary}")
        if finding.stage is not None:
            lines.append(f"  stage: {finding.stage}")
        if finding.artifact is not None:
            lines.append(f"  artifact: {finding.artifact}")
        for key, value in finding.evidence.items():
            lines.append(f"  {key}: {value}")
        if finding.suggested_action is not None:
            lines.append(f"  action: {finding.suggested_action}")
    return "\n".join(lines)
