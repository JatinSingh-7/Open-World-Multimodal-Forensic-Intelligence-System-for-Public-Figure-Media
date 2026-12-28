"""Self-contained print/PDF-ready HTML forensic evidence package renderer."""

from __future__ import annotations

import html
from pathlib import Path

from src.reporting.schema import ForensicReport


def render_html_report(report: ForensicReport, output_path: str | Path) -> Path:
    esc = html.escape
    lbl = report.assessment.label
    if lbl == "SUSPICIOUS_MANIPULATION_EVIDENCE":
        badge_bg, badge_fg = "#fee2e2", "#991b1b"
    elif lbl == "LOW_MANIPULATION_EVIDENCE":
        badge_bg, badge_fg = "#dcfce7", "#166534"
    else:
        badge_bg, badge_fg = "#fef3c7", "#92400e"

    risk_txt = (
        f"{report.assessment.calibrated_manipulation_risk:.3f}"
        if report.assessment.calibrated_manipulation_risk is not None
        else "N/A (null — no calibrated fusion model/score available)"
    )

    reasons_html = "".join(f"<li>{esc(r)}</li>" for r in report.assessment.escalation_reasons) or "<li>None</li>"
    limits_html = "".join(f"<li>{esc(l)}</li>" for l in report.assessment.limitations) or "<li>None</li>"

    exp_rows = ""
    for k, v in report.experts.items():
        status = esc(str(v.get("status", "UNKNOWN")))
        ckpt = esc(str(v.get("checkpoint") or v.get("checkpoint_id") or "—"))
        detail = esc(", ".join(v.get("warnings", [])[:2]) or v.get("error") or f"{len(v.get('segments', v.get('matches', [])))} item(s)")
        exp_rows += f"<tr><td><code>{esc(k)}</code></td><td><strong>{status}</strong></td><td>{ckpt}</td><td>{detail}</td></tr>"

    tl_rows = ""
    for t in report.timeline:
        rs = f"{t.risk_score:.3f}" if t.risk_score is not None else "null"
        gw = esc(", ".join(f"{ek}:{ew:.2f}" for ek, ew in t.expert_weights.items()) or "—")
        qw = esc(", ".join(t.quality_warnings[:3]) or "—")
        tl_rows += (
            f"<tr><td>{t.start_seconds:.2f}s – {t.end_seconds:.2f}s</td>"
            f"<td>{esc(t.label)}</td><td>{rs}</td><td>{gw}</td><td>{qw}</td></tr>"
        )

    ev_rows = ""
    for ev in report.evidence[:40]:
        ts = (
            f"{ev['start_seconds']:.2f}s"
            if ev.get("start_seconds") is not None
            else "—"
        )
        ev_rows += (
            f"<tr><td><code>{esc(str(ev.get('evidence_id')))}</code></td>"
            f"<td>{esc(str(ev.get('kind')))}</td><td>{ts}</td>"
            f"<td>{esc(str(ev.get('summary')))}</td></tr>"
        )

    mode_banner = ""
    if report.audit.execution_mode != "real_media_pipeline":
        mode_banner = (
            '<div style="background:#dbeafe;border:1px solid #3b82f6;color:#1e3a8a;'
            'padding:10px 14px;border-radius:8px;margin-bottom:16px;font-size:13px;">'
            f'<strong>EXECUTION MODE: {esc(report.audit.execution_mode.upper())}</strong> — '
            "Software pipeline smoke output only; NOT real deepfake detection results."
            "</div>"
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Forensic Evidence Package — {esc(report.case_id)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color:#0f172a; margin:0; padding:24px; background:#f8fafc; line-height:1.45; }}
  .container {{ max-width:980px; margin:0 auto; background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:28px; }}
  h1 {{ font-size:22px; margin:0 0 4px 0; }}
  h2 {{ font-size:16px; margin:22px 0 8px 0; border-bottom:1px solid #e2e8f0; padding-bottom:4px; }}
  .badge {{ display:inline-block; padding:6px 12px; border-radius:999px; font-weight:700; font-size:13px; background:{badge_bg}; color:{badge_fg}; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:12px; }}
  .card {{ border:1px solid #e2e8f0; border-radius:8px; padding:12px; background:#f8fafc; font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; margin-top:6px; }}
  th, td {{ text-align:left; border-bottom:1px solid #e2e8f0; padding:7px 8px; vertical-align:top; }}
  th {{ background:#f1f5f9; font-weight:600; }}
  code {{ background:#f1f5f9; padding:1px 4px; border-radius:4px; font-size:11.5px; }}
  .disclaimer {{ font-size:12px; color:#475569; margin-top:20px; padding:10px; border-left:3px solid #64748b; background:#f1f5f9; }}
  @media print {{ body {{ background:#fff; padding:0; }} .container {{ border:none; padding:0; }} }}
</style>
</head>
<body>
<div class="container">
  {mode_banner}
  <h1>Forensic Evidence Package</h1>
  <div style="font-size:12.5px;color:#475569;margin-bottom:14px;">
    Case ID: <code>{esc(report.case_id)}</code> &middot;
    Schema: <code>{esc(report.schema_version)}</code> &middot;
    Created: <code>{esc(report.audit.created_at)}</code>
  </div>

  <div class="badge">{esc(lbl)}</div>
  <span style="margin-left:10px;font-size:13px;">
    Human Review Required: <strong>{'YES' if report.assessment.human_review_required else 'NO'}</strong> &middot;
    Calibrated Risk: <strong>{esc(risk_txt)}</strong>
  </span>

  <div class="grid">
    <div class="card">
      <strong>Media Integrity</strong><br/>
      Filename: <code>{esc(report.file.filename)}</code><br/>
      Type: <code>{esc(report.file.media_kind)}</code> &middot; Duration: <code>{report.file.duration_seconds}</code>s<br/>
      Streams: Video={report.file.video_stream}, Audio={report.file.audio_stream}<br/>
      SHA-256: <code style="word-break:break-all;">{esc(report.file.sha256)}</code>
    </div>
    <div class="card">
      <strong>C2PA Content Credentials (Separate Channel)</strong><br/>
      Status: <strong>{esc(report.provenance.status)}</strong><br/>
      Validator: <code>{esc(str(report.provenance.validator or 'none'))}</code><br/>
      Signer: <code>{esc(str(report.provenance.signer or 'none'))}</code><br/>
      <em>Missing credentials are NOT evidence of fakery; valid credentials do NOT prove factual truth.</em>
    </div>
  </div>

  <h2>Human Escalation Reasons &amp; Limitations</h2>
  <div class="grid">
    <div class="card"><strong>Escalation Reasons</strong><ul>{reasons_html}</ul></div>
    <div class="card"><strong>Limitations</strong><ul>{limits_html}</ul></div>
  </div>

  <h2>Specialist Experts &amp; Reference Intelligence</h2>
  <table><thead><tr><th>Channel</th><th>Status</th><th>Checkpoint</th><th>Notes</th></tr></thead><tbody>{exp_rows}</tbody></table>

  <h2>Timestamped Window Timeline (Raw Unmerged)</h2>
  <table><thead><tr><th>Window</th><th>Label</th><th>Risk</th><th>Gate Weights</th><th>Quality Warnings</th></tr></thead><tbody>{tl_rows or '<tr><td colspan="5">No windows</td></tr>'}</tbody></table>

  <h2>Grounded Evidence Items</h2>
  <table><thead><tr><th>ID</th><th>Kind</th><th>Time</th><th>Statement</th></tr></thead><tbody>{ev_rows}</tbody></table>

  <div class="disclaimer">
    <strong>Moderation Triage Notice:</strong> This evidence package supports human trust-and-safety review and is NOT an automated verdict or proof that a person made a statement. Every claim maps strictly to a recorded metadata field or model output. Never present <code>LOW_MANIPULATION_EVIDENCE</code> as &ldquo;verified authentic.&rdquo;
  </div>
</div>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    return out
