"""PDF report generation (ReportLab)."""
from __future__ import annotations
import base64
import io
import json

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

LEVEL_COLORS = {"LOW": colors.HexColor("#2e7d32"), "MEDIUM": colors.HexColor("#ef6c00"),
                "HIGH": colors.HexColor("#c62828"), "INCONCLUSIVE": colors.HexColor("#546e7a")}
HIDDEN = {"warnings", "passages", "ela_heatmap_b64", "top_frames", "models", "evidence", "frame_probabilities"}


def _esc(x) -> str:
    return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _b64_image(b64: str, width_mm: float):
    try:
        raw = base64.b64decode(b64)
        img = RLImage(io.BytesIO(raw))
        ratio = img.imageHeight / img.imageWidth
        img.drawWidth, img.drawHeight = width_mm * mm, width_mm * mm * ratio
        return img
    except Exception:
        return None


def build_report(a: dict, onchain: dict | None = None) -> bytes:
    """a = row from Database.get_analysis(); onchain = optional result of BlockchainClient.verify()."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm, title=f"FakeGuard report #{a['id']}")
    st = getSampleStyleSheet()
    mono = st["Code"]
    mono.fontSize = 8
    d = a["details"]
    story = [Paragraph("FakeGuard Analysis Report", st["Title"]),
             Paragraph(f"Analysis #{a['id']}", st["Normal"]), Spacer(1, 8)]
    lc = LEVEL_COLORS.get(a["risk_level"], colors.black)
    verdict = d.get("verdict", "")
    rows = [["Verdict", _esc(verdict)], ["Content type", a["content_type"]], ["Item", _esc(a["label"])],
            ["Analysed by", _esc(a["email"])], ["Analysed at", a["created_at"]],
            ["Risk score", f"{a['risk_score']} / 100"], ["Risk level", a["risk_level"]],
            ["Signal strength", f"{d.get('signal_strength', '-')} / 100 (distance from the uncertain midpoint)"],
            ["Model agreement", _esc(d.get("agreement", "-"))], ["Reliability", _esc(a["reliability"])],
            ["Method", _esc(a["method"])]]
    t = Table([[Paragraph(f"<b>{k}</b>", st["Normal"]), Paragraph(str(v), st["Normal"])] for k, v in rows],
              colWidths=[40 * mm, 130 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                           ("BACKGROUND", (1, 6), (1, 6), lc), ("TEXTCOLOR", (1, 6), (1, 6), colors.white),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [t, Spacer(1, 10)]

    if d.get("models"):
        story.append(Paragraph("Per-model results", st["Heading3"]))
        mt = Table([["Model", "P(AI)", "Backend"]] + [[Paragraph(_esc(m["model"]), st["Normal"]), f"{m['prob']:.3f}", m["backend"]]
                                                       for m in d["models"]], colWidths=[100 * mm, 25 * mm, 35 * mm])
        mt.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke)]))
        story += [mt, Spacer(1, 6)]
    if d.get("evidence"):
        story.append(Paragraph("Evidence", st["Heading3"]))
        story += [Paragraph("- " + _esc(e), st["Normal"]) for e in d["evidence"]]
    if a["content_type"] == "text" and d.get("passages") and d.get("models"):
        top = sorted(d["passages"], key=lambda p: -p["prob"])[:3]
        story.append(Paragraph("Most suspicious passages", st["Heading3"]))
        story += [Paragraph(f"<b>{p['prob']:.2f}</b> - {_esc(p['text'][:350])}", st["Normal"]) for p in top]
    if d.get("ela_heatmap_b64"):
        img = _b64_image(d["ela_heatmap_b64"], 80)
        if img:
            story += [Paragraph("Error-level-analysis heatmap (bright = recompression differences)", st["Heading3"]), img]
    if d.get("top_frames"):
        story.append(Paragraph("Most suspicious frames", st["Heading3"]))
        for f in d["top_frames"]:
            img = _b64_image(f["jpeg_b64"], 55)
            if img:
                story += [Paragraph(f"Frame {f['frame']} - P(AI) {f['prob']:.2f}", st["Normal"]), img]

    story += [Paragraph("Integrity (SHA-256)", st["Heading3"]), Paragraph(a["sha256"], mono),
              Paragraph("Blockchain record", st["Heading3"])]
    if a.get("tx_hash"):
        story += [Paragraph(f"Transaction: {_esc(a['tx_hash'])}", mono),
                  Paragraph(f"Block: {a['block_number']} &nbsp; Contract: {_esc(a.get('chain_address'))}", mono)]
        if onchain is not None:
            story.append(Paragraph("Live on-chain check: " + ("record FOUND" if onchain.get("exists") else "record NOT FOUND"),
                                   st["Normal"]))
    else:
        story.append(Paragraph("Not anchored on the blockchain.", st["Normal"]))

    if d.get("warnings"):
        story.append(Paragraph("Warnings", st["Heading3"]))
        story += [Paragraph("- " + _esc(w), st["Normal"]) for w in d["warnings"]]
    story.append(Paragraph("Technical details", st["Heading3"]))
    blob = json.dumps({k: v for k, v in d.items() if k not in HIDDEN}, indent=1, default=str)
    for line in blob.splitlines()[:120]:
        indent = len(line) - len(line.lstrip(" "))
        story.append(Paragraph("&nbsp;" * indent + _esc(line.lstrip(" ")) or "&nbsp;", mono))
    story += [Spacer(1, 10), Paragraph(
        "<i>Disclaimer: scores are probabilistic indicators produced by statistical models or heuristics and are not "
        "calibrated probabilities. They are not forensic proof of authenticity or forgery. The blockchain record proves "
        "only that this exact byte sequence was registered at the stated time.</i>", st["Normal"])]
    doc.build(story)
    return buf.getvalue()
