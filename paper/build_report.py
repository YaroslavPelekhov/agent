"""Legacy ReportLab fallback; the canonical report is ``paper/main.tex``."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    PageTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.lib.utils import ImageReader


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "decision_impact_memory_report.pdf"

NAVY = colors.HexColor("#112A46")
BLUE = colors.HexColor("#2364AA")
RED = colors.HexColor("#C8443E")
PURPLE = colors.HexColor("#7057A5")
TEAL = colors.HexColor("#1C7C7D")
INK = colors.HexColor("#202A35")
MUTED = colors.HexColor("#617181")
PALE = colors.HexColor("#EEF3F7")
PALE_RED = colors.HexColor("#FAECEB")
PALE_TEAL = colors.HexColor("#E8F4F3")
WHITE = colors.white


def register_fonts() -> None:
    fonts = Path("C:/Windows/Fonts")
    pdfmetrics.registerFont(TTFont("Arial", fonts / "arial.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-Bold", fonts / "arialbd.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-Italic", fonts / "ariali.ttf"))
    pdfmetrics.registerFont(TTFont("Georgia", fonts / "georgia.ttf"))
    pdfmetrics.registerFont(TTFont("Georgia-Bold", fonts / "georgiab.ttf"))


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title", parent=base["Title"], fontName="Georgia-Bold", fontSize=28,
            leading=31, textColor=NAVY, spaceAfter=10, alignment=TA_LEFT,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle", parent=base["Normal"], fontName="Arial", fontSize=14,
            leading=19, textColor=BLUE, spaceAfter=14,
        ),
        "kicker": ParagraphStyle(
            "Kicker", parent=base["Normal"], fontName="Arial-Bold", fontSize=8,
            leading=10, textColor=TEAL, tracking=1.2, spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="Georgia-Bold", fontSize=17,
            leading=21, textColor=NAVY, spaceBefore=2, spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Arial-Bold", fontSize=11,
            leading=14, textColor=BLUE, spaceBefore=7, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["BodyText"], fontName="Arial", fontSize=9.0,
            leading=12.6, textColor=INK, spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "Small", parent=base["BodyText"], fontName="Arial", fontSize=7.7,
            leading=10.2, textColor=INK,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=base["BodyText"], fontName="Arial", fontSize=7.3,
            leading=9.4, textColor=MUTED, spaceBefore=3, spaceAfter=7,
        ),
        "callout": ParagraphStyle(
            "Callout", parent=base["BodyText"], fontName="Arial-Bold", fontSize=11.2,
            leading=15.2, textColor=NAVY,
        ),
        "metric": ParagraphStyle(
            "Metric", parent=base["BodyText"], fontName="Georgia-Bold", fontSize=21,
            leading=23, textColor=RED, alignment=TA_CENTER,
        ),
        "metric_label": ParagraphStyle(
            "MetricLabel", parent=base["BodyText"], fontName="Arial", fontSize=7.3,
            leading=9.3, textColor=MUTED, alignment=TA_CENTER,
        ),
        "center": ParagraphStyle(
            "Center", parent=base["BodyText"], fontName="Arial", fontSize=8.2,
            leading=10.5, textColor=INK, alignment=TA_CENTER,
        ),
        "ref": ParagraphStyle(
            "Ref", parent=base["BodyText"], fontName="Arial", fontSize=7.1,
            leading=9.0, textColor=MUTED, leftIndent=10, firstLineIndent=-10, spaceAfter=2,
        ),
    }


S = None


def P(text: str, style: str = "body") -> Paragraph:
    return Paragraph(text, S[style])


def box(text: str, background=PALE, border=BLUE, style="callout", pad=11):
    t = Table([[P(text, style)]], colWidths=[181 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), background),
        ("BOX", (0, 0), (-1, -1), 0.7, border),
        ("LEFTPADDING", (0, 0), (-1, -1), pad),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad),
        ("TOPPADDING", (0, 0), (-1, -1), pad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
    ]))
    return t


def research_table(data, widths, header=True, font=7.5, alignments=None):
    rows = []
    for ridx, row in enumerate(data):
        converted = []
        for cidx, value in enumerate(row):
            alignment = TA_LEFT
            if alignments and cidx < len(alignments):
                alignment = alignments[cidx]
            st = ParagraphStyle(
                f"cell-{ridx}-{cidx}", parent=S["small"], fontSize=font,
                leading=font + 2.1, alignment=alignment,
                fontName="Arial-Bold" if header and ridx == 0 else "Arial",
                textColor=WHITE if header and ridx == 0 else INK,
            )
            converted.append(Paragraph(str(value), st))
        rows.append(converted)
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C8D3DD")),
    ]
    if header:
        commands.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    for ridx in range(1 if header else 0, len(rows)):
        if ridx % 2 == 0:
            commands.append(("BACKGROUND", (0, ridx), (-1, ridx), colors.HexColor("#F5F8FA")))
    t.setStyle(TableStyle(commands))
    return t


def figure(path: Path, max_width: float, max_height: float) -> Image:
    width, height = ImageReader(str(path)).getSize()
    scale = min(max_width / width, max_height / height)
    return Image(str(path), width=width * scale, height=height * scale)


def metric_strip():
    data = [
        [P("-6.5 pp", "metric"), P("+61.1 pp", "metric"), P("+67.7 pp", "metric")],
        [P("DIR vs matched descriptive<br/>aligned", "metric_label"),
         P("DIR vs matched descriptive<br/>maximal mismatch", "metric_label"),
         P("paired difference-in-differences<br/>95% CI [65.5, 69.7]", "metric_label")],
    ]
    t = Table(data, colWidths=[60.3 * mm] * 3, rowHeights=[11 * mm, 13 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE_RED),
        ("BOX", (0, 0), (-1, -1), 0.7, RED),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#E7C0BD")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def pipeline_diagram():
    scorer_style = ParagraphStyle(
        "Scorer", parent=S["center"], fontName="Arial-Bold", textColor=WHITE,
    )
    cells = [
        [P("PAST FEEDBACK<br/><b>FIFO bank B</b>", "center"), P("CURRENT QUERY<br/><b>held-out wording</b>", "center")],
        [Paragraph("PAIR SCORER", scorer_style), ""],
        [P("descriptive similarity", "center"), P("decision impact", "center")],
        [P("TOP-k EVIDENCE", "center"), P("ACTION + FEEDBACK", "center")],
    ]
    t = Table(cells, colWidths=[90.5 * mm, 90.5 * mm], rowHeights=[14 * mm, 9 * mm, 13 * mm, 13 * mm])
    style = [
        ("SPAN", (0, 1), (1, 1)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOX", (0, 0), (-1, 0), 0.7, BLUE),
        ("INNERGRID", (0, 0), (-1, 0), 0.4, BLUE),
        ("BACKGROUND", (0, 0), (-1, 0), PALE),
        ("BACKGROUND", (0, 1), (-1, 1), NAVY),
        ("TEXTCOLOR", (0, 1), (-1, 1), WHITE),
        ("BOX", (0, 1), (-1, 1), 0.7, NAVY),
        ("BACKGROUND", (0, 2), (0, 2), colors.HexColor("#F1ECF8")),
        ("BACKGROUND", (1, 2), (1, 2), PALE_RED),
        ("BOX", (0, 2), (0, 2), 0.7, PURPLE),
        ("BOX", (1, 2), (1, 2), 0.7, RED),
        ("BACKGROUND", (0, 3), (-1, 3), PALE_TEAL),
        ("BOX", (0, 3), (-1, 3), 0.7, TEAL),
        ("INNERGRID", (0, 3), (-1, 3), 0.4, TEAL),
    ]
    t.setStyle(TableStyle(style))
    return t


def header_footer(canvas, doc):
    canvas.saveState()
    width, height = A4
    if doc.page > 1:
        canvas.setStrokeColor(colors.HexColor("#D3DDE5"))
        canvas.setLineWidth(0.45)
        canvas.line(18 * mm, height - 7 * mm, width - 18 * mm, height - 7 * mm)
        canvas.setFont("Arial", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, height - 4.5 * mm, "WHEN SIMILARITY MISLEADS")
        canvas.drawRightString(width - 18 * mm, height - 4.5 * mm, "DECISION-IMPACT RETRIEVAL")
    canvas.setFont("Arial", 7)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "Yaroslav Pelekhov | Research artifact 0.2.0 | 22 Aug 2026")
    canvas.drawRightString(width - 18 * mm, 10 * mm, str(doc.page))
    canvas.restoreState()


def build() -> None:
    global S
    register_fonts()
    S = styles()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(OUT), pagesize=A4, rightMargin=14.5 * mm, leftMargin=14.5 * mm,
        topMargin=21 * mm, bottomMargin=19 * mm,
        title="When Similarity Misleads",
        author="Yaroslav Pelekhov",
        subject="Decision-impact retrieval for budgeted lifelong agents",
    )
    frame = Frame(
        doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="report",
    )
    doc.addPageTemplates(
        [PageTemplate(id="report-pages", frames=[frame], onPageEnd=header_footer)]
    )
    story = []

    # Page 1: cover and executive result.
    story += [Spacer(1, 10 * mm), P("CONTROLLED LIFELONG-AGENT MEMORY STUDY", "kicker"),
              P("When Similarity<br/>Misleads", "title"),
              P("Decision-impact retrieval for budgeted lifelong agents", "subtitle"),
              HRFlowable(width="100%", thickness=2.2, color=RED, spaceBefore=1, spaceAfter=10),
              P("Yaroslav Pelekhov  |  Strengthened research artifact 0.2.0  |  22 August 2026", "small"),
              Spacer(1, 8 * mm),
              box("<b>Research question.</b> What should a long-running agent retrieve when the past episode that looks most similar is not the episode that best supports the next action?", PALE, BLUE),
              Spacer(1, 7 * mm), metric_strip(), Spacer(1, 8 * mm),
              P("Abstract", "h1"),
              P("Most agent memories rank the past by descriptive similarity, although the operational target is decision improvement. We isolate this distinction in a sequential text environment that continuously decouples surface topic from the convention determining the correct action. A 4.39M-parameter Decision-Impact Retrieval (DIR) cross-encoder is compared with frozen semantic cosine retrieval and an architecture-, data-, and compute-matched descriptive cross-encoder. All methods share the same bank, five context slots, and held-out evaluation wording. The matched descriptive model wins under alignment; DIR wins by 61.1 points under maximal mismatch. Mechanism diagnostics, capacity scaling, and concept-drift tests bound the result. The release retains 319,872 evaluated decisions and a passing integrity audit.", "body"),
              Spacer(1, 4 * mm),
              P("Keywords: lifelong agents, memory retrieval, decision impact, semantic similarity, concept drift, reproducible research", "small"),
              PageBreak()]

    # Page 2: identification.
    story += [P("1  Identification: description is not utility", "h1"),
              P("A memory can be descriptively relevant because it resembles the current request, or decision-relevant because its feedback transfers to the correct action. Standard benchmarks often align these targets. We manipulate the alignment itself, allowing an interaction test rather than assuming one metric is always best.", "body"),
              pipeline_diagram(), Spacer(1, 3 * mm),
              P("Controlled intervention", "h2"),
              P("Each request combines a surface topic z, a latent project convention r, and a correct action a=f(r). The mismatch parameter alpha changes only topic-convention coupling. At alpha=0, topic predicts convention; at alpha=1, topic and convention are independent. Action rules, language length, model capacity, bank policy, five retrieved slots, and scoring remain fixed.", "body"),
              research_table([
                  ["Partition", "Seeds", "Permitted use", "Leakage barrier"],
                  ["Utility training", "3101", "fit DIR weights", "coded wording"],
                  ["Descriptive training", "3102", "fit matched baseline", "coded wording"],
                  ["Decay development", "9001, 9007, 9011, 9013", "select tau only", "no reported outcomes"],
                  ["Evaluation", "12 held-out seeds", "all reported results", "uncoded wording"],
              ], [32*mm, 42*mm, 48*mm, 59*mm], font=7.2),
              Spacer(1, 5 * mm),
              box("<b>Primary estimand.</b> The paired difference-in-differences compares DIR - descriptive retrieval at alpha=1 versus alpha=0. A reversal is expected: descriptive retrieval should win when aligned, while DIR should degrade less when description and utility separate.", PALE_TEAL, TEAL, "body", 9),
              Spacer(1, 3 * mm),
              P("<b>Statistical unit.</b> Accuracy is aggregated within seed-condition-method cells. Intervals resample the 12 paired seed-wise contrasts with 10,000 percentile-bootstrap draws. Timesteps are never counted as independent replicates.", "body"), PageBreak()]

    # Page 3: models and protocol.
    story += [P("2  Models, controls, and frozen protocol", "h1"),
              P("The central comparison matches learnable capacity and changes only the supervision target.", "body"),
              research_table([
                  ["Property", "Decision-impact XE", "Descriptive XE"],
                  ["Backbone", "BERT L-2 H-128 A-2 (4.39M)", "same"],
                  ["Binary target", "stored action is correct for query", "pair shares surface topic"],
                  ["Train / validation", "12,000 / 2,000 pairs", "12,000 / 2,000 pairs"],
                  ["Optimization", "3 epochs, batch 64, lr 3e-5", "same"],
                  ["Best validation accuracy", "88.6%", "100.0%"],
                  ["Evaluation", "frozen pair score, top 5", "frozen pair score, top 5"],
              ], [44*mm, 68.5*mm, 68.5*mm], font=7.4),
              P("Additional controls", "h2"),
              research_table([
                  ["Method", "Retrieval rule", "Purpose"],
                  ["Semantic cosine", "frozen transformer cosine", "standard descriptive baseline"],
                  ["Recency", "five newest bank items", "age-only baseline"],
                  ["Random", "seeded bank sample", "uninformed retrieval"],
                  ["Temporal DIR", "DIR plus exp(-age/tau), tau=8", "staleness boundary"],
                  ["No memory", "no retrieved evidence", "lower control"],
                  ["Oracle", "evaluator-known action utility", "diagnostic ceiling"],
              ], [39*mm, 72*mm, 70*mm], font=7.2),
              P("Sequential evaluation", "h2"),
              P("After each action, correct feedback enters a FIFO bank. Every non-oracle method observes the same bank of at most B earlier episodes and contributes exactly k=5 items to a common evidence-weighted action policy. A 24-step burn-in precedes 196 scored decisions.", "body"),
              research_table([
                  ["Experiment", "Grid", "Purpose"],
                  ["Mismatch", "alpha = 0, .25, .5, .75, 1; B=32", "primary interaction"],
                  ["Budget", "B = 8, 16, 32, 64; alpha in {0,1}", "capacity frontier"],
                  ["Drift", "changed rules = 0, .25, .5, 1", "staleness boundary"],
              ], [38*mm, 72*mm, 71*mm], font=7.3),
              Spacer(1, 5 * mm),
              box("<b>Retained evidence:</b> 204 configurations x 8 methods x 196 decisions = <b>319,872 unique rows</b>. All nine integrity invariants pass; both checkpoints and core evidence files are SHA-256 hashed.", PALE, BLUE, "body", 9), PageBreak()]

    # Page 4: primary results.
    story += [P("3  Primary result: a controlled reversal", "h1"),
              figure(ROOT / "artifacts/main/mismatch_accuracy.png", 181*mm, 99*mm),
              P("Figure 1. Mean held-out accuracy over 12 paired seeds at B=32 and k=5. The matched descriptive cross-encoder dominates at alignment, then collapses as topic separates from action utility; DIR remains above 86% across the intervention.", "caption"),
              research_table([
                  ["Paired contrast", "Estimate", "95% bootstrap CI"],
                  ["DIR - descriptive XE, alpha=0", "-6.5 pp", "[-8.1, -5.0]"],
                  ["DIR - descriptive XE, alpha=1", "+61.1 pp", "[+58.9, +63.2]"],
                  ["Difference-in-differences", "+67.7 pp", "[+65.5, +69.7]"],
                  ["DIR - semantic cosine, alpha=0", "+0.2 pp", "[-1.7, +2.1]"],
                  ["DIR - semantic cosine, alpha=1", "+61.6 pp", "[+59.5, +63.6]"],
              ], [91*mm, 35*mm, 55*mm], font=7.5),
              Spacer(1, 5 * mm),
              box("The aligned loss is scientifically valuable: it demonstrates that DIR is not merely a stronger generic text matcher. The learned descriptive objective is best when description predicts consequence. DIR becomes valuable specifically when that assumption fails.", PALE_RED, RED, "body", 9), PageBreak()]

    # Page 5: mechanisms.
    story += [P("4  Mechanism: the retrieved evidence changes", "h1"),
              figure(ROOT / "artifacts/main/retrieval_diagnostics.png", 181*mm, 92*mm),
              P("Figure 2. Seed-mean score correlations with true pair utility and shared latent rule. Error bars show across-seed uncertainty. Descriptive scores lose diagnostic value as the intervention breaks topic-rule coupling.", "caption"),
              research_table([
                  ["Regime", "Score", "Utility rho", "Rule rho", "Rule precision", "Action precision"],
                  ["alpha=0", "DIR", ".356", ".533", ".723", ".763"],
                  ["alpha=0", "Descriptive XE", ".370", ".569", ".725", ".771"],
                  ["alpha=0", "Semantic cosine", ".383", ".568", ".723", ".776"],
                  ["alpha=1", "DIR", ".317", ".489", ".630", ".682"],
                  ["alpha=1", "Descriptive XE", ".015", ".016", ".131", ".261"],
                  ["alpha=1", "Semantic cosine", ".022", ".026", ".134", ".260"],
              ], [24*mm, 42*mm, 27*mm, 25*mm, 31*mm, 32*mm], font=6.9),
              Spacer(1, 5 * mm),
              P("Interpretation", "h2"),
              P("At alpha=0, all three scores recover useful structure. At alpha=1, both descriptive scores become nearly uncorrelated with pair utility and rule identity. DIR retains substantial correlation and retrieves histories whose feedback actions transfer. This mediator pattern follows the proposed causal story rather than a generic classifier-quality explanation.", "body"),
              box("Matched capacity closes the learnable-vs-frozen objection. Held-out wording reduces direct template memorization. The remaining difference is intentional: DIR is trained on action-transfer labels, whereas the matched control is trained on descriptive labels.", PALE_TEAL, TEAL, "body", 9), PageBreak()]

    # Page 6: budget.
    story += [P("5  More memory cannot repair the wrong objective", "h1"),
              figure(ROOT / "artifacts/main/budget_frontier.png", 181*mm, 102*mm),
              P("Figure 3. Accuracy as persistent-bank capacity grows. All methods retain only five memories in runtime context. Oracle rises because a larger bank is more likely to contain transferable feedback.", "caption"),
              research_table([
                  ["Regime", "B", "Descriptive XE", "Semantic", "DIR", "Oracle"],
                  ["Aligned", "8", "69.7%", "47.3%", "54.1%", "89.5%"],
                  ["Aligned", "32", "98.9%", "92.2%", "92.3%", "100.0%"],
                  ["Aligned", "64", "99.9%", "98.7%", "98.8%", "100.0%"],
                  ["Mismatch", "8", "27.2%", "26.9%", "51.1%", "89.9%"],
                  ["Mismatch", "32", "26.1%", "25.7%", "87.2%", "100.0%"],
                  ["Mismatch", "64", "25.8%", "27.7%", "93.1%", "100.0%"],
              ], [32*mm, 15*mm, 39*mm, 31*mm, 31*mm, 33*mm], font=7.1),
              Spacer(1, 5 * mm),
              box("Under full mismatch, the candidate bank grows eightfold while descriptive retrieval remains near the 25% four-action chance level. DIR rises from 51.1% to 93.1%. Capacity is useful only when the ranking score can locate transferable evidence.", PALE_RED, RED, "body", 9), PageBreak()]

    # Page 7: drift.
    story += [P("6  Boundary condition: useful memories become stale", "h1"),
              P("A second intervention changes a fraction of convention-action mappings at mid-session. The first B=32 post-change decisions mix obsolete and current evidence; late performance is measured after the bank has refilled.", "body"),
              figure(ROOT / "artifacts/main/drift_boundary.png", 181*mm, 95*mm),
              P("Figure 4. Early and late accuracy after rule drift. Temporal DIR uses tau=8 selected only on development seeds.", "caption"),
              research_table([
                  ["Changed rules", "DIR early", "Temporal early", "DIR late", "Temporal late"],
                  ["25%", "82.8%", "70.3%", "89.5%", "74.4%"],
                  ["50%", "65.6%", "67.4%", "88.4%", "75.1%"],
                  ["100%", "44.5%", "56.0%", "88.4%", "71.4%"],
              ], [40*mm, 35*mm, 36*mm, 35*mm, 35*mm], font=7.5),
              Spacer(1, 5 * mm),
              P("Complete drift contrasts", "h2"),
              research_table([
                  ["Contrast, first 32 post-drift decisions", "Estimate", "95% CI"],
                  ["Temporal DIR - DIR", "+11.5 pp", "[+6.5, +17.2]"],
                  ["DIR - recency", "+10.7 pp", "[+3.4, +18.0]"],
              ], [91*mm, 35*mm, 55*mm], font=7.4),
              Spacer(1, 5 * mm),
              box("Time decay helps only under severe early drift. It harms at 25% drift and remains worse after new evidence fills the bank. The next design should gate staleness by an inferred regime-change signal, not penalize age unconditionally.", PALE_TEAL, TEAL, "body", 9), PageBreak()]

    # Page 8: implications, limitations, reproducibility.
    story += [Spacer(1, 10 * mm), P("7  What should a lifelong agent remember?", "h1"),
              research_table([
                  ["Design principle", "Evidence from this study"],
                  ["Separate descriptive and decision relevance", "Their ranking reverses under controlled mismatch."],
                  ["Store provenance-rich feedback", "Action transfer, source regime, and age all matter."],
                  ["Use an adaptive mixture", "Descriptive retrieval wins when aligned; DIR wins when decoupled."],
                  ["Gate recency by drift evidence", "Universal decay harms mild and late regimes."],
                  ["Evaluate interactions, not only averages", "A single aggregate benchmark can hide objective mismatch."],
              ], [58*mm, 123*mm], font=7.4),
              P("Limitations and non-claims", "h2"),
              P("The environment is synthetic, language is templated, feedback is immediate and correct, and the action space contains four tools. A fixed aggregator isolates retrieval rather than testing a full generative planner. Training and evaluation differ lexically but share an ontology. Twelve seeds resolve the large interaction but not tiny effects. No production drift detector, privacy defense, or latency benchmark is supplied. This identifies a controlled failure mode, not universal superiority in open-world assistants.", "body"),
              P("Reproducible artifact", "h2"),
              research_table([
                  ["Asset", "Retained evidence"],
                  ["Protocol", "configs/main.json and PROTOCOL.md"],
                  ["Models", "both checkpoints and training histories"],
                  ["Outcomes", "319,872 rows plus seed-level summaries"],
                  ["Inference", "eight paired contrasts, 10,000 bootstrap draws"],
                  ["Integrity", "nine passing invariants and SHA-256 hashes"],
                  ["Runtime", "18.0 min, RTX 4070 Ti SUPER, PyTorch 2.5.1+cu121"],
              ], [44*mm, 137*mm], font=7.1),
              Spacer(1, 5 * mm),
              box("<b>Conclusion.</b> Similarity is useful only while the geometry of description tracks the geometry of consequence. Lifelong memory should be utility-aware, provenance-preserving, and explicitly conditional on the current regime.", PALE_RED, RED, "callout", 10),
              P("Selected references", "h2"),
              P("1. Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.", "ref"),
              P("2. Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP.", "ref"),
              P("3. Bifet and Gavalda (2007). Learning from Time-Changing Data with Adaptive Windowing. SDM. Full references and claim-to-evidence map are retained in REPORT.md.", "ref")]

    doc.build(story)
    print(OUT)


if __name__ == "__main__":
    build()
