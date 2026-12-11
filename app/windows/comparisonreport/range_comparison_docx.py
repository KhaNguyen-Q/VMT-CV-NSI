"""Engineering-report Word documents for range-export comparisons.

Reporting: range-export comparison report layout — SONIK QA Vision Tool

Behaviour:
    Writes the internal engineering report and the client summary for a
    range-export comparison: verdict and reason first, identification table,
    one results table per analysis level, flagged points, coverage and a
    methods appendix. Presentation only: every number comes from the scored
    results, level roll-ups and tidy CSV rows built by
    comparisonreport.range_comparison_report.
Implementation:
    save_range_reports(path, client_path, ...) builds two docx.Document files
    with _build_internal / _build_client; _verdict_reasons turns the level
    roll-ups into sentences; _flagged_points picks the largest deviations among
    the outside-range rows; _add_methods_appendix reads its constants from
    analysis.comparator so the appendix cannot drift from the scoring code.
References:
    - python-docx: https://python-docx.readthedocs.io/en/latest/
See: docs/Statanalysisdoc.md (comparison reports)
"""

import datetime
import os
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

try:
    from analysis.comparator import (
        EXPECTED_OUTSIDE_RATE,
        FAIL_P_VALUE,
        LEVEL_VERDICT_ORDER,
        MAX_CLUSTER_ICC,
        MAX_INCONCLUSIVE_SHARE,
        MIN_POPULATION_DEVICES,
        MIN_POPULATION_VALUES,
        RANGE_METHOD_LABELS,
        REVIEW_P_VALUE,
    )
except ModuleNotFoundError:
    from app.analysis.comparator import (
        EXPECTED_OUTSIDE_RATE,
        FAIL_P_VALUE,
        LEVEL_VERDICT_ORDER,
        MAX_CLUSTER_ICC,
        MAX_INCONCLUSIVE_SHARE,
        MIN_POPULATION_DEVICES,
        MIN_POPULATION_VALUES,
        RANGE_METHOD_LABELS,
        REVIEW_P_VALUE,
    )

MAX_FLAGGED_POINTS_PER_LEVEL = 15
"""Rows listed per analysis level in the flagged-points table (largest SD first)."""

_VERDICT_FILL = {
    "NORMAL": "D9EAD3",
    "WARNING": "FFF2CC",
    "REVIEW": "FCE5CD",
    "FAIL CANDIDATE": "F4CCCC",
    "INCONCLUSIVE": "D9D9D9",
}
_VERDICT_COLOR = {
    "NORMAL": "#38761D",
    "REVIEW": "#B45F06",
    "INCONCLUSIVE": "#666666",
    "FAIL CANDIDATE": "#990000",
}
_HEADER_FILL = "1F3864"
_BAND_FILL = "F2F2F2"
_BODY_FONT = "Calibri"
_LEVEL_POPULATIONS = {
    "Phase-level": "Pooled cycles and vibration summaries, all baseline devices",
    "Device-level": "Device means, one per baseline device",
    "Device-variability": "Within-device spreads, one per baseline device",
}
_SEVERITIES = ("NORMAL", "WARNING", "REVIEW", "FAIL CANDIDATE", "INCONCLUSIVE")


# --- low-level docx helpers -------------------------------------------------


def _shade(cell, fill):
    properties = cell._tc.get_or_add_tcPr()
    for existing in properties.findall(qn("w:shd")):
        properties.remove(existing)
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    properties.append(shading)


def _cell_margins(table, top=40, bottom=40, left=70, right=70):
    properties = table._tbl.tblPr
    margins = OxmlElement("w:tblCellMar")
    for side, value in (
        ("top", top), ("left", left), ("bottom", bottom), ("right", right)
    ):
        element = OxmlElement(f"w:{side}")
        element.set(qn("w:w"), str(value))
        element.set(qn("w:type"), "dxa")
        margins.append(element)
    properties.append(margins)


def _borders(table, color="A6A6A6", size=4):
    properties = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{side}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), str(size))
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)
        borders.append(element)
    properties.append(borders)


def _fix_widths(table, widths):
    """Fixed layout with explicit grid widths (Word and LibreOffice honour it)."""
    properties = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    properties.append(layout)
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Inches(width)


def _repeat_header(row):
    properties = row._tr.get_or_add_trPr()
    properties.append(OxmlElement("w:tblHeader"))


def _keep_row_together(row):
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def _write_cell(cell, text, size=8.5, bold=False, color=None, align=None):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.space_before = Pt(0)
    if align is not None:
        paragraph.alignment = align
    run = paragraph.add_run("" if text is None else str(text))
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def _table(document, headers, rows, widths, size=8.5, align=None,
           verdict_columns=(), keep_with_next=False):
    """Bordered table with a repeating header row and fixed column widths."""
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _borders(table)
    _cell_margins(table)
    align = align or [None] * len(headers)
    for cell, text, width in zip(table.rows[0].cells, headers, widths):
        _write_cell(cell, text, size, bold=True, color="FFFFFF",
                    align=WD_ALIGN_PARAGRAPH.CENTER)
        _shade(cell, _HEADER_FILL)
        cell.width = Inches(width)
    _repeat_header(table.rows[0])
    for row in rows:
        cells = table.add_row().cells
        _keep_row_together(table.rows[-1])
        for index, (cell, text, width) in enumerate(zip(cells, row, widths)):
            cell.width = Inches(width)
            is_verdict = index in verdict_columns and str(text) in _VERDICT_FILL
            _write_cell(cell, text, size, bold=is_verdict, align=align[index])
            if is_verdict:
                _shade(cell, _VERDICT_FILL[str(text)])
    _fix_widths(table, widths)
    if keep_with_next:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True
    return table


def _paragraph(document, text="", size=None, bold=False, italic=False,
               space_after=4, style=None, keep_with_next=False, align=None):
    paragraph = document.add_paragraph(style=style)
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.keep_with_next = keep_with_next
    if align is not None:
        paragraph.alignment = align
    if text:
        run = paragraph.add_run(text)
        run.bold = bold
        run.italic = italic
        if size:
            run.font.size = Pt(size)
    return paragraph


def _labelled(document, label, text, size=None, style=None, space_after=3):
    paragraph = _paragraph(document, style=style, space_after=space_after)
    head = paragraph.add_run(label)
    head.bold = True
    body = paragraph.add_run(text)
    if size:
        head.font.size = Pt(size)
        body.font.size = Pt(size)
    return paragraph


def _caption(document, text, keep_with_next=True):
    paragraph = _paragraph(
        document, text, size=8.5, italic=True, space_after=4,
        keep_with_next=keep_with_next,
    )
    return paragraph


def _heading(document, text, level=1):
    heading = document.add_heading(text, level=level)
    heading.paragraph_format.keep_with_next = True
    heading.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    heading.paragraph_format.space_after = Pt(4)
    return heading


def _field(paragraph, instruction, size=8):
    run = paragraph.add_run()
    run.font.size = Pt(size)
    for kind, text in (("begin", None), (None, instruction), ("end", None)):
        if kind:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        else:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        run._r.append(element)


def _style_document(document, header_text, footer_text):
    section = document.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.left_margin = section.right_margin = Inches(0.8)
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.8)
    normal = document.styles["Normal"]
    normal.font.name = _BODY_FONT
    normal.font.size = Pt(10)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), _BODY_FONT)
    for name, size in (("Heading 1", 14), ("Heading 2", 11.5), ("Title", 20)):
        style = document.styles[name]
        style.font.name = _BODY_FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(_HEADER_FILL)
        fonts = style.element.rPr.rFonts
        for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            if fonts.get(qn(f"w:{attribute}")) is not None:
                del fonts.attrib[qn(f"w:{attribute}")]
        fonts.set(qn("w:ascii"), _BODY_FONT)
        fonts.set(qn("w:hAnsi"), _BODY_FONT)
    for name in ("Header", "Footer"):
        document.styles[name].font.size = Pt(8)
    header = section.header.paragraphs[0]
    header.text = header_text
    header.runs[0].font.size = Pt(8)
    header.runs[0].font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run(footer_text + "  |  Page ")
    run.font.size = Pt(8)
    _field(footer, "PAGE")
    run = footer.add_run(" of ")
    run.font.size = Pt(8)
    _field(footer, "NUMPAGES")


# --- content derivation -----------------------------------------------------


def _method_label(summaries):
    for summary in summaries:
        method = summary["level"]["method"]
        return _pretty(RANGE_METHOD_LABELS.get(method, method))
    return ""


def _pretty(text):
    return text.replace("+/-", "±")


def _rate(value, digits=1):
    return "—" if value is None else f"{value:.{digits}%}"


def _p_text(level):
    if level["p_value"] is None:
        return "—"
    p_value = level["p_value"]
    return "<0.001" if p_value < 0.001 else f"{p_value:.3f}"


def _level_outside_sentence(level, internal=True):
    method = _pretty(RANGE_METHOD_LABELS.get(level["method"], level["method"]))
    test = f"; {level['test']} p = {_p_text(level)}" if internal else ""
    return (
        f"{level['outside']} of {level['scored']} values outside {method} "
        f"({_rate(level['outside_rate'])} observed vs "
        f"{_rate(level['expected_rate'], 2)} expected{test})"
    )


def _short_reasons(level, limit=2, internal=True):
    """Inconclusive reasons, device-count ones first, at most `limit` listed."""
    reasons = sorted(
        level["inconclusive_reasons"], key=lambda text: ("device" not in text, text)
    )
    shown = " ".join(reasons[:limit])
    if len(reasons) > limit:
        shown += f" (+{len(reasons) - limit} more"
        shown += "; see section 5)." if internal else ")."
    return shown or "Too few values could be scored."


def _verdict_reasons(assessment, summaries, internal=True):
    """Sentences explaining the overall verdict, driven by the levels at it."""
    drivers = [s for s in summaries if s["level"]["verdict"] == assessment]
    if not drivers:
        return ["No analysis level could be evaluated."]
    if assessment == "NORMAL":
        return [
            "All analysis levels have an outside-range rate consistent with the "
            "baseline population: "
            + "; ".join(
                f"{s['analysis']} {s['level']['outside']}/{s['level']['scored']}"
                f" ({_rate(s['level']['outside_rate'])} vs "
                f"{_rate(s['level']['expected_rate'], 2)} expected)"
                for s in summaries
            )
            + "."
        ]
    reasons = []
    for summary in drivers:
        level = summary["level"]
        if assessment == "INCONCLUSIVE":
            reasons.append(
                f"{summary['analysis']} is INCONCLUSIVE: "
                f"{_short_reasons(level, internal=internal)} "
                f"{level['inconclusive']} of {level['checked']} points "
                f"could not be scored."
            )
        else:
            reasons.append(
                f"{summary['analysis']} is {assessment}: "
                f"{_level_outside_sentence(level, internal)}."
            )
    others = [s for s in summaries if s["level"]["verdict"] != assessment]
    if others:
        reasons.append(
            "Other levels: "
            + "; ".join(f"{s['analysis']} {s['level']['verdict']}" for s in others)
            + "."
        )
    return reasons


def _coverage_line(coverage, summaries, rows, internal=True):
    scored = sum(summary["level"]["scored"] for summary in summaries)
    checked = sum(summary["level"]["checked"] for summary in summaries)
    inconclusive = sum(summary["level"]["inconclusive"] for summary in summaries)
    text = (
        f"{scored} of {checked} comparison values were scored; "
        f"{inconclusive} were INCONCLUSIVE"
    )
    if inconclusive and internal:
        text += " (reasons in section 5)"
    text += "."
    if coverage:
        membership = "; ".join(
            f"device {device} {'is' if inside else 'is not'} in the baseline"
            for device, inside in coverage["comparison_device_in_baseline"].items()
        )
        text += (
            f" The baseline holds {coverage['baseline_devices']} "
            f"device{'' if coverage['baseline_devices'] == 1 else 's'} "
            f"({coverage['minimum_devices']} required for a conclusive result"
            f"{'; ' + membership if membership else ''}; FPS group "
            f"{coverage['fps_group']})."
        )
    else:
        text += " Baseline coverage could not be read."
    return text


def _is_outside(row):
    return row["Inside range"] == "no"


def _format_number(value):
    if value in (None, ""):
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != 0 and (abs(number) >= 1e5 or abs(number) < 1e-3):
        return f"{number:.3g}"
    return f"{number:.4g}"


def _flagged_points(rows, summaries):
    """Per level: (label, total outside, shown rows) largest |SD| first."""
    flagged = []
    for summary in summaries:
        label = summary["analysis"]
        outside = [r for r in rows if r["Analysis level"] == label and _is_outside(r)]
        outside.sort(
            key=lambda r: -(float(r["Deviation (SD)"]) if r["Deviation (SD)"] not in ("", None) else 0.0)
        )
        flagged.append(
            (label, summary["level"]["scored"], len(outside),
             outside[:MAX_FLAGGED_POINTS_PER_LEVEL])
        )
    return flagged


def _phase_breakdown(rows, summaries):
    phases = sorted({str(r["Phase"]) for r in rows})
    table = []
    for summary in summaries:
        label = summary["analysis"]
        entry = [label]
        level_rows = [r for r in rows if r["Analysis level"] == label]
        for phase in phases:
            scored = [
                r for r in level_rows
                if str(r["Phase"]) == phase and r["Inside range"] in ("yes", "no")
            ]
            outside = sum(_is_outside(r) for r in scored)
            entry.append(
                f"{outside}/{len(scored)} ({outside / len(scored):.1%})"
                if scored else "—"
            )
        table.append(entry)
    return phases, table


def _reference_n_text(rows, label):
    values = []
    for row in rows:
        if row["Analysis level"] == label and row["Reference n"] not in ("", None):
            values.append(int(float(row["Reference n"])))
    if not values:
        return "—"
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def _outside_rate_figure(summaries):
    """Compact observed vs expected outside-rate bars, one per level."""
    figure = Figure(figsize=(6.6, 0.7 + 0.27 * len(summaries)), dpi=200)
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111)
    labels = [s["analysis"] for s in summaries][::-1]
    observed = [
        (s["level"]["outside_rate"] or 0.0) * 100 for s in summaries
    ][::-1]
    expected = [s["level"]["expected_rate"] * 100 for s in summaries][::-1]
    colors = [
        _VERDICT_COLOR.get(s["level"]["verdict"], "#666666") for s in summaries
    ][::-1]
    positions = range(len(labels))
    axis.barh(positions, observed, height=0.5, color=colors, label="Observed")
    axis.scatter(
        expected, positions, marker="|", s=420, color="black", linewidths=2,
        label="Expected", zorder=3,
    )
    for position, value in zip(positions, observed):
        axis.text(value, position, f" {value:.1f}%", va="center", fontsize=7)
    axis.set_yticks(list(positions))
    axis.set_yticklabels(labels, fontsize=8)
    axis.set_xlabel("Values outside the acceptance range (%)", fontsize=8)
    axis.tick_params(axis="x", labelsize=7)
    axis.set_xlim(0, max([*observed, *expected, 1.0]) * 1.25)
    axis.legend(fontsize=7, loc="upper right", frameon=False)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    buffer = BytesIO()
    figure.savefig(buffer, format="png")
    buffer.seek(0)
    return buffer


# --- sections ---------------------------------------------------------------


def _verdict_banner(document, assessment):
    table = document.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _borders(table, color="7F7F7F", size=8)
    _cell_margins(table, top=90, bottom=90, left=120, right=120)
    left, right = table.rows[0].cells
    left.width, right.width = Inches(2.6), Inches(4.3)
    _write_cell(left, "OVERALL ASSESSMENT", size=10, bold=True)
    _write_cell(right, assessment, size=16, bold=True,
                align=WD_ALIGN_PARAGRAPH.CENTER)
    _shade(left, _BAND_FILL)
    _shade(right, _VERDICT_FILL.get(assessment, "FFFFFF"))
    _fix_widths(table, (2.6, 4.3))
    _paragraph(document, space_after=2)


def _identification(document, wide, narrow):
    """Key facts grid: full-width rows for long entries, then two per row."""
    table = document.add_table(rows=0, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _borders(table)
    _cell_margins(table)
    widths = (1.2, 2.25, 1.2, 2.25)
    for label, value in wide:
        cells = table.add_row().cells
        _keep_row_together(table.rows[-1])
        _write_cell(cells[0], label, size=8.5, bold=True)
        _shade(cells[0], _BAND_FILL)
        merged = cells[1].merge(cells[3])
        _write_cell(merged, value or "—", size=8.5)
    for index in range(0, len(narrow), 2):
        pair = list(narrow[index:index + 2])
        pair += [("", "")] * (2 - len(pair))
        cells = table.add_row().cells
        _keep_row_together(table.rows[-1])
        for offset, (label, value) in enumerate(pair):
            _write_cell(cells[2 * offset], label, size=8.5, bold=True)
            _write_cell(cells[2 * offset + 1], value or "—" if label else "", size=8.5)
            if label:
                _shade(cells[2 * offset], _BAND_FILL)
    _fix_widths(table, widths)
    return table


def _identification_details(context):
    """(full-width rows, paired rows) of (label, value) for the key facts grid."""
    metadata = context["metadata"]
    run_info = context["run_info"]
    thresholds = context["thresholds"]
    wide = [
        ("Baseline", context["baseline_name"]),
        ("Comparison file", context["compare_name"]),
    ]
    narrow = [
        ("Device", run_info.get("Comparison device number(s)")
         or metadata.get("Device number", "")),
        ("Treatment profile", metadata.get("Treatment profile", "")),
        ("FPS", run_info.get("Comparison FPS") or metadata.get("FPS") or ""),
        ("Acceptance range", context["method_label"]),
        ("Report date", metadata.get("Date") or context["generated_on"]),
        ("Baseline devices", str(context["coverage"]["baseline_devices"])
         if context["coverage"] else ""),
        ("Client", metadata.get("Client Name") or metadata.get("Client name", "")),
        ("Camera", metadata.get("Camera", "")),
    ]
    if thresholds:
        wide.append(
            (
                "Point severity bands",
                f"NORMAL < {thresholds[0]:g} SD ≤ WARNING < {thresholds[1]:g} SD "
                f"≤ REVIEW ≤ {thresholds[2]:g} SD < FAIL CANDIDATE",
            )
        )
    kept = [(label, value) for label, value in narrow if value or label == "Device"]
    return wide, kept


def _levels_table(document, context, client_facing):
    summaries = context["summaries"]
    rows = context["rows"]
    if client_facing:
        headers = ("Analysis level", "Values scored", "Outside range",
                   "Expected", "Verdict")
        widths = (2.0, 1.1, 1.3, 1.1, 1.4)
        body = [
            (
                s["analysis"], s["level"]["scored"],
                f"{s['level']['outside']} ({_rate(s['level']['outside_rate'])})",
                _rate(s["level"]["expected_rate"], 1), s["level"]["verdict"],
            )
            for s in summaries
        ]
        _table(
            document, headers, body, widths, size=9,
            align=[None, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
                   WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
            verdict_columns=(4,),
        )
        return
    headers = ("Analysis level", "Compared against", "Ref. n", "Scored",
               "Outside", "Observed", "Expected", "p-value", "Verdict")
    widths = (0.95, 1.55, 0.5, 0.55, 0.55, 0.6, 0.6, 0.55, 0.95)
    center = WD_ALIGN_PARAGRAPH.CENTER
    body = [
        (
            s["analysis"], _LEVEL_POPULATIONS.get(s["analysis"], ""),
            _reference_n_text(rows, s["analysis"]), s["level"]["scored"],
            s["level"]["outside"], _rate(s["level"]["outside_rate"]),
            _rate(s["level"]["expected_rate"], 2), _p_text(s["level"]),
            s["level"]["verdict"],
        )
        for s in summaries
    ]
    _table(
        document, headers, body, widths, size=8,
        align=[None, None, center, center, center, center, center, center, center],
        verdict_columns=(8,),
    )


def _phase_table(document, context):
    phases, body = _phase_breakdown(context["rows"], context["summaries"])
    if not phases:
        return
    widths = [1.5] + [(6.9 - 1.5) / len(phases)] * len(phases)
    _table(
        document, ("Analysis level", *phases), body, widths, size=8.5,
        align=[None] + [WD_ALIGN_PARAGRAPH.CENTER] * len(phases),
    )


def _flagged_table(document, context):
    flagged = _flagged_points(context["rows"], context["summaries"])
    headers = ("Phase", "Vibration", "Cycle", "Measurement", "Unit",
               "Observed", "Acceptable range", "Dev. (SD)", "Severity")
    widths = (0.55, 0.8, 0.45, 1.55, 0.4, 0.7, 1.05, 0.5, 0.9)
    center = WD_ALIGN_PARAGRAPH.CENTER
    align = [None, None, center, None, center, center, center, center, center]
    for label, scored, total, shown in flagged:
        _heading(document, f"{label}", level=2)
        if not scored:
            _paragraph(
                document, "No value could be scored at this level (see section 5).",
                space_after=4,
            )
            continue
        if not total:
            _paragraph(
                document, "No scored value lies outside the acceptance range.",
                space_after=4,
            )
            continue
        note = (
            f"{total} value{'s' if total != 1 else ''} outside the acceptance range"
        )
        if total > len(shown):
            note += (
                f"; the {len(shown)} largest deviations are listed. Filter "
                "the companion CSV on Inside range = no for the full list"
            )
        _caption(document, note + ".")
        body = [
            (
                r["Phase"], r["Vibration"], r["Cycle #"] or "—",
                r["Measurement"], r["Unit"] or "—",
                _format_number(r["Observed"]),
                f"{_format_number(r['Range low'])} to "
                f"{_format_number(r['Range high'])}",
                _format_number(r["Deviation (SD)"]), r["Severity"],
            )
            for r in shown
        ]
        _table(document, headers, body, widths, size=8, align=align,
               verdict_columns=(8,))
        _paragraph(document, space_after=2)


def _inconclusive_table(document, context):
    rows = context["rows"]
    grouped = {}
    for row in rows:
        if row["Severity"] != "INCONCLUSIVE":
            continue
        key = (row["Analysis level"], row["Note"] or "No note recorded.")
        grouped[key] = grouped.get(key, 0) + 1
    if not grouped:
        _paragraph(document, "No comparison value was INCONCLUSIVE.", space_after=4)
        return
    body = [(level, note, count) for (level, note), count in sorted(grouped.items())]
    _table(
        document, ("Analysis level", "Reason", "Points"), body,
        (1.4, 4.7, 0.8), size=8.5,
        align=[None, None, WD_ALIGN_PARAGRAPH.CENTER],
    )


def _limitations(document):
    for text in (
        "Verdicts are statistical signals comparing this recording with the "
        "known-good baseline population. They are not validated tolerances "
        "and not a final pass/fail determination.",
        "Each level is judged by how many of its values fall outside the "
        "selected acceptance range compared with the share expected for a "
        "member of the baseline population. A low outside-range rate is never "
        "flagged.",
    ):
        _paragraph(document, text, space_after=3, style="List Bullet")


def _add_methods_appendix(document, context):
    thresholds = context["thresholds"] or (1.0, 2.0, 3.0)
    warning, review, failure = thresholds
    _heading(document, "Appendix A — How the reported numbers are calculated", 1)
    _paragraph(
        document,
        "This appendix summarises what the application does when it scores a "
        "comparison file. It describes the code in app/analysis/comparator.py "
        "and app/analysis/runner.py; the constants quoted are those the "
        "application used for this report.",
        space_after=4,
    )

    _heading(document, "A.1 Analysis levels and reference populations", 2)
    _table(
        document,
        ("Level", "Value from the comparison file", "Compared against", "Min. ref."),
        (
            (
                "Phase-level",
                "Each cycle (Cycle Detail rows) and each vibration summary "
                "(Phase Summary rows), per phase and measurement.",
                "All cycles, or all vibration summaries, of the same phase "
                "pooled over every baseline device.",
                f"{MIN_POPULATION_VALUES} values",
            ),
            (
                "Device-level",
                "The device's mean over its vibrations (one value per phase "
                "and measurement).",
                "The population of device means: one mean per baseline device.",
                f"{MIN_POPULATION_DEVICES} devices",
            ),
            (
                "Device-variability",
                "SD, CV%, IQR and Range of the device's vibration summaries "
                "(needs at least 2 vibrations).",
                "The population of the same spread statistic: one per "
                "baseline device (repeatability).",
                f"{MIN_POPULATION_DEVICES} devices",
            ),
        ),
        (1.2, 2.4, 2.4, 0.9), size=8.5,
    )
    _paragraph(document, space_after=2)
    _paragraph(
        document,
        "Cycle Start and Cycle End are reported as columns in the CSV but are "
        "not scored. Cycle Count is scored once per vibration (Phase Summary "
        "rows), not once per cycle. The comparison device's own data are part "
        "of the reference population when the device is in the baseline.",
        space_after=4,
    )

    _heading(document, "A.2 Reference statistics", 2)
    _paragraph(
        document,
        "For each reference population the baseline stores n, mean, SD and "
        "percentiles (linear interpolation, numpy default). Scoring always "
        "uses the sample SD, s = sqrt(Σ(x − mean)² / (n − 1)). The device-level "
        "and device-variability baseline tables are stored with the "
        "population SD (divisor n); the comparator converts it to the sample "
        "SD by multiplying by sqrt(n / (n − 1)).",
        space_after=4,
    )

    _heading(document, "A.3 Acceptance ranges and the inside-range rule", 2)
    _table(
        document,
        ("Method", "Lower and upper limit", "Expected share outside"),
        (
            (_pretty(RANGE_METHOD_LABELS["1sd"]), "mean − 1·s  to  mean + 1·s",
             _rate(EXPECTED_OUTSIDE_RATE["1sd"], 2)),
            (_pretty(RANGE_METHOD_LABELS["2sd"]), "mean − 2·s  to  mean + 2·s",
             _rate(EXPECTED_OUTSIDE_RATE["2sd"], 2)),
            (RANGE_METHOD_LABELS["p5_p95"], "5th percentile  to  95th percentile",
             _rate(EXPECTED_OUTSIDE_RATE["p5_p95"], 2)),
        ),
        (1.8, 3.2, 1.9), size=8.5,
        align=[None, None, WD_ALIGN_PARAGRAPH.CENTER],
    )
    _paragraph(document, space_after=2)
    _paragraph(
        document,
        "A value is inside the range when lower ≤ value ≤ upper (limits "
        "included); otherwise it is outside, on either side. The P05–P95 "
        "share is exact by construction; the SD shares assume a normal "
        "distribution. The selected method for this report is "
        f"{context['method_label']}.",
        space_after=4,
    )

    _heading(document, "A.4 Deviation (SD) and point severity", 2)
    _paragraph(
        document,
        "Deviation (SD) = |observed − mean| / s. If s = 0 the value is NORMAL "
        "when it equals the mean and INCONCLUSIVE otherwise. Each point also "
        f"gets a severity band: NORMAL below {warning:g} SD, WARNING from "
        f"{warning:g} to below {review:g} SD, REVIEW from {review:g} to "
        f"{failure:g} SD, FAIL CANDIDATE above {failure:g} SD (limits are the "
        "comparison settings stored in the baseline). A point is INCONCLUSIVE "
        "when the observed value or the reference is missing, or the "
        "reference holds fewer values or devices than the minimum above. The "
        "bands describe individual points in the CSV; they do not set the "
        "level verdict. Numbers in this report are shown to 4 significant "
        "figures; the companion CSV keeps 6.",
        space_after=4,
    )

    _heading(document, "A.5 Level verdict: outside-rate test", 2)
    _paragraph(
        document,
        "For a level, N is the number of scored points and k the number "
        "outside the range. With p0 the expected share outside (A.3), the "
        "report computes the one-sided p-value P(X ≥ k), where X follows a "
        "beta-binomial distribution with N trials, mean p0 and intraclass "
        "correlation ρ. Points from one device are correlated (cycles share a "
        "device offset; amplitude, peak-to-peak and the peaks move together), "
        "so ρ is estimated by scoring every baseline device the same way and "
        "taking the ANOVA intraclass correlation of the outside-range "
        f"indicator (capped at {MAX_CLUSTER_ICC:g}). With ρ = 0 the test is the "
        "plain binomial. Only an outside-range rate higher than expected is "
        "flagged; a lower rate is not.",
        space_after=3,
    )
    _table(
        document,
        ("Result", "Rule"),
        (
            ("FAIL CANDIDATE", f"p < {FAIL_P_VALUE:g}"),
            ("REVIEW", f"p < {REVIEW_P_VALUE:g}"),
            ("NORMAL", f"p ≥ {REVIEW_P_VALUE:g}"),
            (
                "INCONCLUSIVE",
                "No scored points; or more than "
                f"{MAX_INCONCLUSIVE_SHARE:.0%} of the level's points are "
                f"INCONCLUSIVE; or fewer than {MIN_POPULATION_DEVICES} "
                "baseline devices (ρ cannot be estimated).",
            ),
        ),
        (1.5, 5.4), size=8.5, verdict_columns=(0,),
    )
    _paragraph(document, space_after=2)

    _heading(document, "A.6 Overall assessment", 2)
    _paragraph(
        document,
        "The overall assessment is the worst level verdict in the order "
        + " < ".join(LEVEL_VERDICT_ORDER)
        + ". INCONCLUSIVE therefore outranks REVIEW: a level that cannot be "
        "evaluated is not allowed to hide behind a passing one. Verdicts are "
        "statistical signals, not validated tolerances.",
        space_after=4,
    )


# --- documents --------------------------------------------------------------


def _context(baseline_name, compare_name, metadata, assessment, summaries,
             csv_rows, coverage, run_info, generated_on):
    settings = next(
        (s["comparison_settings"] for s in summaries if s.get("comparison_settings")),
        {},
    )
    thresholds = (
        tuple(float(settings[name]) for name in ("warning_sd", "review_sd", "failure_sd"))
        if all(name in settings for name in ("warning_sd", "review_sd", "failure_sd"))
        else None
    )
    return {
        "baseline_name": baseline_name,
        "compare_name": compare_name,
        "metadata": metadata,
        "assessment": assessment,
        "summaries": summaries,
        "rows": csv_rows,
        "coverage": coverage,
        "run_info": run_info or {},
        "thresholds": thresholds,
        "method_label": _method_label(summaries),
        "generated_on": generated_on,
    }


def _build_internal(context):
    document = Document()
    _style_document(
        document,
        f"NSI comparison report — device "
        f"{context['run_info'].get('Comparison device number(s)', '')}".rstrip(),
        "Internal engineering report",
    )
    title = document.add_paragraph(style="Title")
    title.add_run("NSI Comparison Report")
    _paragraph(
        document,
        "Engineering report: comparison of one recording against a "
        "known-good baseline population",
        size=10, space_after=2,
    )

    _heading(document, "1. Summary", 1)
    _verdict_banner(document, context["assessment"])
    for reason in _verdict_reasons(context["assessment"], context["summaries"]):
        _paragraph(document, reason, space_after=3, style="List Bullet")
    _labelled(
        document, "Coverage: ",
        _coverage_line(context["coverage"], context["summaries"], context["rows"]),
        space_after=3,
    )

    _heading(document, "2. Test identification", 1)
    _identification(document, *_identification_details(context))
    _paragraph(document, space_after=2)
    traceability = [
        ("Comparator baseline config", context["metadata"].get("Comparator baseline")),
        ("Comparison CSV", context["metadata"].get("Comparison CSV")),
    ]
    for label, value in traceability:
        if value:
            _labelled(document, f"{label}: ", str(value), size=7.5, space_after=1)

    _heading(document, "3. Results by analysis level", 1)
    _caption(document, "Table 1 — Level verdicts (outside-range rate vs expected rate).")
    _levels_table(document, context, False)
    _paragraph(document, space_after=2)
    document.add_picture(_outside_rate_figure(context["summaries"]), width=Inches(5.6))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.paragraphs[-1].paragraph_format.keep_with_next = True
    _caption(
        document, "Figure 1 — Observed vs expected share of values outside the range.",
        keep_with_next=False,
    )
    _caption(document, "Table 2 — Values outside the acceptance range by phase (outside/scored).")
    _phase_table(document, context)
    _paragraph(document, space_after=2)

    _heading(document, "4. Flagged points", 1)
    _paragraph(
        document,
        "Values outside the acceptance range, largest deviation first. "
        "Deviation (SD) is the distance from the reference mean in sample SDs.",
        space_after=3,
    )
    _flagged_table(document, context)

    _heading(document, "5. Coverage and inconclusive points", 1)
    _paragraph(
        document,
        _coverage_line(context["coverage"], context["summaries"], context["rows"]),
        space_after=3,
    )
    _inconclusive_table(document, context)

    _heading(document, "6. Conclusion and limitations", 1)
    _paragraph(
        document,
        f"Overall assessment: {context['assessment']}.",
        bold=True, space_after=3, keep_with_next=True,
    )
    _limitations(document)

    document.add_page_break()
    _add_methods_appendix(document, context)
    return document


def _build_client(context):
    document = Document()
    _style_document(
        document, "NSI comparison report — client summary",
        "Client summary",
    )
    title = document.add_paragraph(style="Title")
    title.add_run("NSI Client Report")
    _heading(document, "1. Summary", 1)
    _verdict_banner(document, context["assessment"])
    for reason in _verdict_reasons(
        context["assessment"], context["summaries"], internal=False
    ):
        _paragraph(document, reason, space_after=3, style="List Bullet")
    _labelled(
        document, "Coverage: ",
        _coverage_line(
            context["coverage"], context["summaries"], context["rows"],
            internal=False,
        ),
        space_after=3,
    )
    _heading(document, "2. Test identification", 1)
    wide, narrow = _identification_details(context)
    _identification(document, wide[:2], narrow)
    _paragraph(document, space_after=2)
    _heading(document, "3. Results by analysis level", 1)
    _levels_table(document, context, True)
    _paragraph(document, space_after=2)
    _heading(document, "4. Conclusion", 1)
    _limitations(document)
    closing = _paragraph(
        document,
        "Thank you for completing this quality assurance assessment. We "
        "appreciate your time and attention to the testing process.",
        space_after=0, align=WD_ALIGN_PARAGRAPH.CENTER,
    )
    closing.paragraph_format.space_before = Pt(10)
    return document


def save_range_reports(
    path, client_path, baseline_name, compare_name, report_metadata,
    assessment, output_summaries, csv_rows, coverage=None, run_info=None,
    generated_on=None,
):
    """Write the internal engineering report and the client summary."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    context = _context(
        baseline_name, compare_name, report_metadata, assessment,
        output_summaries, csv_rows, coverage, run_info,
        generated_on or datetime.date.today().isoformat(),
    )
    _build_internal(context).save(path)
    _build_client(context).save(client_path)
