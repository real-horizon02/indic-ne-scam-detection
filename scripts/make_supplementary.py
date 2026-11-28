"""Build Supplementary Tables S1 and S2 in docx format.

Table S1: Grounding incident sources and cybercrime advisories (N = 42)
Table S2: Representative synthetic corpus examples per category (16 fraud, 4 legitimate, N = 20)
"""
import os
import math
import pandas as pd
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls


def set_cell_background(cell, fill_hex):
    """Set background color of a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Set cell padding (in twips)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}>'
                      f'<w:top w:w="{top}" w:type="dxa"/>'
                      f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
                      f'<w:left w:w="{left}" w:type="dxa"/>'
                      f'<w:right w:w="{right}" w:type="dxa"/>'
                      f'</w:tcMar>')
    tcPr.append(tcMar)


def set_table_borders(table, color="D1D5DB", sz="4", val="single"):
    """Apply clean light borders to table."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="none"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def format_date(val):
    if pd.isna(val):
        return "Not stated"
    try:
        fval = float(val)
        if math.isnan(fval):
            return "Not stated"
        return str(int(fval))
    except (ValueError, TypeError):
        return str(val)


def make_table_s1_sources(sources_csv_path, out_docx_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_docx_path)), exist_ok=True)
    df = pd.read_csv(sources_csv_path)

    doc = Document()
    # Configure 0.75 in margins
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    # Document Header
    p_title = doc.add_paragraph()
    r_title = p_title.add_run("Table S1: Grounding Incident Sources and Advisory Reports")
    r_title.bold = True
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(14)
    r_title.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
    p_title.paragraph_format.space_after = Pt(4)

    p_desc = doc.add_paragraph()
    r_desc = p_desc.add_run(
        f"Complete inventory of all N = {len(df)} publicly documented cybercrime advisories, police alerts, and regional news "
        "reports used to ground and construct the synthetic fraud template patterns in the NEFS benchmark corpus. "
        "URLs point to documented external incidents; no private personal communications were harvested or redistributed."
    )
    r_desc.font.name = "Calibri"
    r_desc.font.size = Pt(9.5)
    r_desc.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
    p_desc.paragraph_format.space_after = Pt(12)

    # Create Table: Columns: #, Outlet, Date, Scam Types, Source Link
    table = doc.add_table(rows=len(df) + 1, cols=5)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    headers = ["#", "Outlet", "Date", "Scam Types / Category", "Source URL"]
    col_widths = [Inches(0.4), Inches(1.8), Inches(0.8), Inches(1.8), Inches(2.2)]

    # Header Row
    hdr_cells = table.rows[0].cells
    for i, h_text in enumerate(headers):
        hdr_cells[i].text = h_text
        set_cell_background(hdr_cells[i], "1E40AF")
        set_cell_margins(hdr_cells[i], top=120, bottom=120, left=140, right=140)
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for run in p.runs:
            run.font.name = "Calibri"
            run.font.size = Pt(9.5)
            run.font.bold = True
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data Rows
    for idx, r in df.iterrows():
        row_cells = table.rows[idx + 1].cells
        bg_color = "F8FAFC" if idx % 2 == 1 else "FFFFFF"

        values = [
            str(idx + 1),
            str(r["outlet"]) if pd.notna(r["outlet"]) else "—",
            format_date(r["date"]),
            str(r["categories"]).replace("|", ", ") if pd.notna(r["categories"]) else "—",
            str(r["url"]) if pd.notna(r["url"]) else "—"
        ]

        for i, val in enumerate(values):
            row_cells[i].text = val
            set_cell_background(row_cells[i], bg_color)
            set_cell_margins(row_cells[i], top=80, bottom=80, left=120, right=120)
            p = row_cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for run in p.runs:
                run.font.name = "Calibri"
                run.font.size = Pt(8.5)
                run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
                if i == 0:
                    run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
                elif i == 4:
                    # Link styling
                    run.font.size = Pt(8.0)
                    run.font.color.rgb = RGBColor(0x25, 0x63, 0xEB)

    # Set column widths across all rows
    for row in table.rows:
        for i, w in enumerate(col_widths):
            row.cells[i].width = w

    doc.save(out_docx_path)
    print(f"Generated Table S1: {out_docx_path} (N = {len(df)} sources)")


def make_table_s2_examples(corpus_parquet_path, out_docx_path, seed=42):
    os.makedirs(os.path.dirname(os.path.abspath(out_docx_path)), exist_ok=True)
    df = pd.read_parquet(corpus_parquet_path)

    categories = sorted(df["category"].unique())
    fraud_cats = [c for c in categories if df[df["category"] == c]["label"].iloc[0] == "fraud"]
    legit_cats = [c for c in categories if df[df["category"] == c]["label"].iloc[0] == "legit"]

    # Sample exactly 1 row per category with seed 42
    samples = []
    # Order: Fraud categories first (1-16), then Legitimate categories (17-20)
    ordered_cats = sorted(fraud_cats) + sorted(legit_cats)

    for cat in ordered_cats:
        sub = df[df["category"] == cat]
        sampled = sub.sample(n=1, random_state=seed).iloc[0]
        samples.append({
            "category": cat,
            "label": sampled["label"],
            "language": sampled["language"],
            "language_code": sampled["language_code"],
            "text": sampled["text"]
        })

    doc = Document()
    # Configure 0.75 in margins
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    # Document Header
    p_title = doc.add_paragraph()
    r_title = p_title.add_run("Table S2: Representative Message Examples by Category")
    r_title.bold = True
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(14)
    r_title.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
    p_title.paragraph_format.space_after = Pt(4)

    p_desc = doc.add_paragraph()
    r_desc = p_desc.add_run(
        f"Exact message instances randomly sampled (seed = {seed}) from the deduplicated synthetic evaluation corpus "
        f"across all 20 categories (16 fraud types, 4 legitimate types). "
        "All texts are verbatim examples from the corpus without alteration, manual editing, or translation."
    )
    r_desc.font.name = "Calibri"
    r_desc.font.size = Pt(9.5)
    r_desc.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
    p_desc.paragraph_format.space_after = Pt(12)

    # Create Table: Columns: #, Category, Label, Language, Verbatim Message Text
    table = doc.add_table(rows=len(samples) + 1, cols=5)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    headers = ["#", "Category", "Label", "Language", "Verbatim Message Text"]
    col_widths = [Inches(0.4), Inches(1.5), Inches(0.8), Inches(1.4), Inches(2.9)]

    # Header Row
    hdr_cells = table.rows[0].cells
    for i, h_text in enumerate(headers):
        hdr_cells[i].text = h_text
        set_cell_background(hdr_cells[i], "1E40AF")
        set_cell_margins(hdr_cells[i], top=120, bottom=120, left=140, right=140)
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for run in p.runs:
            run.font.name = "Calibri"
            run.font.size = Pt(9.5)
            run.font.bold = True
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data Rows
    for idx, r in enumerate(samples):
        row_cells = table.rows[idx + 1].cells
        is_fraud = r["label"].lower() == "fraud"
        bg_color = "F8FAFC" if idx % 2 == 1 else "FFFFFF"

        values = [
            str(idx + 1),
            r["category"],
            r["label"].capitalize(),
            f"{r['language']} ({r['language_code']})",
            r["text"]
        ]

        for i, val in enumerate(values):
            row_cells[i].text = val
            set_cell_background(row_cells[i], bg_color)
            set_cell_margins(row_cells[i], top=90, bottom=90, left=120, right=120)
            p = row_cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for run in p.runs:
                run.font.name = "Calibri"
                run.font.size = Pt(8.5)
                if i == 0:
                    run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
                elif i == 1:
                    run.font.bold = True
                    run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
                elif i == 2:
                    run.font.bold = True
                    run.font.color.rgb = RGBColor(0xB9, 0x1C, 0x1C) if is_fraud else RGBColor(0x04, 0x78, 0x57)
                elif i == 3:
                    run.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
                elif i == 4:
                    run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    # Set column widths across all rows
    for row in table.rows:
        for i, w in enumerate(col_widths):
            row.cells[i].width = w

    doc.save(out_docx_path)
    print(f"Generated Table S2: {out_docx_path} (N = {len(samples)} examples: {len(fraud_cats)} fraud, {len(legit_cats)} legitimate)")
    return samples


def main():
    sources_csv = "data/SOURCES.csv"
    if not os.path.exists(sources_csv):
        sources_csv = "d:/nefs2026-scam-detection-release/data/SOURCES.csv"

    corpus_parquet = "data/processed/dedup_v2.parquet"
    if not os.path.exists(corpus_parquet):
        corpus_parquet = "d:/nefs2026-scam-detection-release/data/processed/dedup_v2.parquet"

    # Destination paths for supplementary tables
    s1_out = "supplementary/Table_S1_sources.docx"
    s2_out = "supplementary/Table_S2_examples.docx"

    print("Generating Supplementary Table S1 (Sources)...")
    make_table_s1_sources(sources_csv, s1_out)

    print("\nGenerating Supplementary Table S2 (Corpus Examples)...")
    make_table_s2_examples(corpus_parquet, s2_out, seed=42)

    # Sync to release folder
    release_supp = "d:/nefs2026-scam-detection-release/supplementary"
    os.makedirs(release_supp, exist_ok=True)
    import shutil
    shutil.copy2(s1_out, os.path.join(release_supp, "Table_S1_sources.docx"))
    shutil.copy2(s2_out, os.path.join(release_supp, "Table_S2_examples.docx"))
    print(f"\nSynced both documents to {release_supp}/")


if __name__ == '__main__':
    main()
