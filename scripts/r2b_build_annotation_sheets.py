#!/usr/bin/env python
"""
Reviewer Point 2, Part B:
Build offline .xlsx annotation packages per language per rater.
- 5 languages: kha, lus, mni_rom, nag, ne (Nepali included for independent rater).
- 2 raters per language = 10 Excel workbooks.
- Every template presented with 3 filled examples (fixed seed, distinct slot values).
- Shuffled, intended label completely hidden.
- Excel data validation (dropdowns for 1-5, labels, error types).
- Detailed Instructions and Consent sheet with anchored scales.
- Saves master key mapping blinded Item IDs to ground truth.

Run: python scripts/r2b_build_annotation_sheets.py
"""
import os, sys, json
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA_PATH = os.path.join(ROOT, "data", "NE_FraudText_v2_5langs_with_sources.csv")
OUT_DIR = os.path.join(ROOT, "data", "annotation_sheets")
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
RNG_SEED = 42

LANG_INFO = {
    "kha": {
        "name": "Khasi",
        "state": "Meghalaya",
        "script": "Latin (Romanised)",
        "desc": "Austroasiatic language spoken predominantly in the Khasi and Jaintia Hills of Meghalaya.",
    },
    "lus": {
        "name": "Mizo (Lushai)",
        "state": "Mizoram",
        "script": "Latin (Romanised)",
        "desc": "Tibeto-Burman language of the Kuki-Chin branch, official language of Mizoram.",
    },
    "mni_rom": {
        "name": "Meiteilon / Manipuri (Romanised)",
        "state": "Manipur",
        "script": "Latin (Romanised)",
        "desc": "Tibeto-Burman language of Manipur, written here in Romanised digital texting orthography.",
    },
    "nag": {
        "name": "Nagamese",
        "state": "Nagaland",
        "script": "Latin (Romanised)",
        "desc": "Assamese-lexified creole serving as the primary lingua franca of Nagaland across 16+ tribes.",
    },
    "ne": {
        "name": "Nepali",
        "state": "Sikkim",
        "script": "Devanagari",
        "desc": "Indo-Aryan language, official language of Sikkim and widespread in the Darjeeling-Sikkim Himalayas.",
    },
}

# ── Select 3 distinct filled examples per template ─────────────────────────
rng = np.random.RandomState(RNG_SEED)

master_records = []
blinded_by_lang = {}

for lang_code in LANG_INFO.keys():
    sub = df[df["language_code"] == lang_code].copy()
    templates = sub["template_id"].unique()
    
    # Shuffle templates
    shuffled_templates = rng.permutation(templates)
    lang_blinded = []
    
    for idx, tid in enumerate(shuffled_templates, 1):
        t_sub = sub[sub["template_id"] == tid]
        item_id = f"{lang_code.upper()}_{idx:02d}"
        
        # Pick 3 examples with distinct slot values / texts
        unique_texts = t_sub["text"].drop_duplicates().tolist()
        if len(unique_texts) >= 3:
            chosen = list(rng.choice(unique_texts, 3, replace=False))
        else:
            chosen = unique_texts + [unique_texts[0]] * (3 - len(unique_texts))
            
        record = {
            "blinded_id": item_id,
            "language_code": lang_code,
            "template_id": tid,
            "intended_label": t_sub["label"].iloc[0],
            "category": t_sub["category"].iloc[0],
            "example_1": chosen[0],
            "example_2": chosen[1],
            "example_3": chosen[2],
        }
        master_records.append(record)
        lang_blinded.append(record)
        
    blinded_by_lang[lang_code] = lang_blinded

# Save master key
master_df = pd.DataFrame(master_records)
master_key_csv = os.path.join(OUT_DIR, "annotation_master_key.csv")
master_df.to_csv(master_key_csv, index=False)
master_key_json = os.path.join(OUT_DIR, "annotation_master_key.json")
with open(master_key_json, "w", encoding="utf-8") as f:
    json.dump(master_records, f, indent=2, ensure_ascii=False)
print(f"Saved master key to {master_key_csv} and {master_key_json}")


# ── Styles for Excel ───────────────────────────────────────────────────────
NAVY_HEADER_FILL = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")

SECTION_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
SECTION_FONT = Font(name="Calibri", size=12, bold=True, color="1F4E79")

ZEBRA_FILL = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")
WHITE_FILL = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")

INPUT_FILL = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid") # soft yellow
INPUT_FONT = Font(name="Calibri", size=11, bold=True, color="000000")

BORDER_THIN = Border(
    left=Side(style="thin", color="D3D3D3"),
    right=Side(style="thin", color="D3D3D3"),
    top=Side(style="thin", color="D3D3D3"),
    bottom=Side(style="thin", color="D3D3D3")
)
BORDER_HEADER = Border(
    left=Side(style="thin", color="FFFFFF"),
    right=Side(style="thin", color="FFFFFF"),
    top=Side(style="medium", color="1F4E79"),
    bottom=Side(style="medium", color="1F4E79")
)


def create_instructions_sheet(wb, lang_code, rater_id):
    ws = wb.active
    ws.title = "Instructions_and_Consent"
    ws.views.sheetView[0].showGridLines = True
    
    info = LANG_INFO[lang_code]
    
    ws["A1"] = f"Northeastern Indian Scam Dataset (NEFS) — Native Speaker Evaluation Package"
    ws["A1"].font = Font(name="Calibri", size=16, bold=True, color="1F4E79")
    
    ws["A2"] = f"Target Language: {info['name']} ({lang_code}) | Region: {info['state']} | Script: {info['script']}"
    ws["A2"].font = Font(name="Calibri", size=12, italic=True, color="595959")
    
    # Rater Information Box
    ws["A4"] = "RATER INFORMATION & PARTICIPANT CONSENT"
    ws["A4"].font = SECTION_FONT
    ws["A4"].fill = SECTION_FILL
    ws.merge_cells("A4:E4")
    
    metadata_fields = [
        ("Anonymous Rater ID:", rater_id, "Assigned research code"),
        ("Native / Fluency Status:", "[ Select: Native / Near-Native / Fluent ]", "Self-reported linguistic background"),
        ("Home State / District:", "[ e.g. Shillong, Aizawl, Imphal, Kohima, Gangtok ]", "Regional variety / dialect context"),
        ("Years of Daily Language Use:", "[ e.g. 20+ years / Lifelong ]", "Duration of familiarity"),
        ("Informed Consent Agreement:", "[ Type: 'YES, I AGREE' ]", "Confirms consent to linguistic audit"),
    ]
    
    for r_idx, (lbl, default_val, hint) in enumerate(metadata_fields, start=5):
        ws[f"A{r_idx}"] = lbl
        ws[f"A{r_idx}"].font = Font(name="Calibri", size=11, bold=True)
        ws[f"B{r_idx}"] = default_val
        ws[f"B{r_idx}"].font = INPUT_FONT
        ws[f"B{r_idx}"].fill = INPUT_FILL
        ws[f"C{r_idx}"] = hint
        ws[f"C{r_idx}"].font = Font(name="Calibri", size=10, italic=True, color="7F7F7F")
        for c in ["A", "B", "C"]:
            ws[f"{c}{r_idx}"].border = BORDER_THIN
            
    # Consent Statement
    ws["A11"] = "Consent Statement:"
    ws["A11"].font = Font(name="Calibri", size=11, bold=True)
    ws["B11"] = (
        "By typing 'YES, I AGREE' in cell B9, you certify that you are a native/fluent speaker of "
        f"{info['name']}, understand the scoring criteria below, and agree that your anonymous ratings "
        "will be used strictly to evaluate synthetic dataset quality in an academic peer-reviewed study. "
        "No personally identifiable information is collected."
    )
    ws["B11"].font = Font(name="Calibri", size=10, color="333333")
    ws.merge_cells("B11:E12")
    ws["B11"].alignment = Alignment(wrap_text=True, vertical="top")

    # Evaluation Rubric
    ws["A14"] = "EVALUATION CRITERIA & SCORING RUBRIC (Anchored 1–5 Scales)"
    ws["A14"].font = SECTION_FONT
    ws["A14"].fill = SECTION_FILL
    ws.merge_cells("A14:E14")

    rubric = [
        ("Grammaticality (1-5)",
         "Evaluates morphological and syntactic correctness in regional texting style.",
         "5 = Flawless grammar and particle agreement.\n"
         "4 = Minor grammatical slip (e.g. minor particle anomaly) that does not disrupt flow.\n"
         "3 = Noticeably awkward grammar or machine-like syntax, but still comprehensible.\n"
         "2 = Severe grammatical breakdown; word salad or broken translation.\n"
         "1 = Completely ungrammatical, incomprehensible text."),
        
        ("Naturalness (1-5)",
         "Evaluates whether a native speaker would actually write or receive this message.",
         "5 = Perfectly authentic; exactly like a genuine SMS/WhatsApp message seen in daily life.\n"
         "4 = Natural overall; slightly formal or generic, but fully plausible.\n"
         "3 = Somewhat artificial; feels like a literal word-for-word translation from Hindi/English.\n"
         "2 = Highly unnatural phrasing, absurd register, or bizarre idiom choice.\n"
         "1 = Completely unnatural and alien to the speech community."),
        
        ("Meaning Clarity (1-5)",
         "Evaluates whether the intended action, proposition, or request is clear.",
         "5 = Crystal clear message purpose, deadline, amounts, and calls to action.\n"
         "4 = Clear meaning with minor ambiguity or slight missing context.\n"
         "3 = Decipherable after re-reading, but vague or poorly structured proposition.\n"
         "2 = Very confusing, contradictory, or disjointed meaning.\n"
         "1 = Completely opaque; impossible to determine what the sender wants."),
        
        ("Realism of Code-Mixing / Spelling (1-5)",
         "Evaluates the authenticity of English loanwords, transliteration, and abbreviations.",
         "5 = Authentic colloquial code-mixing (loanwords, Romanised orthography, SMS abbreviations).\n"
         "4 = Realistic code-mixing; slightly standard/formal spelling but acceptable.\n"
         "3 = Acceptable, but awkwardly over-Anglicized or artificially purist (avoiding natural loans).\n"
         "2 = Unrealistic Romanisation, bizarre spelling conventions, or absurd English insertions.\n"
         "1 = Impossible or incomprehensible transliteration."),
        
        ("Rater Label (fraud / legit / unsure)",
         "Your independent blinded assessment of whether the message is fraudulent or benign.",
         "fraud = Message intends to deceive, steal funds/credentials, or impersonate an authority.\n"
         "legit = Routine service message, bank alert, peer-to-peer transfer, or advisory.\n"
         "unsure = Genuinely ambiguous text where intent cannot be reliably distinguished."),
        
        ("Primary Error Type",
         "If the message has defects, select the single most prominent error category.",
         "None = No notable linguistic or factual errors.\n"
         "grammar = Morphological, case-marking, or word order defect.\n"
         "wrong word = Inappropriate vocabulary, hallucinated word, or bizarre lexical choice.\n"
         "wrong language = Contains words/sentences from an unrelated language.\n"
         "unnatural register = Inappropriate formality, tone, or artificial translation cadence.\n"
         "factual/cultural = Implausible regional institution, wrong Indian entity, or absurd detail.\n"
         "other = Any other notable flaw (describe in Comments column).")
    ]
    
    cur_row = 15
    for title, desc, scale_text in rubric:
        ws[f"A{cur_row}"] = title
        ws[f"A{cur_row}"].font = Font(name="Calibri", size=11, bold=True, color="1F4E79")
        ws[f"B{cur_row}"] = desc
        ws[f"B{cur_row}"].font = Font(name="Calibri", size=10, bold=True, color="333333")
        ws.merge_cells(f"B{cur_row}:E{cur_row}")
        
        cur_row += 1
        ws[f"A{cur_row}"] = "Anchors:"
        ws[f"A{cur_row}"].font = Font(name="Calibri", size=9, italic=True, color="7F7F7F")
        ws[f"B{cur_row}"] = scale_text
        ws[f"B{cur_row}"].font = Font(name="Calibri", size=9, color="404040")
        ws[f"B{cur_row}"].alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(f"B{cur_row}:E{cur_row}")
        cur_row += 1
        
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 35
    ws.column_dimensions["C"].width = 35
    ws.column_dimensions["D"].width = 35
    ws.column_dimensions["E"].width = 35


def create_rating_sheet(wb, lang_code, records):
    ws = wb.create_sheet(title="Rating_Sheet")
    ws.views.sheetView[0].showGridLines = True
    
    headers = [
        ("Item_ID", 12),
        ("Example 1 (Filled Message)", 46),
        ("Example 2 (Filled Message)", 46),
        ("Example 3 (Filled Message)", 46),
        ("Grammaticality\n(1-5)", 15),
        ("Naturalness\n(1-5)", 15),
        ("Meaning Clarity\n(1-5)", 15),
        ("Code-Mixing Realism\n(1-5)", 18),
        ("Rater Label\n(fraud / legit / unsure)", 20),
        ("Primary Error Type\n(None / grammar / ...)", 22),
        ("Specific Feedback / Comments", 35),
    ]
    
    for c_idx, (hdr, width) in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=c_idx, value=hdr)
        cell.font = HEADER_FONT
        cell.fill = NAVY_HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER_HEADER
        col_letter = openpyxl.utils.get_column_letter(c_idx)
        ws.column_dimensions[col_letter].width = width
        
    ws.row_dimensions[1].height = 40
    ws.freeze_panes = "A2"
    
    # Data Validation Dropdowns
    dv_1to5 = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    dv_1to5.error ='Your entry is not valid. Please enter an integer from 1 to 5.'
    dv_1to5.errorTitle = 'Invalid Rating'
    dv_1to5.prompt = 'Select an integer rating from 1 (poor) to 5 (excellent).'
    dv_1to5.promptTitle = 'Rating Scale'
    ws.add_data_validation(dv_1to5)
    
    dv_label = DataValidation(type="list", formula1='"fraud,legit,unsure"', allow_blank=True)
    dv_label.error ='Please select fraud, legit, or unsure.'
    dv_label.errorTitle = 'Invalid Classification'
    ws.add_data_validation(dv_label)
    
    dv_error = DataValidation(
        type="list",
        formula1='"None,grammar,wrong word,wrong language,unnatural register,factual/cultural,other"',
        allow_blank=True
    )
    dv_error.error ='Please select a valid error type from the list.'
    dv_error.errorTitle = 'Invalid Error Type'
    ws.add_data_validation(dv_error)
    
    n_items = len(records)
    for r_idx, rec in enumerate(records, start=2):
        ws.row_dimensions[r_idx].height = 70
        is_zebra = (r_idx % 2 == 0)
        row_fill = ZEBRA_FILL if is_zebra else WHITE_FILL
        
        ws.cell(row=r_idx, column=1, value=rec["blinded_id"]).alignment = Alignment(horizontal="center", vertical="center")
        ws.cell(row=r_idx, column=2, value=rec["example_1"]).alignment = Alignment(vertical="center", wrap_text=True)
        ws.cell(row=r_idx, column=3, value=rec["example_2"]).alignment = Alignment(vertical="center", wrap_text=True)
        ws.cell(row=r_idx, column=4, value=rec["example_3"]).alignment = Alignment(vertical="center", wrap_text=True)
        
        # Rating columns (initialized empty for rater input)
        for c in range(1, 12):
            cell = ws.cell(row=r_idx, column=c)
            cell.border = BORDER_THIN
            if c <= 4:
                cell.fill = row_fill
            else:
                cell.fill = WHITE_FILL
                if c in [5, 6, 7, 8]:
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    dv_1to5.add(cell)
                elif c == 9:
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    dv_label.add(cell)
                elif c == 10:
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    dv_error.add(cell)
                elif c == 11:
                    cell.alignment = Alignment(vertical="center")

    print(f"  Created rating sheet for {lang_code}: {n_items} blinded templates.")


# ── Generate Workbooks for All Languages and Raters ─────────────────────────
print("\n[B] Generating offline annotation workbooks ...")

for lang_code, records in blinded_by_lang.items():
    for rater_idx in [1, 2]:
        rater_id = f"RATER_{lang_code.upper()}_{rater_idx}"
        wb = openpyxl.Workbook()
        
        create_instructions_sheet(wb, lang_code, rater_id)
        create_rating_sheet(wb, lang_code, records)
        
        fn = f"annotation_{lang_code}_rater{rater_idx}.xlsx"
        fp = os.path.join(OUT_DIR, fn)
        wb.save(fp)
        print(f"Saved: {fp}")

print(f"\n[DONE] Generated 10 annotation packages in {OUT_DIR}/")

