#!/usr/bin/env python
"""
Reviewer Point 5, Step 3:
Build blinded offline annotation packages for external spam messages.
- Extract all 736 unique spam messages from india_sms/spam_ham_india.csv.
- Generate two offline Excel sheets for two human annotators:
    data/annotation_sheets/external_spam_annotation_rater1.xlsx
    data/annotation_sheets/external_spam_annotation_rater2.xlsx
- Categories: scam / promotional / other / unsure.
- Pre-register disagreement resolution rules in results/dataset/spam_annotation_rules.md.
- STRICT INTEGRITY: All rating cells are left blank for human review (never auto-labeled).

Run: python scripts/r5_step3_spam_sheet.py
"""
import os, sys, json
import pandas as pd
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA_PATH = os.path.join(ROOT, "data", "external", "india_sms", "spam_ham_india.csv")
OUT_DIR = os.path.join(ROOT, "data", "annotation_sheets")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(ROOT, "results", "dataset"), exist_ok=True)

df = pd.read_csv(DATA_PATH)
spam_df = df[df["Label"] == "spam"].copy()
unique_spam = spam_df.drop_duplicates(subset=["Msg"]).reset_index(drop=True)

n_unique = len(unique_spam)
print(f"Total raw spam: {len(spam_df)}, Unique spam messages: {n_unique}")

# Randomize order with fixed seed
rng = np.random.RandomState(42)
shuffled_idx = rng.permutation(n_unique)
unique_spam = unique_spam.iloc[shuffled_idx].reset_index(drop=True)

# Assign blinded item IDs
items = []
for idx, r in unique_spam.iterrows():
    item_id = f"SPAM_{idx+1:03d}"
    items.append({
        "item_id": item_id,
        "message_text": str(r["Msg"]).strip(),
        "original_index": int(r.name),
    })

# Save master unblinding key
master_df = pd.DataFrame(items)
master_key_path = os.path.join(OUT_DIR, "external_spam_master_key.csv")
master_df.to_csv(master_key_path, index=False)
print(f"Saved unblinding master key to {master_key_path}")


# ── Excel Formatting & Layout ──────────────────────────────────────────────
NAVY_FILL = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
WHITE_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
SECTION_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
SECTION_FONT = Font(name="Calibri", size=12, bold=True, color="1F4E79")
ZEBRA_FILL = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")
WHITE_FILL = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
INPUT_FILL = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
BORDER_THIN = Border(
    left=Side(style="thin", color="D3D3D3"),
    right=Side(style="thin", color="D3D3D3"),
    top=Side(style="thin", color="D3D3D3"),
    bottom=Side(style="thin", color="D3D3D3")
)

def create_spam_workbook(rater_id: str, out_path: str):
    wb = openpyxl.Workbook()
    
    # ── Sheet 1: Instructions ──
    ws_inst = wb.active
    ws_inst.title = "Instructions"
    ws_inst.views.sheetView[0].showGridLines = True
    
    ws_inst["A1"] = "Independent Human Audit: Real Indian Telecom Spam Messages"
    ws_inst["A1"].font = Font(name="Calibri", size=16, bold=True, color="1F4E79")
    ws_inst["A2"] = "Distinguishing Commercial / Promotional Spam from Financial Scam / Fraud"
    ws_inst["A2"].font = Font(name="Calibri", size=12, italic=True, color="595959")
    
    ws_inst["A4"] = "RATER INFORMATION"
    ws_inst["A4"].font = SECTION_FONT
    ws_inst["A4"].fill = SECTION_FILL
    ws_inst.merge_cells("A4:D4")
    
    meta = [
        ("Assigned Rater ID:", rater_id),
        ("Fluency in Indian English / Hinglish:", "[ Select: Native / Fluent / Working ]"),
        ("Confirmation of Independent Review:", "[ Type: 'YES, CONFIRMED' ]"),
    ]
    for r_i, (k, v) in enumerate(meta, start=5):
        ws_inst[f"A{r_i}"] = k
        ws_inst[f"A{r_i}"].font = Font(name="Calibri", size=11, bold=True)
        ws_inst[f"B{r_i}"] = v
        ws_inst[f"B{r_i}"].font = Font(name="Calibri", size=11, bold=True)
        ws_inst[f"B{r_i}"].fill = INPUT_FILL
        for col in ["A", "B"]:
            ws_inst[f"{col}{r_i}"].border = BORDER_THIN
            
    ws_inst["A9"] = "ANNOTATION CATEGORIES & TAXONOMY"
    ws_inst["A9"].font = SECTION_FONT
    ws_inst["A9"].fill = SECTION_FILL
    ws_inst.merge_cells("A9:D9")
    
    tax = [
        ("scam",
         "The message is deceptive and intends to defraud the recipient (e.g. fake KYC update, "
         "stolen account alert, unauthorized UPI request, lottery prize requiring fee, fake job/trading app)."),
        ("promotional",
         "Legitimate unsolicited commercial marketing or cellular service notice (e.g. Airtel 4G recharge, "
         "Vi discount pack, retail sale, real estate advertisement, discount code)."),
        ("other",
         "Public service announcements, CERT-In cybersecurity advisories, OTP confirmations, or spam that is not commercial."),
        ("unsure",
         "Ambiguous message where commercial vs fraudulent intent cannot be determined without external verification.")
    ]
    
    c_r = 10
    for cat_name, cat_desc in tax:
        ws_inst[f"A{c_r}"] = cat_name
        ws_inst[f"A{c_r}"].font = Font(name="Calibri", size=11, bold=True, color="1F4E79")
        ws_inst[f"B{c_r}"] = cat_desc
        ws_inst[f"B{c_r}"].font = Font(name="Calibri", size=10, color="333333")
        ws_inst[f"B{c_r}"].alignment = Alignment(wrap_text=True, vertical="top")
        ws_inst.merge_cells(f"B{c_r}:D{c_r}")
        c_r += 1
        
    ws_inst.column_dimensions["A"].width = 25
    ws_inst.column_dimensions["B"].width = 40
    ws_inst.column_dimensions["C"].width = 30
    ws_inst.column_dimensions["D"].width = 30

    # ── Sheet 2: Rating Sheet ──
    ws_rate = wb.create_sheet(title="Spam_Rating_Sheet")
    ws_rate.views.sheetView[0].showGridLines = True
    
    headers = [
        ("Item_ID", 14),
        ("Message_Text", 80),
        ("Category\n(scam / promotional / other / unsure)", 25),
        ("Brand / Entity Impersonated (Optional)", 35),
        ("Comments / Reason", 40),
    ]
    
    for c_i, (h_title, w) in enumerate(headers, start=1):
        c = ws_rate.cell(row=1, column=c_i, value=h_title)
        c.font = WHITE_FONT
        c.fill = NAVY_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        col_letter = openpyxl.utils.get_column_letter(c_i)
        ws_rate.column_dimensions[col_letter].width = w
        
    ws_rate.row_dimensions[1].height = 35
    ws_rate.freeze_panes = "A2"
    
    # Dropdown validation
    dv = DataValidation(type="list", formula1='"scam,promotional,other,unsure"', allow_blank=True)
    dv.error ='Please select scam, promotional, other, or unsure.'
    dv.errorTitle = 'Invalid Classification'
    ws_rate.add_data_validation(dv)
    
    for r_i, itm in enumerate(items, start=2):
        ws_rate.row_dimensions[r_i].height = 40
        is_zebra = (r_i % 2 == 0)
        row_fill = ZEBRA_FILL if is_zebra else WHITE_FILL
        
        c1 = ws_rate.cell(row=r_i, column=1, value=itm["item_id"])
        c1.alignment = Alignment(horizontal="center", vertical="center")
        c1.fill = row_fill
        c1.border = BORDER_THIN
        
        c2 = ws_rate.cell(row=r_i, column=2, value=itm["message_text"])
        c2.alignment = Alignment(vertical="center", wrap_text=True)
        c2.fill = row_fill
        c2.border = BORDER_THIN
        
        # Rating column C (empty for human review)
        c3 = ws_rate.cell(row=r_i, column=3)
        c3.alignment = Alignment(horizontal="center", vertical="center")
        c3.fill = WHITE_FILL
        c3.border = BORDER_THIN
        dv.add(c3)
        
        # Free-text columns D & E
        c4 = ws_rate.cell(row=r_i, column=4)
        c4.fill = WHITE_FILL
        c4.border = BORDER_THIN
        
        c5 = ws_rate.cell(row=r_i, column=5)
        c5.fill = WHITE_FILL
        c5.border = BORDER_THIN

    wb.save(out_path)
    print(f"Saved: {out_path} ({len(items)} messages)")

create_spam_workbook("RATER_EXTERNAL_1", os.path.join(OUT_DIR, "external_spam_annotation_rater1.xlsx"))
create_spam_workbook("RATER_EXTERNAL_2", os.path.join(OUT_DIR, "external_spam_annotation_rater2.xlsx"))


# ── Pre-Register Disagreement Resolution Rules ─────────────────────────────
rules_doc = """# Pre-Registered Rules for External Spam Annotation Disagreements

Date: 2026-11-28  
Dataset: `india_sms/spam_ham_india.csv` (736 unique spam messages)

## Objective
To strictly distinguish **targeted scam/fraud messages** from routine **unsolicited commercial/promotional messages** (which are non-fraudulent spam).

## Annotators
Two independent human raters reviewing blinded items across four categories:
`scam`, `promotional`, `other`, `unsure`.

## Disagreement Resolution Protocol (Fixed Upfront)

1. **Consensus Scam (Label = 1 / Positive Evaluation)**:
   - Condition A: Both Rater 1 and Rater 2 label the item `scam`.
   - Condition B: One rater labels `scam` and the other labels `unsure`.

2. **Consensus Promotional (Label = 0 / Hard Negative Evaluation)**:
   - Condition A: Both Rater 1 and Rater 2 label the item `promotional`.
   - Condition B: One rater labels `promotional` and the other labels `unsure`.
   - Condition C (Conservative Scam Boundary): If one rater labels `scam` and the other labels `promotional`, the item is classified as `promotional_disputed` and excluded from the high-confidence scam positive test set.

3. **Public Advisories / Other**:
   - Items labeled `other` by consensus (e.g., CERT-In or police awareness warnings) are segregated into the advisory evaluation set.

4. **Minimum Sample Size Requirement for Recall**:
   - Per Reviewer Point 5 Step 7: Scam recall is reported on human-labeled scams **only if $n \ge 30$** verified scam cases are confirmed.
   - If $n < 30$, counts are reported directly without constructing misleading percentage recall claims.
"""

with open(os.path.join(ROOT, "results", "dataset", "spam_annotation_rules.md"), "w", encoding="utf-8") as f:
    f.write(rules_doc)
print("Saved disagreement rules to results/dataset/spam_annotation_rules.md")

