"""
Excel Logger — Live-append person records with embedded face photos.
====================================================================
Each row = one unique tracked PERSON (by person_id from the persons registry).
Columns: person_id | face photo (embedded) | age | gender | mask | first_seen | last_seen | appearances

Usage:
  from export_to_excel import append_person_to_excel
  append_person_to_excel(person_id, face_path, age, gender, mask_status)
"""
import os
import io
import threading
from datetime import datetime

import openpyxl
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

from config import EXCEL_LOG_PATH

# ---- Row / column layout --------------------------------------------------
HEADERS = [
    "Person ID",      # A
    "Face Photo",     # B  ← image embedded here
    "Age",            # C
    "Gender",         # D
    "Mask Status",    # E
    "First Seen",     # F
    "Last Seen",      # G
    "Appearances",    # H
]

COL_WIDTHS = {
    "A": 12,   # Person ID
    "B": 12,   # Face Photo
    "C": 8,    # Age
    "D": 10,   # Gender
    "E": 14,   # Mask Status
    "F": 22,   # First Seen
    "G": 22,   # Last Seen
    "H": 14,   # Appearances
}

ROW_HEIGHT = 65     # px — tall enough for 60×60 thumbnail
IMG_SIZE   = 60     # face thumbnail size (pixels)

# Header style
HDR_FILL  = PatternFill(start_color="1A3C5E", end_color="1A3C5E", fill_type="solid")
HDR_FONT  = Font(bold=True, color="FFFFFF", name="Calibri", size=11)
HDR_ALIGN = Alignment(horizontal="center", vertical="center")

CELL_ALIGN = Alignment(horizontal="center", vertical="center", wrap_text=True)
THIN_BORDER = Border(
    left=Side(style="thin"),  right=Side(style="thin"),
    top=Side(style="thin"),   bottom=Side(style="thin"),
)
EVEN_FILL = PatternFill(start_color="EEF4FB", end_color="EEF4FB", fill_type="solid")

# Module-level write lock: serializes all append_person_to_excel() calls.
# Multiple background threads calling this simultaneously would open, modify,
# and save the same .xlsx file concurrently — causing silent data corruption.
_write_lock = threading.Lock()


def _ensure_workbook():
    """Create the Excel file with headers if it doesn't exist."""
    if os.path.exists(EXCEL_LOG_PATH):
        return

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Person Registry"

    # Write headers
    for col_idx, header in enumerate(HEADERS, 1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font   = HDR_FONT
        cell.fill   = HDR_FILL
        cell.alignment = HDR_ALIGN
        cell.border = THIN_BORDER

    # Set column widths
    for col_letter, width in COL_WIDTHS.items():
        ws.column_dimensions[col_letter].width = width

    ws.row_dimensions[1].height = 28

    wb.save(EXCEL_LOG_PATH)
    print(f"[Excel] Created new workbook at {EXCEL_LOG_PATH}")


def _get_next_row(ws) -> int:
    """
    Return the first truly empty row in column A (after the header).

    FIX: openpyxl's max_row can be inflated by embedded images in some
    versions, causing row collisions. Scanning column A is reliable.
    """
    for row_idx in range(2, ws.max_row + 2):   # +2 to check one past max_row
        if ws.cell(row=row_idx, column=1).value is None:
            return row_idx
    return ws.max_row + 1


def _build_person_index(ws) -> dict:
    """
    Build a {person_id: row_number} dict by scanning column A once.

    FIX: The previous _person_already_logged() scanned all rows on EVERY
    append_person_to_excel call — O(n) per call = O(n²) total. Building the
    index once at workbook-open time makes subsequent lookups O(1).
    """
    index = {}
    for row in ws.iter_rows(min_row=2, max_col=1, values_only=False):
        cell = row[0]
        if cell.value is not None:
            index[cell.value] = cell.row
    return index


def append_person_to_excel(person_id: int, face_path: str = None,
                           age=None, gender=None, mask_status=None,
                           first_seen=None, last_seen=None, appearances=1):
    """
    Add or update a person's row in the Excel file.
    - If person_id already has a row: updates last_seen, appearances, and info.
    - If new: appends a new row with embedded face photo.
    """
    _ensure_workbook()

    with _write_lock:   # Serialize concurrent writes from multiple background threads
        try:
            wb = openpyxl.load_workbook(EXCEL_LOG_PATH)
        except Exception as e:
            print(f"[Excel] Could not open workbook: {e}")
            return

        ws = wb.active

        # Build O(1) lookup index once (replaces per-call O(n) linear scan)
        person_index = _build_person_index(ws)
        existing_row = person_index.get(person_id)

        if existing_row:
            # Update existing row
            _write_cells(ws, existing_row, person_id, face_path, age, gender,
                         mask_status, first_seen, last_seen, appearances, update=True)
        else:
            # Append new row
            row_num = _get_next_row(ws)
            ws.row_dimensions[row_num].height = ROW_HEIGHT
            _write_cells(ws, row_num, person_id, face_path, age, gender,
                         mask_status, first_seen, last_seen, appearances, update=False)

        try:
            wb.save(EXCEL_LOG_PATH)
        except Exception as e:
            print(f"[Excel] Save failed: {e}")


def _write_cells(ws, row_num, person_id, face_path, age, gender,
                 mask_status, first_seen, last_seen, appearances, update=False):
    """Write all data cells (and optionally embed image) for one row."""
    # Alternating row color
    fill = EVEN_FILL if row_num % 2 == 0 else None

    def _write(col, value):
        c = ws.cell(row=row_num, column=col, value=value)
        c.alignment = CELL_ALIGN
        c.border    = THIN_BORDER
        if fill:
            c.fill = fill

    _write(1, person_id)
    _write(3, age)
    _write(4, gender)
    _write(5, mask_status if mask_status else "Unknown")
    _write(6, first_seen or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    _write(7, last_seen  or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    _write(8, appearances)

    # Embed face image in column B (only on first write or if updating with new face)
    if not update and face_path and os.path.exists(face_path):
        try:
            img = XLImage(face_path)
            img.width  = IMG_SIZE
            img.height = IMG_SIZE
            # Anchor to the B cell of this row
            cell_ref = f"B{row_num}"
            ws.add_image(img, cell_ref)
            # Also write blank so the cell has a border
            c = ws.cell(row=row_num, column=2, value="")
            c.border = THIN_BORDER
            if fill:
                c.fill = fill
        except Exception as e:
            print(f"[Excel] Image embed failed for P:{person_id}: {e}")
            _write(2, "No Image")
    elif not face_path:
        _write(2, "No Image")


def full_export_from_db():
    """
    Rebuild the entire Excel file from the persons table in the database.
    Useful to regenerate the file from scratch.
    """
    from database import get_all_persons

    # Delete existing file to rebuild
    if os.path.exists(EXCEL_LOG_PATH):
        os.remove(EXCEL_LOG_PATH)

    persons = get_all_persons(limit=10000)
    for row in persons:
        person_id, first_seen, last_seen, appearances, age, gender, mask_status, face_path = row
        append_person_to_excel(
            person_id=person_id,
            face_path=face_path,
            age=age,
            gender=gender,
            mask_status=mask_status,
            first_seen=first_seen,
            last_seen=last_seen,
            appearances=appearances,
        )

    print(f"[Excel] Full export complete → {EXCEL_LOG_PATH} ({len(persons)} persons)")


if __name__ == "__main__":
    full_export_from_db()
