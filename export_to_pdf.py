"""
ReportLab PDF Export Utility
Creates a beautiful daily summary PDF from the CrowdSense Tracking Database.
"""
import os
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

import sqlite3
import database


def generate_pdf_report(output_filename="CrowdSense_Daily_Report.pdf"):
    out_path = os.path.join(os.path.dirname(__file__), output_filename)
    
    doc = SimpleDocTemplate(out_path, pagesize=letter,
                            rightMargin=50, leftMargin=50,
                            topMargin=50, bottomMargin=50)
    story = []
    
    # Styles
    styles = getSampleStyleSheet()
    title_style = styles['Title']
    heading_style = styles['Heading2']
    normal_style = styles['Normal']
    
    # Header
    story.append(Paragraph("CrowdSense Live Monitor", title_style))
    story.append(Paragraph(f"Daily Intelligence Report — {datetime.now().strftime('%Y-%m-%d %H:%M')}", normal_style))
    story.append(Spacer(1, 20))
    
    # Data fetch — aggregate across ALL cameras (not hardcoded to cam1)
    conn = sqlite3.connect(database.DATABASE_NAME)
    rows = conn.execute(
        "SELECT value FROM system_state WHERE key LIKE 'total_count_cam%'"
    ).fetchall()
    conn.close()
    try:
        total_people = str(sum(int(r[0]) for r in rows if r[0] and r[0].isdigit()))
    except Exception:
        total_people = database.get_system_state("total_count_cam1", "0")

    total_in, total_out = database.get_latest_line_crossing()
    zones = database.get_zone_history(limit=5)
    
    # Metrics Table
    data = [
        ["Metric", "Value"],
        ["Total Unique Persons", str(total_people)],
        ["Crossed IN", str(total_in)],
        ["Crossed OUT", str(total_out)]
    ]
    
    t = Table(data, colWidths=[200, 100])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1e293b")),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,0), 12),
        ('BACKGROUND', (0,1), (-1,-1), colors.HexColor("#f8fafc")),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor("#cbd5e1"))
    ]))
    
    story.append(Paragraph("Key Metrics", heading_style))
    story.append(Spacer(1, 10))
    story.append(t)
    story.append(Spacer(1, 20))
    
    # Alerts Table
    alerts = database.get_alerts(limit=10)
    story.append(Paragraph("Recent System Alerts", heading_style))
    story.append(Spacer(1, 10))
    
    if alerts:
        alert_data = [["Time", "Severity", "Message"]]
        for a in alerts:
            ts = a[0].split(" ")[1][:8] if len(a[0].split(" ")) > 1 else a[0]
            alert_data.append([ts, str(a[3]), str(a[2])[:60]])
            
        at = Table(alert_data, colWidths=[80, 80, 340])
        at.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1e293b")),
            ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0,0), (-1,0), 12),
            ('GRID', (0,0), (-1,-1), 1, colors.HexColor("#cbd5e1")),
            ('TEXTCOLOR', (1,1), (1,-1), colors.red)  # severity is mostly red/warn
        ]))
        story.append(at)
    else:
        story.append(Paragraph("No alerts recorded recently.", normal_style))
        
    doc.build(story)
    return out_path

if __name__ == "__main__":
    path = generate_pdf_report()
    print(f"Generated PDF at {path}")
