from pathlib import Path
from reportlab.pdfgen import canvas
p=Path(__file__).resolve().parents[1]/"sample_docs"/"facilities.pdf"
c=canvas.Canvas(str(p))
for title,lines in [
 ("Facilities handbook",["Visitor badges are valid for one working day.","Visitors must remain accompanied by an employee.","The facilities helpdesk is FAC-HELP."]),
 ("Office operations",["Meeting rooms can be booked up to 14 days in advance.","The office shuttle departs from the main gate.","Lost access cards must be reported to Facilities immediately."])]:
    c.setFont("Helvetica-Bold",16); c.drawString(55,770,title)
    c.setFont("Helvetica",11)
    for i,line in enumerate(lines): c.drawString(55,735-i*22,line)
    c.showPage()
c.save()
