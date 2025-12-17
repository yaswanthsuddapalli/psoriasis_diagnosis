def generate_pdf(name, age, gender, diagnosis, input_img_path, heatmap_img_path, heatmap_cbar_path):
    pdf = FPDF()
    pdf.add_page()

    # Title
    pdf.set_font("Arial", style='B', size=18)
    pdf.cell(200, 12, txt="Psoriasis Diagnosis Report", ln=True, align='C')
    pdf.ln(8)

    # Patient Information Table
    pdf.set_font("Arial", size=12)
    pdf.cell(50, 10, txt="Name:", border=1, align='L')
    pdf.cell(140, 10, txt=name, border=1, ln=True, align='L')
    pdf.cell(50, 10, txt="Age:", border=1, align='L')
    pdf.cell(140, 10, txt=age, border=1, ln=True, align='L')
    pdf.cell(50, 10, txt="Gender:", border=1, align='L')
    pdf.cell(140, 10, txt=gender, border=1, ln=True, align='L')
    pdf.cell(50, 10, txt="Diagnosis:", border=1, align='L')
    pdf.cell(140, 10, txt=diagnosis, border=1, ln=True, align='L')
    pdf.cell(50, 10, txt="Date:", border=1, align='L')
    pdf.cell(140, 10, txt=datetime.now().strftime('%Y-%m-%d %H:%M:%S'), border=1, ln=True, align='L')
    pdf.ln(10)

    # Image Section
    pdf.set_font("Arial", style='B', size=14)
    pdf.cell(200, 10, txt="Diagnosis Images", ln=True, align='C')
    pdf.ln(5)

    # Input Image
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 8, txt="Input Image", ln=True, align='C')
    pdf.image(input_img_path, x=55, w=100)
    pdf.ln(60)

    # Heatmap Image (if available)
    if diagnosis == 'Psoriasis' and heatmap_img_path:
        pdf.cell(200, 8, txt="Heatmap Image", ln=True, align='C')
        pdf.image(heatmap_img_path, x=55, w=100)
        pdf.ln(60)

        pdf.cell(200, 8, txt="Heatmap Color Bar", ln=True, align='C')
        pdf.image(heatmap_cbar_path, x=55, w=100)
        pdf.ln(60)

    # Save PDF
    temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    pdf.output(temp_pdf.name)
    return temp_pdf.name
