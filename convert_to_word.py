import pypandoc
import os

md_file = r"C:\Users\DK11\.gemini\antigravity-ide\brain\50d9d6d8-4133-48b5-bbdd-7daa192d3f9e\DANCE_TrOCR_Draft.md"
docx_file = r"d:\FFT-TROCR\DANCE_TrOCR_Paper_Draft_v4.docx"

print("Downloading pandoc if not installed...")
pypandoc.download_pandoc()

print("Converting to DOCX...")
pypandoc.convert_file(md_file, 'docx', outputfile=docx_file)
print(f"Successfully created: {docx_file}")
