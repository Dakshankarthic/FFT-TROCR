"""
extract_label_answer.py
───────────────────────────────────────────────────
Reads final_paper_results.json and produces a clean JSON
where each image has only {label, answer} pairs.

The form fields (in top-to-bottom Y-order) are:
  1. Name
  2. Register Number / Aadhaar
  3. Department / Branch
  4. Date of Birth
  5. Blood Group
  6. Gender
  7. Mobile / Contact
  8. Email / Address
  9. Identification Mark
  10. Guardian/Parent Name
  11. Guardian Phone
  12. Guardian Occupation / City
  13. State
  14. Relationship
  15+. Extra fields (signature, barcode, etc.)

For the bottom "Guardian" section (starts around box 10+):
  10. Guardian Name
  11. Guardian Phone
  12. Guardian Occupation / Address
  13. Guardian State
  14. Relationship to Student
  15+. Extras

Output: label_answer_results.json
"""

import json
import os

INPUT_JSON  = os.path.join(os.path.dirname(__file__), "final_paper_results.json")
OUTPUT_JSON = os.path.join(os.path.dirname(__file__), "label_answer_results.json")

# ── Form field labels in order (top-to-bottom on the form) ──────────────
# The first section is the student section, the second is the guardian section.
# These map to the sorted bounding boxes by Y-position.

STUDENT_FIELDS = [
    "Name",
    "Register Number",
    "Department",
    "Date of Birth",
    "Blood Group",
    "Gender",
    "Mobile Number",
    "Email ID",
    "Identification Mark",
]

GUARDIAN_FIELDS = [
    "Guardian Name",
    "Guardian Phone",
    "Guardian Occupation / City",
    "Guardian State",
    "Relationship",
]

ALL_FIELD_LABELS = STUDENT_FIELDS + GUARDIAN_FIELDS

# ── Main ────────────────────────────────────────────────────────────────

def extract_label_answer(results: dict) -> dict:
    """
    For each image, map the sorted predictions (by Y coord)
    to form field labels, outputting only {label, answer} pairs.
    """
    output = {}

    for image_name, image_data in results.items():
        predictions = image_data.get("predictions", [])
        
        pairs = []
        for i, pred in enumerate(predictions):
            text = pred.get("fftca_text", "").strip()
            if not text:
                continue

            # Assign label based on position order
            if i < len(ALL_FIELD_LABELS):
                label = ALL_FIELD_LABELS[i]
            else:
                label = f"Extra Field {i - len(ALL_FIELD_LABELS) + 1}"

            pairs.append({
                "label": label,
                "answer": text
            })

        output[image_name] = pairs

    return output


def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        results = json.load(f)

    label_answer = extract_label_answer(results)

    # Save combined file
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(label_answer, f, ensure_ascii=False, indent=2)
    print(f"[OK] Combined label-answer results saved to: {OUTPUT_JSON}")

    # Also save INDIVIDUAL JSON files per image
    individual_dir = os.path.join(os.path.dirname(__file__), "individual_results")
    os.makedirs(individual_dir, exist_ok=True)

    for image_name, pairs in label_answer.items():
        safe_name = os.path.splitext(image_name)[0]
        # Clean filename for Windows
        for ch in ['<', '>', ':', '"', '/', '\\', '|', '?', '*']:
            safe_name = safe_name.replace(ch, '_')
        
        individual_path = os.path.join(individual_dir, f"{safe_name}.json")
        with open(individual_path, "w", encoding="utf-8") as f:
            json.dump(pairs, f, ensure_ascii=False, indent=2)
        
        safe_image_name = image_name.encode('ascii', 'replace').decode('ascii')
        print(f"  [FILE] {safe_image_name}")
        for p in pairs:
            safe_answer = p['answer'].encode('ascii', 'replace').decode('ascii')
            print(f"     {p['label']:30s} : {safe_answer}")
        print()

    print(f"[OK] Individual JSON files saved to: {individual_dir}")


if __name__ == "__main__":
    main()
