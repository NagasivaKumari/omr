import os
import pandas as pd
import json

base = r"f:\Evaluation"
excel_path = os.path.join(base, 'Key (Set A and B).xlsx')
output_dir = os.path.join(base, 'data', 'answer_keys')
os.makedirs(output_dir, exist_ok=True)

letter_map = {'a': 0, 'b': 1, 'c': 2, 'd': 3}

def parse_sheet_to_answers(df):
    # df contains columns per subject with values like '1 - a' or '81. a'
    answers_map = {}
    for col in df.columns:
        for idx, val in df[col].items():
            if pd.isna(val):
                continue
            s = str(val).strip()
            # Try to extract question number and letter
            # formats observed: '1 - a', '81. a', '21 - a', '41 - c'
            parts = None
            if ' - ' in s:
                parts = s.split(' - ')
            elif '. ' in s:
                parts = s.split('. ')
            elif '-' in s:
                parts = s.split('-')
            elif '.' in s:
                parts = s.split('.')
            else:
                # fallback, skip
                continue
            if len(parts) >= 2:
                try:
                    q = int(parts[0].strip())
                    opt = parts[1].strip().lower()
                    if opt in letter_map:
                        answers_map[q] = letter_map[opt]
                except Exception:
                    continue
    # Build answers list of length 100, default -1
    total_q = 100
    answers = [-1] * total_q
    for qnum, opt in answers_map.items():
        if 1 <= qnum <= total_q:
            answers[qnum - 1] = opt
    return answers


def process_excel(path):
    xls = pd.ExcelFile(path)
    for sheet in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet)
        answers = parse_sheet_to_answers(df)
        # Detect subjects from columns
        subjects = [str(c).strip() for c in df.columns.tolist()]
        # If any subject names look malformed, replace with defaults
        if len(subjects) < 5:
            # fallback default subjects
            subjects = ["Mathematics", "Statistics", "Programming", "Data Science", "Machine Learning"]
        # Prepare version name
        version = sheet.replace(' ', '_').lower()
        out = {
            'version': version,
            'subjects': subjects,
            'questions_per_subject': 20,
            'total_questions': 100,
            'answers': answers,
            'description': f"Generated from Excel sheet '{sheet}'"
        }
        out_path = os.path.join(output_dir, f"{version}.json")
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"Wrote {out_path} (filled {sum(1 for a in answers if a!=-1)} / 100 answers)")

if __name__ == '__main__':
    process_excel(excel_path)
