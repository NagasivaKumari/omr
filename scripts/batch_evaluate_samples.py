import os
import sys
import json
import cv2
import csv

# Ensure repo root in path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.omr_processor import OMRProcessor

base = r"f:\Evaluation"
set_a_dir = os.path.join(base, 'Set A', 'Set A')
set_b_dir = os.path.join(base, 'Set B-', 'Set B')
key_a = os.path.join(base, 'data', 'answer_keys', 'set_-_a.json')
key_b = os.path.join(base, 'data', 'answer_keys', 'set_-_b.json')

processor = OMRProcessor()
processor.load_answer_key_from_file(key_a)
processor.load_answer_key_from_file(key_b)

results = []

def compare(answers, expected):
    matches = 0
    compared = 0
    for a, e in zip(answers, expected):
        if e == -1:
            continue
        if a == -1:
            continue
        compared += 1
        if a == e:
            matches += 1
    return compared, matches

# Process helper
def process_folder(folder, version):
    for fn in sorted(os.listdir(folder)):
        if not fn.lower().endswith(('.jpg', '.jpeg', '.png', '.tiff', '.bmp')):
            continue
        path = os.path.join(folder, fn)
        img = cv2.imread(path)
        if img is None:
            print('Failed to read', path)
            continue
        res = processor.process_omr_sheet(img, student_id=fn.split('.')[0], sheet_version=version)
        if not res:
            print('Failed processing', fn)
            continue
        # load expected
        key_file = key_a if version == 'set_-_a' else key_b
        with open(key_file, 'r') as f:
            expected = json.load(f)['answers']
        compared, matches = compare(res.answers, expected)
        acc = (matches / compared * 100) if compared else 0
        results.append({'file': fn, 'version': version, 'total_score': res.total_score, 'compared': compared, 'matches': matches, 'accuracy': acc})
        print(f"{fn}: score={res.total_score}, compared={compared}, matches={matches}, accuracy={acc:.2f}%")

if __name__ == '__main__':
    process_folder(set_a_dir, 'set_-_a')
    process_folder(set_b_dir, 'set_-_b')

    # Save CSV
    out_csv = os.path.join(base, 'data', 'output', 'batch_evaluation_results.csv')
    with open(out_csv, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=['file', 'version', 'total_score', 'compared', 'matches', 'accuracy'])
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print('Saved batch results to', out_csv)
