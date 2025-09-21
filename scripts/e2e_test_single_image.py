import os
import sys
import json
import cv2

# Add repository root to sys.path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.omr_processor import OMRProcessor

base = r"f:\Evaluation"
image_path = os.path.join(base, 'Set A', 'Set A', 'Img1.jpeg')
answer_key_path = os.path.join(base, 'data', 'answer_keys', 'set_-_a.json')

# Initialize processor
processor = OMRProcessor()

# Ensure answer key loaded
if os.path.exists(answer_key_path):
    processor.load_answer_key_from_file(answer_key_path)
    print('Loaded answer key from', answer_key_path)
else:
    print('Answer key file not found:', answer_key_path)

# Read image
img = cv2.imread(image_path)
if img is None:
    print('Failed to load image', image_path)
    exit(1)

# Run processing
result = processor.process_omr_sheet(img, student_id='TEST_IMG1', sheet_version='set_-_a')

if not result:
    print('Processing failed or returned None')
    exit(1)

# Print result summary
print('\n--- RESULT SUMMARY ---')
print('Student ID:', result.student_id)
print('Sheet version:', result.sheet_version)
print('Total score:', result.total_score)
print('Subject scores:', result.subject_scores)
print('Flagged questions:', result.flagged_questions[:10], '...')

# Compare to ground truth
with open(answer_key_path, 'r') as f:
    key = json.load(f)

expected = key['answers']
answers = result.answers

matches = 0
compared = 0
for i, (a, e) in enumerate(zip(answers, expected)):
    if e == -1:
        continue
    if a == -1:
        continue
    compared += 1
    if a == e:
        matches += 1

accuracy = (matches / compared * 100) if compared else 0
print(f'Compared questions: {compared}, Matches: {matches}, Accuracy: {accuracy:.2f}%')

# Save result to file
out_path = os.path.join(base, 'data', 'output', f'{result.student_id}_test_result.json')
with open(out_path, 'w') as f:
    json.dump({
        'student_id': result.student_id,
        'sheet_version': result.sheet_version,
        'answers': result.answers,
        'subject_scores': result.subject_scores,
        'total_score': result.total_score,
        'confidence_scores': result.confidence_scores,
        'flagged_questions': result.flagged_questions
    }, f, indent=2)

print('Saved result to', out_path)
