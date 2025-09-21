import os
import pandas as pd

base = r"f:\Evaluation"
set_a_dir = os.path.join(base, 'Set A', 'Set A')
set_b_dir = os.path.join(base, 'Set B-', 'Set B')
excel_path = os.path.join(base, 'Key (Set A and B).xlsx')

print('Listing Set A files:')
for fn in sorted(os.listdir(set_a_dir)):
    print(' -', fn)

print('\nListing Set B files:')
for fn in sorted(os.listdir(set_b_dir)):
    print(' -', fn)

print('\nChecking Excel file:', excel_path)
try:
    xls = pd.ExcelFile(excel_path)
    print('Sheets found:', xls.sheet_names)
    for sheet in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet)
        print('\nSheet:', sheet)
        print(df.head().to_string())
except Exception as e:
    print('Error reading Excel file:', e)
