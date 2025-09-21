"""Train a RandomForest bubble classifier from labeled patches

Usage:
    python scripts/train_bubble_classifier.py --patch-dir data/training/patches --labels data/training/labels.csv
"""
import os
import argparse
import joblib
import numpy as np
import pandas as pd
import sys
import os

# Ensure workspace root is on sys.path so we can import `src`
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from src.bubble_detector import BubbleDetector


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--patch-dir', default='data/training/patches')
    parser.add_argument('--labels', default='data/training/labels.csv')
    parser.add_argument('--model-out', default='models/bubble_classifier.pkl')
    args = parser.parse_args()

    df = pd.read_csv(args.labels)
    bd = BubbleDetector()

    X = []
    y = []
    for _, row in df.iterrows():
        patch = row['patch']
        label = row['label']
        if not os.path.exists(patch):
            continue
        region = np.asarray(__import__('cv2').imread(patch, 0))
        feat = bd._extract_features(region)
        X.append(feat)
        if label == 'marked':
            y.append(1)
        elif label == 'unmarked':
            y.append(0)
        else:
            # ignore 'ignore' labels
            continue

    X = np.array(X)
    y = np.array(y)

    if len(y) == 0:
        print('No labeled data found. Label patches first using the Streamlit app.')
        return

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print(classification_report(y_test, preds))

    ensure_dir(os.path.dirname(args.model_out) or '.')
    joblib.dump(clf, args.model_out)
    print(f'Saved model to {args.model_out}')


if __name__ == '__main__':
    main()
