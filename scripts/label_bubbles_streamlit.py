"""Streamlit app to label bubble patches as marked/unmarked/ignore

Run with:
    streamlit run scripts/label_bubbles_streamlit.py
"""
import streamlit as st
import os
import pandas as pd
from PIL import Image
import random
from PIL import ImageEnhance


PATCH_DIR = 'data/training/patches'
LABELS_CSV = 'data/training/labels.csv'


def load_metadata():
    meta_path = os.path.join(PATCH_DIR, 'metadata.json')
    if not os.path.exists(meta_path):
        return []
    import json
    with open(meta_path, 'r') as fh:
        return json.load(fh)


def augment_patch(image_path):
    """Apply random augmentations to the patch."""
    image = Image.open(image_path)

    # Random brightness adjustment
    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(random.uniform(0.8, 1.2))

    # Random contrast adjustment
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(random.uniform(0.8, 1.2))

    # Random rotation
    angle = random.choice([0, 90, 180, 270])
    image = image.rotate(angle)

    return image


def main():
    st.title('OMR Bubble Patch Labeler')

    meta = load_metadata()
    if not meta:
        st.warning(f'No metadata found in {PATCH_DIR}. Run the extractor first.')
        return

    df = pd.DataFrame(meta)

    if os.path.exists(LABELS_CSV):
        labels_df = pd.read_csv(LABELS_CSV)
    else:
        labels_df = pd.DataFrame(columns=['patch', 'label'])

    unlabelled = df[~df['patch'].isin(labels_df['patch'])]

    st.sidebar.markdown(f"Total patches: {len(df)}")
    st.sidebar.markdown(f"Unlabelled: {len(unlabelled)}")

    if len(unlabelled) == 0:
        st.success('All patches labeled')
        st.dataframe(labels_df)
        return

    row = unlabelled.iloc[0]
    patch = row['patch']

    # Display original and augmented patch
    st.image(Image.open(patch), width=160, caption="Original Patch")
    augmented_image = augment_patch(patch)
    st.image(augmented_image, width=160, caption="Augmented Patch")

    st.write('Source:', row.get('source_image'))
    st.write('Center:', row.get('center'))
    st.write('Rule-based suggestion:', row.get('is_marked_rule'))

    label = st.radio('Label', options=['marked', 'unmarked', 'ignore'])

    if st.button('Save label'):
        labels_df = pd.concat([labels_df, pd.DataFrame([{'patch': patch, 'label': label}])], ignore_index=True)
        labels_df.to_csv(LABELS_CSV, index=False)
        st.success('Saved')
        st.experimental_rerun()


if __name__ == '__main__':
    main()
