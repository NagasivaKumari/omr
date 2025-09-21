from src.image_processor import ImageProcessor
from src.bubble_detector import BubbleDetector
import cv2

def main():
    ip = ImageProcessor()
    bd = BubbleDetector()
    bd.reload_model('models/bubble_classifier.pkl')

    img = cv2.imread('Set A/Set A/Img1.jpeg')
    proc, metrics = ip.process_image(img)
    gray = proc if len(proc.shape)==2 else cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)

    bs = bd.detect_bubbles(gray)
    bs = bd.classify_bubbles(bs)
    marked = sum(1 for b in bs if b.get('is_marked'))
    print('Detected', len(bs), 'bubbles; marked:', marked)

if __name__ == '__main__':
    main()
