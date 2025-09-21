"""
Bubble Detection and Classification for OMR Sheets
Uses OpenCV for detection and ML for classification
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
from scipy import ndimage
from scipy.spatial.distance import cdist
from scipy.stats import entropy
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
from keras.models import load_model

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BubbleDetector:
    """Bubble detector with ML-based classification"""
    
    def __init__(self, model_path: str = "models/bubble_classifier.pkl", cnn_model_path: str = "models/bubble_cnn.h5"):
        self.model_path = model_path
        self.cnn_model_path = cnn_model_path
        self.classifier = None
        self.cnn_model = None
        # Make area thresholds more permissive to accommodate different image scales
        self.min_bubble_area = 20
        self.max_bubble_area = 5000
        # Allow slightly less circular contours (hand-marked bubbles may be imperfect)
        self.min_circularity = 0.45
        
        # Load existing model if available
        self._load_model()
        self._load_cnn_model()

    def reload_model(self, model_path: Optional[str] = None):
        """Reload the ML model from disk (optional new path)"""
        if model_path:
            self.model_path = model_path
        self._load_model()
    
    def detect_bubbles(self, image: np.ndarray) -> List[Dict]:
        """Detect all bubbles in the OMR sheet with multi-scale contouring."""
        try:
            # Apply adaptive thresholding
            binary = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
            )

            # Multi-scale morphological operations
            kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            binary_small = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_small)
            binary_large = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_large)

            # Combine results from multiple scales
            combined_binary = cv2.bitwise_or(binary_small, binary_large)

            # Find contours
            contours, _ = cv2.findContours(combined_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            bubbles = []
            for contour in contours:
                bubble_info = self._analyze_contour(contour, image)
                if bubble_info:
                    bubbles.append(bubble_info)

            # Sort bubbles by position
            bubbles = self._sort_bubbles(bubbles)

            logger.info(f"Detected {len(bubbles)} potential bubbles")
            return bubbles

        except Exception as e:
            logger.error(f"Error in bubble detection: {e}")
            return []
    
    def _load_cnn_model(self):
        """Load the CNN model if available."""
        try:
            if os.path.exists(self.cnn_model_path):
                self.cnn_model = load_model(self.cnn_model_path)
                logger.info("Loaded trained CNN bubble classifier")
            else:
                logger.info("No trained CNN model found, using other methods")
        except Exception as e:
            logger.error(f"Error loading CNN model: {e}")
            self.cnn_model = None

    def classify_bubbles(self, bubbles: List[Dict]) -> List[Dict]:
        """Classify bubbles as marked or unmarked."""
        if not bubbles:
            return bubbles

        try:
            features = []
            for bubble in bubbles:
                feature_vector = self._extract_features(bubble['region'])
                features.append(feature_vector)

            if self.cnn_model:
                # Use CNN model for classification
                regions = np.array([self._resize_image(b['region'], (64, 64)) for b in bubbles])
                regions = regions / 255.0  # Normalize pixel values
                regions = regions.reshape((-1, 64, 64, 1))  # Add channel dimension
                predictions = self.cnn_model.predict(regions)

                for i, bubble in enumerate(bubbles):
                    bubble['is_marked'] = bool(np.argmax(predictions[i]))
                    bubble['confidence'] = float(np.max(predictions[i]))
            elif self.classifier:
                # Use RandomForest model for classification
                predictions = self.classifier.predict(features)
                probabilities = self.classifier.predict_proba(features)

                for i, bubble in enumerate(bubbles):
                    bubble['is_marked'] = bool(predictions[i])
                    bubble['confidence'] = float(max(probabilities[i]))
            else:
                # Rule-based classification
                for bubble in bubbles:
                    bubble['is_marked'] = self._rule_based_classification(bubble['region'])
                    bubble['confidence'] = 0.8

            return bubbles

        except Exception as e:
            logger.error(f"Error in bubble classification: {e}")
            for bubble in bubbles:
                bubble['is_marked'] = self._rule_based_classification(bubble['region'])
                bubble['confidence'] = 0.7
            return bubbles
    
    def organize_into_grid(self, bubbles: List[Dict], num_questions: int = 100, 
                          options_per_question: int = 4) -> List[List[Dict]]:
        """Organize bubbles into grid structure with improved clustering."""
        try:
            if not bubbles:
                return [[] for _ in range(num_questions)]

            coords = np.array([b['center'] for b in bubbles])
            n_bubbles = len(bubbles)

            # Choose number of clusters: ideally num_questions, but cannot exceed number of bubbles
            n_clusters = min(num_questions, n_bubbles)

            # Improved clustering: KMeans with fallback to DBSCAN
            labels = None
            try:
                kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init='auto')
                labels = kmeans.fit_predict(coords)
            except Exception as e:
                logger.warning(f"KMeans failed: {e}, falling back to DBSCAN")

            if labels is None:
                try:
                    eps = max(10.0, np.median(cdist(coords, coords)) * 1.5)
                    db = DBSCAN(eps=eps, min_samples=1)
                    labels = db.fit_predict(coords)
                except Exception as e:
                    logger.error(f"DBSCAN failed: {e}")
                    labels = None

            if labels is None:
                logger.error("Clustering failed, returning empty grid")
                return [[] for _ in range(num_questions)]

            # Group bubbles by cluster label
            clusters = {}
            for idx, label in enumerate(labels):
                clusters.setdefault(label, []).append(bubbles[idx])

            # Sort clusters by vertical position
            cluster_items = []
            for label, items in clusters.items():
                mean_y = np.mean([it['center'][1] for it in items])
                cluster_items.append((label, mean_y, items))

            cluster_items.sort(key=lambda x: x[1])

            # Build grid
            grid = []
            for _, _, items in cluster_items:
                items_sorted = sorted(items, key=lambda b: b['center'][0])
                grid.append(items_sorted[:options_per_question])

            while len(grid) < num_questions:
                grid.append([])

            if len(grid) > num_questions:
                grid = grid[:num_questions]

            return grid

        except Exception as e:
            logger.error(f"Error organizing bubbles: {e}")
            return [[] for _ in range(num_questions)]
    
    def extract_answers(self, bubble_grid: List[List[Dict]]) -> Tuple[List[int], List[float]]:
        """Extract answers and confidence scores from grid"""
        answers = []
        confidence_scores = []
        
        for question_bubbles in bubble_grid:
            if not question_bubbles:
                answers.append(-1)
                confidence_scores.append(0.0)
                continue
            
            # Find marked bubbles
            marked_bubbles = [b for b in question_bubbles if b.get('is_marked', False)]
            
            if not marked_bubbles:
                answers.append(-1)
                confidence_scores.append(0.0)
                continue
            
            # Select bubble with highest confidence
            best_bubble = max(marked_bubbles, key=lambda b: b.get('confidence', 0.0))
            answer_index = question_bubbles.index(best_bubble)
            
            answers.append(answer_index)
            confidence_scores.append(best_bubble.get('confidence', 0.0))
        
        return answers, confidence_scores
    
    def _analyze_contour(self, contour: np.ndarray, image: np.ndarray) -> Optional[Dict]:
        """Analyze contour to determine if it's a bubble"""
        try:
            area = cv2.contourArea(contour)
            
            if area < self.min_bubble_area or area > self.max_bubble_area:
                return None
            
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                return None
            
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            if circularity < self.min_circularity:
                return None
            
            # Get center
            M = cv2.moments(contour)
            if M["m00"] == 0:
                return None
            
            center_x = int(M["m10"] / M["m00"])
            center_y = int(M["m01"] / M["m00"])
            
            # Extract region
            region = self._extract_bubble_region(image, center_x, center_y, int(np.sqrt(area)))
            
            return {
                'center': (center_x, center_y),
                'area': area,
                'circularity': circularity,
                'region': region,
                'is_marked': None,
                'confidence': 0.0
            }
            
        except Exception as e:
            logger.error(f"Error analyzing contour: {e}")
            return None
    
    def _extract_bubble_region(self, image: np.ndarray, center_x: int, center_y: int, size: int) -> np.ndarray:
        """Extract region around bubble"""
        radius = size // 2 + 5
        y1 = max(0, center_y - radius)
        y2 = min(image.shape[0], center_y + radius)
        x1 = max(0, center_x - radius)
        x2 = min(image.shape[1], center_x + radius)
        
        return image[y1:y2, x1:x2]
    
    def _extract_features(self, region: np.ndarray) -> np.ndarray:
        """Extract features from bubble region using NumPy and SciPy"""
        if region.size == 0:
            return np.zeros(15)
        
        try:
            # Resize to standard size
            region = cv2.resize(region, (32, 32))
            
            features = []
            
            # Statistical features (NumPy)
            features.append(np.mean(region))
            features.append(np.std(region))
            features.append(np.median(region))
            features.append(np.min(region))
            features.append(np.max(region))
            
            # SciPy-based features
            # Entropy of the image
            hist, _ = np.histogram(region.flatten(), bins=256, range=(0, 256))
            hist = hist / hist.sum()  # Normalize
            features.append(entropy(hist + 1e-10))  # Add small value to avoid log(0)
            
            # Morphological features using SciPy
            # Erosion and dilation
            eroded = ndimage.binary_erosion(region < 128, structure=np.ones((3, 3)))
            dilated = ndimage.binary_dilation(region < 128, structure=np.ones((3, 3)))
            features.append(np.sum(eroded) / region.size)
            features.append(np.sum(dilated) / region.size)
            
            # Distance transform
            binary_region = region < 128
            if np.any(binary_region):
                dist_transform = ndimage.distance_transform_edt(binary_region)
                features.append(np.max(dist_transform))
                features.append(np.mean(dist_transform))
            else:
                features.extend([0.0, 0.0])
            
            # Histogram features
            hist = cv2.calcHist([region], [0], None, [8], [0, 256])
            features.extend(hist.flatten())
            
            # Edge density
            edges = cv2.Canny(region, 50, 150)
            edge_density = np.sum(edges > 0) / (region.shape[0] * region.shape[1])
            features.append(edge_density)
            
            # Fill to fixed size
            while len(features) < 15:
                features.append(0.0)
            
            return np.array(features[:15])
            
        except Exception as e:
            logger.error(f"Error extracting features: {e}")
            return np.zeros(15)
    
    def _rule_based_classification(self, region: np.ndarray) -> bool:
        """Rule-based classification as fallback"""
        if region.size == 0:
            return False
        
        try:
            mean_intensity = np.mean(region)
            std_intensity = np.std(region)

            # More permissive rule-based classification: lower threshold for mean intensity
            # and lower std requirement to accept faint or partially filled bubbles.
            return (mean_intensity < 140) and (std_intensity > 10)
        except:
            return False
    
    def _sort_bubbles(self, bubbles: List[Dict]) -> List[Dict]:
        """Sort bubbles by position"""
        def sort_key(bubble):
            center = bubble['center']
            row = center[1] // 30
            return (row, center[0])
        
        return sorted(bubbles, key=sort_key)
    
    def _load_model(self):
        """Load existing ML model"""
        try:
            if os.path.exists(self.model_path):
                self.classifier = joblib.load(self.model_path)
                logger.info("Loaded trained bubble classifier")
            else:
                logger.info("No trained model found, using rule-based classification")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.classifier = None

    def _resize_image(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resize image to target size while maintaining aspect ratio."""
        try:
            h, w = image.shape[:2]
            scale = min(target_size[0] / h, target_size[1] / w)
            new_h, new_w = int(h * scale), int(w * scale)
            resized = cv2.resize(image, (new_w, new_h))

            # Pad to target size
            delta_h = target_size[0] - new_h
            delta_w = target_size[1] - new_w
            top, bottom = delta_h // 2, delta_h - (delta_h // 2)
            left, right = delta_w // 2, delta_w - (delta_w // 2)

            return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
        except Exception as e:
            logger.error(f"Error resizing image: {e}")
            return np.zeros(target_size, dtype=np.uint8)
