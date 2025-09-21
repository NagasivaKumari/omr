"""
Main OMR Processing Pipeline
Orchestrates the complete OMR evaluation workflow
"""

import cv2
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Any
import json
import os
from datetime import datetime
import time

from .image_processor import ImageProcessor
from .bubble_detector import BubbleDetector
from .scoring_engine import ScoringEngine, StudentResult

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OMRProcessor:
    """Main OMR processing pipeline"""
    
    def __init__(self, output_dir: str = "data/output", debug_dir: str = "data/debug", model_type: str = "RandomForest"):
        self.output_dir = output_dir
        self.debug_dir = debug_dir
        self.model_type = model_type

        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(debug_dir, exist_ok=True)
        
        # Initialize components
        self.image_processor = ImageProcessor()
        self.bubble_detector = BubbleDetector()
        self.scoring_engine = ScoringEngine()

        # Load models
        self.random_forest_model = self._load_model("models/bubble_classifier.pkl")
        self.cnn_model = self._load_model("models/bubble_cnn.h5")

        # Load answer keys
        self._load_answer_keys()
        
        logger.info("OMR Processor initialized")
    
    def _load_model(self, model_path: str):
        """Load a model from the given path"""
        try:
            if model_path.endswith(".pkl"):
                import joblib
                return joblib.load(model_path)
            elif model_path.endswith(".h5"):
                from keras.models import load_model
                return load_model(model_path)
            else:
                logger.error(f"Unsupported model format: {model_path}")
        except FileNotFoundError:
            logger.error(f"Model file not found: {model_path}")
            return None
        except Exception as e:
            logger.error(f"Error loading model {model_path}: {e}")
            return None

    def process_omr_sheet(self, image: np.ndarray, student_id: str, 
                         sheet_version: str, confidence_threshold: float = 0.7) -> Optional[StudentResult]:
        """Process a single OMR sheet"""
        import time
        start_time = time.time()
        
        try:
            logger.info(f"Processing OMR sheet for student {student_id}")
            
            # Step 1: Image preprocessing
            processed_image, image_metrics = self.image_processor.process_image(image)
            
            # Step 2: Bubble detection
            bubbles = self.bubble_detector.detect_bubbles(processed_image)
            
            if not bubbles:
                logger.error("No bubbles detected")
                return None
            
            # Step 3: Bubble classification
            model = self.random_forest_model if self.model_type == "RandomForest" else self.cnn_model
            classified_bubbles = self.bubble_detector.classify_bubbles(bubbles, model)
            
            # Step 4: Organize into grid
            bubble_grid = self.bubble_detector.organize_into_grid(classified_bubbles)
            
            # Step 5: Extract answers
            answers, confidence_scores = self.bubble_detector.extract_answers(bubble_grid)
            
            # Step 6: Evaluate against answer key
            result = self.scoring_engine.evaluate_student(
                student_id=student_id,
                sheet_version=sheet_version,
                answers=answers,
                confidence_scores=confidence_scores,
                confidence_threshold=confidence_threshold
            )
            
            if result:
                # Add processing time
                processing_time = time.time() - start_time
                result.processing_time = processing_time
                
                # Save debug image (annotated with question numbers)
                self._save_debug_image(processed_image, bubble_grid, student_id)
                
                # Save result
                self._save_result(result)
                
                logger.info(f"Successfully processed student {student_id}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing OMR sheet: {e}")
            return None
    
    def batch_process(self, images: List[np.ndarray], student_ids: List[str], 
                     sheet_versions: List[str], confidence_threshold: float = 0.7) -> List[StudentResult]:
        """Process multiple OMR sheets in batch"""
        results = []
        
        for i, (image, student_id, sheet_version) in enumerate(zip(images, student_ids, sheet_versions)):
            logger.info(f"Processing sheet {i+1}/{len(images)}: {student_id}")
            
            result = self.process_omr_sheet(image, student_id, sheet_version, confidence_threshold)
            
            if result:
                results.append(result)
            else:
                logger.warning(f"Failed to process sheet for student {student_id}")
        
        logger.info(f"Batch processing completed: {len(results)}/{len(images)} successful")
        return results
    
    def load_answer_key(self, version: str, answers: List[int], subjects: Optional[List[str]] = None) -> bool:
        """Load answer key for a specific sheet version"""
        return self.scoring_engine.load_answer_key(version, answers, subjects)
    
    def load_answer_key_from_file(self, file_path: str) -> bool:
        """Load answer key from JSON file"""
        return self.scoring_engine.load_answer_key_from_file(file_path)
    
    def get_available_versions(self) -> List[str]:
        """Get list of available answer key versions"""
        return list(self.scoring_engine.answer_keys.keys())
    
    def export_results(self, results: List[StudentResult], format_type: str = "csv") -> str:
        """Export results to file"""
        if not results:
            return ""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"omr_results_{timestamp}.{format_type}"
        file_path = os.path.join(self.output_dir, filename)
        
        if format_type.lower() == "csv":
            success = self.scoring_engine.export_results_to_csv(results, file_path)
        else:
            success = self.scoring_engine.export_results_to_excel(results, file_path)
        
        if success:
            logger.info(f"Results exported to {file_path}")
            return file_path
        else:
            logger.error("Failed to export results")
            return ""
    
    def generate_summary_report(self, results: List[StudentResult]) -> Dict[str, Any]:
        """Generate summary statistics"""
        return self.scoring_engine.generate_summary_report(results)
    
    def _load_answer_keys(self):
        """Load answer keys from data directory"""
        answer_keys_dir = "data/answer_keys"
        if os.path.exists(answer_keys_dir):
            for filename in os.listdir(answer_keys_dir):
                if filename.endswith('.json'):
                    file_path = os.path.join(answer_keys_dir, filename)
                    try:
                        self.scoring_engine.load_answer_key_from_file(file_path)
                        logger.info(f"Loaded answer key: {filename}")
                    except Exception as e:
                        logger.warning(f"Failed to load answer key {filename}: {e}")
    
    def _save_debug_image(self, processed_image: np.ndarray, bubbles: List[Dict], student_id: str):
        """Save debug image with bubble overlays"""
        try:
            debug_image = processed_image.copy()
            if len(debug_image.shape) == 2:
                debug_image = cv2.cvtColor(debug_image, cv2.COLOR_GRAY2BGR)
            
            # If bubbles is a grid (list of lists), annotate question numbers
            if isinstance(bubbles, list) and bubbles and isinstance(bubbles[0], list):
                for q_idx, question_bubbles in enumerate(bubbles):
                    if not question_bubbles:
                        continue
                    # Label the cluster by the mean center
                    mean_x = int(np.mean([b['center'][0] for b in question_bubbles]))
                    mean_y = int(np.mean([b['center'][1] for b in question_bubbles]))
                    label = f"Q{q_idx+1}"
                    cv2.putText(debug_image, label, (mean_x - 20, mean_y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

                    for bubble in question_bubbles:
                        center = bubble['center']
                        is_marked = bubble.get('is_marked', False)
                        confidence = bubble.get('confidence', 0.0)

                        # Choose color based on marking status
                        color = (0, 255, 0) if is_marked else (0, 0, 255)

                        # Draw circle for each option
                        cv2.circle(debug_image, center, 8, color, 2)

                        # Draw confidence text
                        text = f"{confidence:.2f}"
                        cv2.putText(debug_image, text, (center[0] + 10, center[1]),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            else:
                # Draw bubbles
                for bubble in bubbles:
                    center = bubble['center']
                    is_marked = bubble.get('is_marked', False)
                    confidence = bubble.get('confidence', 0.0)

                    # Choose color based on marking status
                    color = (0, 255, 0) if is_marked else (0, 0, 255)

                    # Draw circle
                    cv2.circle(debug_image, center, 8, color, 2)

                    # Draw confidence text
                    text = f"{confidence:.2f}"
                    cv2.putText(debug_image, text, (center[0] + 10, center[1]), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Save debug image
            debug_filename = f"{student_id}_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            debug_path = os.path.join(self.debug_dir, debug_filename)
            cv2.imwrite(debug_path, debug_image)
            
        except Exception as e:
            logger.error(f"Error saving debug image: {e}")
    
    def _save_result(self, result: StudentResult):
        """Save processing result to JSON file"""
        try:
            result_data = {
                'student_id': result.student_id,
                'sheet_version': result.sheet_version,
                'answers': result.answers,
                'subject_scores': result.subject_scores,
                'total_score': result.total_score,
                'confidence_scores': result.confidence_scores,
                'flagged_questions': result.flagged_questions,
                'timestamp': result.timestamp
            }
            
            result_filename = f"{result.student_id}_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            result_path = os.path.join(self.output_dir, result_filename)
            
            with open(result_path, 'w') as f:
                json.dump(result_data, f, indent=2)
            
            logger.info(f"Result saved to {result_path}")
            
        except Exception as e:
            logger.error(f"Error saving result: {e}")
