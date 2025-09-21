"""
Image Processing Module for OMR Sheets
Handles preprocessing, correction, and enhancement of OMR sheet images
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any
import logging
import fitz  # PyMuPDF
import pdfplumber
from PIL import Image
import io

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageProcessor:
    """Image processor for OMR sheets with quality assessment and PDF support"""
    
    def __init__(self, target_width: int = 800, target_height: int = 1000):
        self.target_width = target_width
        self.target_height = target_height
        
    def process_image(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Main image processing pipeline
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Tuple of (processed_image, metrics)
        """
        try:
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Calculate initial metrics
            metrics = self._calculate_metrics(gray)
            
            # Enhance image quality
            enhanced = self._enhance_image(gray)
            
            # Correct perspective
            corrected = self._correct_perspective(enhanced)
            
            # Resize to target dimensions
            final = cv2.resize(corrected, (self.target_width, self.target_height))
            
            # Final metrics
            final_metrics = self._calculate_metrics(final)
            
            return final, final_metrics
            
        except Exception as e:
            logger.error(f"Error in image processing: {e}")
            return image, {}
    
    def _calculate_metrics(self, image: np.ndarray) -> Dict[str, Any]:
        """Calculate image quality metrics"""
        try:
            brightness = np.mean(image)
            contrast = np.std(image)
            sharpness = cv2.Laplacian(image, cv2.CV_64F).var()
            
            return {
                'brightness': float(brightness),
                'contrast': float(contrast),
                'sharpness': float(sharpness),
                'quality_score': min(1.0, max(0.0, (brightness - 50) / 100 + contrast / 50 + sharpness / 1000))
            }
        except:
            return {'brightness': 0, 'contrast': 0, 'sharpness': 0, 'quality_score': 0}
    
    def _enhance_image(self, image: np.ndarray) -> np.ndarray:
        """Enhance image quality with adaptive preprocessing."""
        try:
            # Adjust brightness if too dark
            if np.mean(image) < 80:
                image = cv2.convertScaleAbs(image, alpha=1.2, beta=20)

            # Enhance contrast using CLAHE
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(image)

            # Adaptive morphological operations for noise reduction
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel, iterations=1)

            # Reduce noise
            denoised = cv2.medianBlur(enhanced, 3)

            return denoised
        except Exception as e:
            logger.error(f"Error in image enhancement: {e}")
            return image
    
    def _correct_perspective(self, image: np.ndarray) -> np.ndarray:
        """Correct perspective distortion with enhanced robustness."""
        try:
            # Detect edges
            edges = cv2.Canny(image, 50, 150)

            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Find largest rectangular contour
            largest_contour = self._find_largest_rectangle(contours)

            if largest_contour is not None:
                corners = self._get_corner_points(largest_contour)
                if len(corners) == 4:
                    return self._apply_perspective_transform(image, corners)

            # Fallback: try to detect fiducial markers (squares/circles at corners)
            fiducials = self._detect_fiducials(image)
            if fiducials is not None and len(fiducials) == 4:
                return self._apply_perspective_transform(image, fiducials)

            # Additional fallback: template matching for alignment
            template = self._load_alignment_template()
            if template is not None:
                aligned = self._template_match_alignment(image, template)
                if aligned is not None:
                    return aligned

            return image
        except Exception as e:
            logger.error(f"Error in perspective correction: {e}")
            return image

    def _load_alignment_template(self) -> Optional[np.ndarray]:
        """Load a predefined alignment template for fallback alignment."""
        try:
            # Example: Load a template image from disk or predefined location
            template_path = "data/templates/alignment_template.png"
            template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
            return template
        except Exception as e:
            logger.error(f"Error loading alignment template: {e}")
            return None

    def _template_match_alignment(self, image: np.ndarray, template: np.ndarray) -> Optional[np.ndarray]:
        """Align image using template matching."""
        try:
            result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)

            if max_val > 0.8:  # Confidence threshold
                h, w = template.shape
                top_left = max_loc
                bottom_right = (top_left[0] + w, top_left[1] + h)

                # Define corners based on template match
                corners = np.array([
                    [top_left[0], top_left[1]],
                    [bottom_right[0], top_left[1]],
                    [bottom_right[0], bottom_right[1]],
                    [top_left[0], bottom_right[1]]
                ], dtype=np.float32)

                return self._apply_perspective_transform(image, corners)

            return None
        except Exception as e:
            logger.error(f"Error in template matching alignment: {e}")
            return None

    def _detect_fiducials(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Detect fiducial markers at approximate corners and return ordered corner points.

        Strategy:
        - Adaptive threshold the image
        - Find contours and select those with roughly square aspect ratio and large area
        - Choose up to 8 candidates, then pick 4 by spatial extremes
        """
        try:
            # Threshold to find dark markers
            th = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 10)

            # Morph to consolidate
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)

            contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            candidates = []
            h, w = image.shape[:2]
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < (w * h) * 0.0005:  # skip tiny
                    continue
                x, y, cw, ch = cv2.boundingRect(cnt)
                ar = cw / float(ch) if ch > 0 else 0
                # approximate square or circle
                if 0.6 <= ar <= 1.6:
                    M = cv2.moments(cnt)
                    if M['m00'] == 0:
                        continue
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    candidates.append((cx, cy, area, (x, y, cw, ch)))

            if not candidates:
                return None

            # Pick four furthest-apart candidates by splitting into quadrants
            # Sort by x+y (top-left to bottom-right) to get rough ordering
            candidates.sort(key=lambda c: (c[1], c[0]))
            # If more than 8, take largest 8 areas
            candidates = sorted(candidates, key=lambda c: c[2], reverse=True)[:8]

            pts = [(c[0], c[1]) for c in candidates]
            pts = np.array(pts)

            # Use simple heuristic to select corner points: find extreme in four directions
            sum_coords = pts.sum(axis=1)
            diff_coords = np.diff(pts, axis=1).reshape(-1)

            tl = pts[np.argmin(sum_coords)]
            br = pts[np.argmax(sum_coords)]
            tr = pts[np.argmin(diff_coords)]
            bl = pts[np.argmax(diff_coords)]

            ordered = np.array([tl, tr, br, bl], dtype=np.float32)

            # Validate that corners are reasonably spaced (not duplicates)
            d01 = np.linalg.norm(ordered[0] - ordered[1])
            d12 = np.linalg.norm(ordered[1] - ordered[2])
            if d01 < 10 or d12 < 10:
                return None

            return ordered

        except Exception:
            return None
    
    def _find_largest_rectangle(self, contours) -> Optional[np.ndarray]:
        """Find the largest rectangular contour"""
        if not contours:
            return None
        
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        for contour in contours[:5]:
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            if len(approx) == 4:
                return approx
        
        return None
    
    def _get_corner_points(self, contour: np.ndarray) -> np.ndarray:
        """Extract and order corner points"""
        points = contour.reshape(-1, 2)
        
        # Order as: top-left, top-right, bottom-right, bottom-left
        ordered_points = []
        
        # Find top-left (min x + min y)
        top_left = min(points, key=lambda p: p[0] + p[1])
        ordered_points.append(top_left)
        
        # Find top-right (max x + min y)
        top_right = max(points, key=lambda p: p[0] - p[1])
        ordered_points.append(top_right)
        
        # Find bottom-right (max x + max y)
        bottom_right = max(points, key=lambda p: p[0] + p[1])
        ordered_points.append(bottom_right)
        
        # Find bottom-left (min x + max y)
        bottom_left = min(points, key=lambda p: p[0] - p[1])
        ordered_points.append(bottom_left)
        
        return np.array(ordered_points, dtype=np.float32)
    
    def _apply_perspective_transform(self, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """Apply perspective transformation"""
        dst_points = np.array([
            [0, 0],
            [self.target_width, 0],
            [self.target_width, self.target_height],
            [0, self.target_height]
        ], dtype=np.float32)
        
        matrix = cv2.getPerspectiveTransform(corners, dst_points)
        transformed = cv2.warpPerspective(image, matrix, (self.target_width, self.target_height))
        
        return transformed
    
    def process_pdf(self, pdf_path: str, page_number: int = 0) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Process PDF file and extract image from specified page
        
        Args:
            pdf_path: Path to PDF file
            page_number: Page number to extract (0-based)
            
        Returns:
            Tuple of (processed_image, metrics)
        """
        try:
            # Try PyMuPDF first
            try:
                doc = fitz.open(pdf_path)
                page = doc[page_number]
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better quality
                img_data = pix.tobytes("png")
                doc.close()
                
                # Convert to numpy array
                nparr = np.frombuffer(img_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                logger.info(f"Successfully extracted page {page_number} from PDF using PyMuPDF")
                
            except Exception as e:
                logger.warning(f"PyMuPDF failed: {e}, trying pdfplumber")
                
                # Fallback to pdfplumber
                try:
                    with pdfplumber.open(pdf_path) as pdf:
                        page = pdf.pages[page_number]
                        # Convert to image
                        pil_image = page.to_image(resolution=200)
                        image = cv2.cvtColor(np.array(pil_image.original), cv2.COLOR_RGB2BGR)
                    logger.info(f"Successfully extracted page {page_number} from PDF using pdfplumber")
                except Exception as pdfplumber_error:
                    logger.error(f"pdfplumber failed: {pdfplumber_error}")
                    # Return a blank image as fallback
                    blank_image = np.ones((self.target_height, self.target_width, 3), dtype=np.uint8) * 255
                    return blank_image, {'error': str(pdfplumber_error)}
            
            # Process the extracted image
            return self.process_image(image)
            
        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            # Return a blank image as fallback
            blank_image = np.ones((self.target_height, self.target_width, 3), dtype=np.uint8) * 255
            return blank_image, {'error': str(e)}
    
    def process_pdf_bytes(self, pdf_bytes: bytes, page_number: int = 0) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Process PDF from bytes and extract image from specified page
        
        Args:
            pdf_bytes: PDF file as bytes
            page_number: Page number to extract (0-based)
            
        Returns:
            Tuple of (processed_image, metrics)
        """
        try:
            # Try PyMuPDF first
            try:
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                page = doc[page_number]
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better quality
                img_data = pix.tobytes("png")
                doc.close()
                
                # Convert to numpy array
                nparr = np.frombuffer(img_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                logger.info(f"Successfully extracted page {page_number} from PDF bytes using PyMuPDF")
                
            except Exception as e:
                logger.warning(f"PyMuPDF failed: {e}, trying pdfplumber")
                
                # Fallback to pdfplumber
                try:
                    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                        page = pdf.pages[page_number]
                        # Convert to image
                        pil_image = page.to_image(resolution=200)
                        image = cv2.cvtColor(np.array(pil_image.original), cv2.COLOR_RGB2BGR)
                    
                    logger.info(f"Successfully extracted page {page_number} from PDF bytes using pdfplumber")
                except Exception as pdfplumber_error:
                    logger.error(f"pdfplumber failed: {pdfplumber_error}")
                    # Return a blank image as fallback
                    blank_image = np.ones((self.target_height, self.target_width, 3), dtype=np.uint8) * 255
                    return blank_image, {'error': str(pdfplumber_error)}
            
            # Process the extracted image
            return self.process_image(image)
            
        except Exception as e:
            logger.error(f"Error processing PDF bytes: {e}")
            # Return a blank image as fallback
            blank_image = np.ones((self.target_height, self.target_width, 3), dtype=np.uint8) * 255
            return blank_image, {'error': str(e)}
