"""
Scoring Engine for OMR Evaluation
Handles answer key management and scoring calculations
"""

import json
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
import numpy as np
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AnswerKey:
    """Answer key for a specific sheet version"""
    version: str
    answers: List[int]
    subjects: List[str]
    questions_per_subject: int = 20
    total_questions: int = 100


@dataclass
class StudentResult:
    """Student evaluation result"""
    student_id: str
    sheet_version: str
    answers: List[int]
    subject_scores: Dict[str, int]
    total_score: int
    confidence_scores: List[float]
    flagged_questions: List[int]
    timestamp: str = ""
    processing_time: float = 0.0


class ScoringEngine:
    """Scoring engine with comprehensive result analysis"""
    
    def __init__(self):
        self.answer_keys: Dict[str, AnswerKey] = {}
        self.subjects = ["Mathematics", "Statistics", "Programming", "Data Science", "Machine Learning"]
        self.questions_per_subject = 20
        self.total_questions = 100
        
    def load_answer_key(self, version: str, answers: List[int], subjects: Optional[List[str]] = None) -> bool:
        """Load answer key for a specific sheet version"""
        try:
            if len(answers) != self.total_questions:
                logger.error(f"Answer key must have {self.total_questions} answers, got {len(answers)}")
                return False
            
            if subjects is None:
                subjects = self.subjects.copy()
            
            self.answer_keys[version] = AnswerKey(
                version=version,
                answers=answers,
                subjects=subjects,
                questions_per_subject=self.questions_per_subject,
                total_questions=self.total_questions
            )
            
            logger.info(f"Answer key loaded for version {version}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading answer key: {e}")
            return False
    
    def load_answer_key_from_file(self, file_path: str) -> bool:
        """Load answer key from JSON file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            version = data.get('version')
            answers = data.get('answers')
            subjects = data.get('subjects')
            
            if not version or not answers:
                logger.error("Invalid answer key file format")
                return False
            
            return self.load_answer_key(version, answers, subjects)
            
        except Exception as e:
            logger.error(f"Error loading answer key from file: {e}")
            return False
    
    def evaluate_student(self, student_id: str, sheet_version: str, 
                        answers: List[int], confidence_scores: List[float],
                        confidence_threshold: float = 0.7) -> Optional[StudentResult]:
        """Evaluate a student's answers against the answer key"""
        try:
            # Validate inputs
            if len(answers) != self.total_questions:
                logger.error(f"Student answers must have {self.total_questions} answers, got {len(answers)}")
                return None
            
            if len(confidence_scores) != self.total_questions:
                logger.error(f"Confidence scores must have {self.total_questions} values, got {len(confidence_scores)}")
                return None
            
            # Get answer key
            if sheet_version not in self.answer_keys:
                logger.error(f"No answer key found for version {sheet_version}")
                return None
            
            answer_key = self.answer_keys[sheet_version]
            
            # Calculate scores
            subject_scores = self._calculate_subject_scores(answers, answer_key)
            total_score = sum(subject_scores.values())
            
            # Identify flagged questions
            flagged_questions = [
                i for i, conf in enumerate(confidence_scores) 
                if conf < confidence_threshold
            ]
            
            result = StudentResult(
                student_id=student_id,
                sheet_version=sheet_version,
                answers=answers,
                subject_scores=subject_scores,
                total_score=total_score,
                confidence_scores=confidence_scores,
                flagged_questions=flagged_questions,
                timestamp=datetime.now().isoformat()
            )
            
            logger.info(f"Evaluated student {student_id}: {total_score}/100")
            return result
            
        except Exception as e:
            logger.error(f"Error evaluating student: {e}")
            return None
    
    def _calculate_subject_scores(self, student_answers: List[int], answer_key: AnswerKey) -> Dict[str, int]:
        """Calculate scores for each subject"""
        subject_scores = {}
        
        for i, subject in enumerate(answer_key.subjects):
            start_idx = i * self.questions_per_subject
            end_idx = start_idx + self.questions_per_subject
            
            # Get answers for this subject
            student_subject_answers = student_answers[start_idx:end_idx]
            correct_subject_answers = answer_key.answers[start_idx:end_idx]
            
            # Calculate score
            score = sum(1 for student_ans, correct_ans in zip(student_subject_answers, correct_subject_answers)
                       if student_ans == correct_ans)
            
            subject_scores[subject] = score
        
        return subject_scores
    
    def generate_summary_report(self, results: List[StudentResult]) -> Dict[str, any]:
        """Generate summary statistics"""
        if not results:
            return {}
        
        try:
            # Overall statistics
            total_students = len(results)
            total_scores = [r.total_score for r in results]
            
            summary = {
                'total_students': total_students,
                'total_score_stats': {
                    'mean': float(np.mean(total_scores)),
                    'median': float(np.median(total_scores)),
                    'std': float(np.std(total_scores)),
                    'min': int(min(total_scores)),
                    'max': int(max(total_scores))
                },
                'subject_stats': {},
                'flagged_questions_count': sum(len(r.flagged_questions) for r in results),
                'sheet_versions': list(set(r.sheet_version for r in results))
            }
            
            # Subject-wise statistics
            subjects = self.subjects
            for subject in subjects:
                subject_scores = [r.subject_scores.get(subject, 0) for r in results]
                summary['subject_stats'][subject] = {
                    'mean': float(np.mean(subject_scores)),
                    'median': float(np.median(subject_scores)),
                    'std': float(np.std(subject_scores)),
                    'min': int(min(subject_scores)),
                    'max': int(max(subject_scores))
                }
            
            return summary
            
        except Exception as e:
            logger.error(f"Error generating summary report: {e}")
            return {}
    
    def export_results_to_csv(self, results: List[StudentResult], file_path: str) -> bool:
        """Export results to CSV file"""
        try:
            # Prepare data for DataFrame
            data = []
            for result in results:
                row = {
                    'student_id': result.student_id,
                    'sheet_version': result.sheet_version,
                    'total_score': result.total_score,
                    'flagged_questions_count': len(result.flagged_questions),
                    'avg_confidence': float(np.mean(result.confidence_scores)),
                    'min_confidence': float(np.min(result.confidence_scores))
                }
                
                # Add subject scores
                for subject, score in result.subject_scores.items():
                    row[f'{subject}_score'] = score
                
                data.append(row)
            
            # Create DataFrame and save
            df = pd.DataFrame(data)
            df.to_csv(file_path, index=False)
            
            logger.info(f"Results exported to {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error exporting results to CSV: {e}")
            return False
    
    def export_results_to_excel(self, results: List[StudentResult], file_path: str) -> bool:
        """Export results to Excel file"""
        try:
            with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
                # Main results sheet
                data = []
                for result in results:
                    row = {
                        'student_id': result.student_id,
                        'sheet_version': result.sheet_version,
                        'total_score': result.total_score,
                        'flagged_questions_count': len(result.flagged_questions),
                        'avg_confidence': float(np.mean(result.confidence_scores)),
                        'min_confidence': float(np.min(result.confidence_scores))
                    }
                    
                    # Add subject scores
                    for subject, score in result.subject_scores.items():
                        row[f'{subject}_score'] = score
                    
                    data.append(row)
                
                df_results = pd.DataFrame(data)
                df_results.to_excel(writer, sheet_name='Results', index=False)
                
                # Summary statistics sheet
                summary = self.generate_summary_report(results)
                if summary:
                    summary_data = []
                    summary_data.append(['Total Students', summary['total_students']])
                    summary_data.append(['Mean Score', summary['total_score_stats']['mean']])
                    summary_data.append(['Median Score', summary['total_score_stats']['median']])
                    summary_data.append(['Std Deviation', summary['total_score_stats']['std']])
                    summary_data.append(['Min Score', summary['total_score_stats']['min']])
                    summary_data.append(['Max Score', summary['total_score_stats']['max']])
                    summary_data.append(['Flagged Questions', summary['flagged_questions_count']])
                    
                    df_summary = pd.DataFrame(summary_data, columns=['Metric', 'Value'])
                    df_summary.to_excel(writer, sheet_name='Summary', index=False)
            
            logger.info(f"Results exported to {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error exporting results to Excel: {e}")
            return False
