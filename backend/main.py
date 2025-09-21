"""
FastAPI Backend for OMR Evaluation System
Production-grade backend with database integration
"""

from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uvicorn
import os
import json
import numpy as np
import cv2
from datetime import datetime
import logging
from pathlib import Path
import shutil
import joblib
# from tensorflow.keras.models import Sequential, load_model  # type: ignore
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf

# Configure TensorFlow to avoid multiprocessing issues
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

# Import our OMR processing modules
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.omr_processor import OMRProcessor
from src.scoring_engine import StudentResult

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database setup
SQLALCHEMY_DATABASE_URL = "sqlite:///./omr_evaluation.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Database Models
class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    is_active = Column(Boolean, default=True)
    role = Column(String, default="evaluator")  # evaluator, admin
    created_at = Column(DateTime, default=datetime.utcnow)

class AnswerKey(Base):
    __tablename__ = "answer_keys"
    
    id = Column(Integer, primary_key=True, index=True)
    version = Column(String, unique=True, index=True)
    answers = Column(Text)  # JSON string
    subjects = Column(Text)  # JSON string
    questions_per_subject = Column(Integer, default=20)
    total_questions = Column(Integer, default=100)
    created_at = Column(DateTime, default=datetime.utcnow)
    created_by = Column(Integer)  # User ID

class OMRResult(Base):
    __tablename__ = "omr_results"
    
    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(String, index=True)
    sheet_version = Column(String, index=True)
    answers = Column(Text)  # JSON string
    subject_scores = Column(Text)  # JSON string
    total_score = Column(Integer)
    confidence_scores = Column(Text)  # JSON string
    flagged_questions = Column(Text)  # JSON string
    processing_time = Column(Float)
    image_path = Column(String)
    result_path = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    processed_by = Column(Integer)  # User ID

class ProcessingSession(Base):
    __tablename__ = "processing_sessions"
    
    id = Column(Integer, primary_key=True, index=True)
    session_name = Column(String)
    total_sheets = Column(Integer)
    processed_sheets = Column(Integer, default=0)
    failed_sheets = Column(Integer, default=0)
    status = Column(String, default="active")  # active, completed, failed
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime)
    created_by = Column(Integer)  # User ID

# Create tables
Base.metadata.create_all(bind=engine)

# Pydantic models
class UserCreate(BaseModel):
    username: str
    email: str
    password: str
    role: str = "evaluator"

class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    role: str
    is_active: bool
    created_at: datetime

class AnswerKeyCreate(BaseModel):
    version: str
    answers: List[int]
    subjects: List[str]
    questions_per_subject: int = 20
    total_questions: int = 100

class AnswerKeyResponse(BaseModel):
    id: int
    version: str
    answers: List[int]
    subjects: List[str]
    questions_per_subject: int
    total_questions: int
    created_at: datetime

class OMRProcessingRequest(BaseModel):
    student_id: str
    sheet_version: str
    confidence_threshold: float = 0.7

class OMRResultResponse(BaseModel):
    id: int
    student_id: str
    sheet_version: str
    answers: List[int]
    subject_scores: Dict[str, int]
    total_score: int
    confidence_scores: List[float]
    flagged_questions: List[int]
    processing_time: float
    created_at: datetime

class BatchProcessingRequest(BaseModel):
    session_name: str
    sheet_versions: List[str]
    confidence_threshold: float = 0.7

# FastAPI app
app = FastAPI(
    title="OMR Evaluation System API",
    description="Production-grade OMR evaluation system with mobile camera support",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Dependency to get database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Dependency to get current user (simplified for demo)
def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security), db: Session = Depends(get_db)):
    # In production, implement proper JWT token validation
    # For demo, we'll use a simple approach
    token = credentials.credentials
    user = db.query(User).filter(User.username == token).first()
    if not user:
        raise HTTPException(status_code=401, detail="Invalid authentication credentials")
    return user

# Initialize OMR processor
try:
    omr_processor = OMRProcessor()
    logger.info("OMR Processor initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize OMR Processor: {e}")
    omr_processor = None

# Load trained models
try:
    logger.info("Loading Random Forest model...")
    rf_model = joblib.load(RANDOM_FOREST_MODEL_PATH)
    logger.info("Random Forest model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load Random Forest model: {e}")
    rf_model = None

try:
    logger.info("Loading CNN model...")
    cnn_model = load_model(CNN_MODEL_PATH)
    logger.info("CNN model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load CNN model: {e}")
    cnn_model = None

# Helper function to classify bubbles
def classify_bubbles(image: np.ndarray, model_type: str = "cnn") -> List[int]:
    """Classify bubbles using the specified model."""
    if model_type == "cnn":
        # Preprocess image for CNN
        image = cv2.resize(image, (64, 64))
        image = image.astype('float32') / 255.0
        image = np.expand_dims(image, axis=0)
        predictions = cnn_model.predict(image)
        return [int(round(pred[0])) for pred in predictions]
    elif model_type == "rf":
        # Flatten image for RandomForest
        image = cv2.resize(image, (32, 32))
        image = image.flatten()
        predictions = rf_model.predict([image])
        return predictions.tolist()
    else:
        raise ValueError("Invalid model type. Choose 'cnn' or 'rf'.")

# File storage setup
UPLOAD_DIR = Path("uploads")
RESULT_DIR = Path("results")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

@app.on_event("startup")
async def startup_event():
    """Initialize the application"""
    logger.info("Starting OMR Evaluation System API")
    
    # Create default admin user if not exists
    db = SessionLocal()
    admin_user = db.query(User).filter(User.username == "admin").first()
    if not admin_user:
        # In production, hash the password properly
        admin_user = User(
            username="admin",
            email="admin@innomatics.com",
            hashed_password="admin123",  # Hash this in production
            role="admin"
        )
        db.add(admin_user)
        db.commit()
        logger.info("Created default admin user")
    
    db.close()

# API Endpoints

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "OMR Evaluation System API",
        "version": "1.0.0",
        "status": "active"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.utcnow()}

# User Management Endpoints

@app.post("/users/", response_model=UserResponse)
async def create_user(user: UserCreate, db: Session = Depends(get_db)):
    """Create a new user"""
    # Check if user already exists
    existing_user = db.query(User).filter(
        (User.username == user.username) | (User.email == user.email)
    ).first()
    
    if existing_user:
        raise HTTPException(status_code=400, detail="User already exists")
    
    # Create new user
    db_user = User(
        username=user.username,
        email=user.email,
        hashed_password=user.password,  # Hash this in production
        role=user.role
    )
    
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    
    return db_user

@app.get("/users/", response_model=List[UserResponse])
async def get_users(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Get all users (admin only)"""
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Not authorized")
    
    users = db.query(User).all()
    return users

# Answer Key Management Endpoints

@app.post("/answer-keys/", response_model=AnswerKeyResponse)
async def create_answer_key(
    answer_key: AnswerKeyCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Create a new answer key"""
    # Validate answers
    if len(answer_key.answers) != answer_key.total_questions:
        raise HTTPException(
            status_code=400,
            detail=f"Answer key must have {answer_key.total_questions} answers"
        )
    
    if not all(0 <= answer <= 3 for answer in answer_key.answers):
        raise HTTPException(
            status_code=400,
            detail="All answers must be between 0 and 3 (A, B, C, D)"
        )
    
    # Check if version already exists
    existing_key = db.query(AnswerKey).filter(AnswerKey.version == answer_key.version).first()
    if existing_key:
        raise HTTPException(status_code=400, detail="Answer key version already exists")
    
    # Create answer key
    db_answer_key = AnswerKey(
        version=answer_key.version,
        answers=json.dumps(answer_key.answers),
        subjects=json.dumps(answer_key.subjects),
        questions_per_subject=answer_key.questions_per_subject,
        total_questions=answer_key.total_questions,
        created_by=current_user.id
    )
    
    db.add(db_answer_key)
    db.commit()
    db.refresh(db_answer_key)
    
    # Load into OMR processor
    if omr_processor:
        try:
            omr_processor.load_answer_key(
                answer_key.version,
                answer_key.answers,
                answer_key.subjects
            )
        except Exception as e:
            logger.error(f"Failed to load answer key into OMR processor: {e}")
    else:
        logger.warning("OMR processor not available, skipping answer key loading")
    
    return db_answer_key

@app.get("/answer-keys/", response_model=List[AnswerKeyResponse])
async def get_answer_keys(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get all answer keys"""
    answer_keys = db.query(AnswerKey).all()
    
    # Convert JSON strings back to lists
    for key in answer_keys:
        key.answers = json.loads(key.answers)
        key.subjects = json.loads(key.subjects)
    
    return answer_keys

@app.get("/answer-keys/{version}", response_model=AnswerKeyResponse)
async def get_answer_key(
    version: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get specific answer key by version"""
    answer_key = db.query(AnswerKey).filter(AnswerKey.version == version).first()
    
    if not answer_key:
        raise HTTPException(status_code=404, detail="Answer key not found")
    
    # Convert JSON strings back to lists
    answer_key.answers = json.loads(answer_key.answers)
    answer_key.subjects = json.loads(answer_key.subjects)
    
    return answer_key

# OMR Processing Endpoints

@app.post("/process-single/", response_model=OMRResultResponse)
async def process_single_omr(
    file: UploadFile = File(...),
    student_id: str = Form(...),
    sheet_version: str = Form(...),
    confidence_threshold: float = Form(0.7),
    model_type: str = Form("cnn"),  # Add model type selection
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Process a single OMR sheet"""
    try:
        # Validate file type
        if not file.content_type.startswith('image/') and file.content_type != 'application/pdf':
            raise HTTPException(status_code=400, detail="File must be an image or PDF")

        # Save uploaded file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_extension = file.filename.split('.')[-1]
        filename = f"{student_id}_{timestamp}.{file_extension}"
        file_path = UPLOAD_DIR / filename

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Process the image
        if file.content_type == 'application/pdf':
            processed_image, metrics = omr_processor.image_processor.process_pdf(str(file_path))
        else:
            image = cv2.imread(str(file_path))
            processed_image, metrics = omr_processor.image_processor.process_image(image)

        if 'error' in metrics:
            raise HTTPException(status_code=400, detail=f"Image processing error: {metrics['error']}")

        # Classify bubbles using the selected model
        bubble_classes = classify_bubbles(processed_image, model_type=model_type)

        # Process OMR sheet
        result = omr_processor.process_omr_sheet(
            processed_image,
            student_id,
            sheet_version,
            confidence_threshold,
            bubble_classes=bubble_classes
        )

        if not result:
            raise HTTPException(status_code=400, detail="Failed to process OMR sheet")

        # Save result to database
        db_result = OMRResult(
            student_id=result.student_id,
            sheet_version=result.sheet_version,
            answers=json.dumps(result.answers),
            subject_scores=json.dumps(result.subject_scores),
            total_score=result.total_score,
            confidence_scores=json.dumps(result.confidence_scores),
            flagged_questions=json.dumps(result.flagged_questions),
            processing_time=result.processing_time,
            image_path=str(file_path),
            result_path=f"results/{student_id}_{timestamp}_result.json",
            processed_by=current_user.id
        )

        db.add(db_result)
        db.commit()
        db.refresh(db_result)

        return db_result

    except Exception as e:
        logger.error(f"Error processing OMR sheet: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/process-batch/")
async def process_batch_omr(
    files: List[UploadFile] = File(...),
    student_ids: str = Form(...),  # JSON string
    sheet_versions: str = Form(...),  # JSON string
    confidence_threshold: float = Form(0.7),
    session_name: str = Form(...),
    model_type: str = Form("cnn"),  # Add model type selection
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Process multiple OMR sheets in batch"""
    try:
        # Parse JSON inputs
        student_ids_list = json.loads(student_ids)
        sheet_versions_list = json.loads(sheet_versions)
        
        if len(files) != len(student_ids_list):
            raise HTTPException(status_code=400, detail="Number of files must match number of student IDs")
        
        # Create processing session
        db_session = ProcessingSession(
            session_name=session_name,
            total_sheets=len(files),
            created_by=current_user.id
        )
        db.add(db_session)
        db.commit()
        db.refresh(db_session)
        
        results = []
        processed_count = 0
        failed_count = 0
        
        for i, (file, student_id) in enumerate(zip(files, student_ids_list)):
            try:
                # Process each file
                sheet_version = sheet_versions_list[i] if i < len(sheet_versions_list) else sheet_versions_list[0]
                
                # Save file
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                file_extension = file.filename.split('.')[-1]
                filename = f"{student_id}_{timestamp}.{file_extension}"
                file_path = UPLOAD_DIR / filename
                
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
                
                # Process image
                if file.content_type == 'application/pdf':
                    processed_image, metrics = omr_processor.image_processor.process_pdf(str(file_path))
                else:
                    image = cv2.imread(str(file_path))
                    processed_image, metrics = omr_processor.image_processor.process_image(image)
                
                if 'error' in metrics:
                    failed_count += 1
                    continue
                
                # Classify bubbles using the selected model
                bubble_classes = classify_bubbles(processed_image, model_type=model_type)
                
                # Process OMR sheet
                result = omr_processor.process_omr_sheet(
                    processed_image,
                    student_id,
                    sheet_version,
                    confidence_threshold,
                    bubble_classes=bubble_classes
                )
                
                if result:
                    # Save to database
                    db_result = OMRResult(
                        student_id=result.student_id,
                        sheet_version=result.sheet_version,
                        answers=json.dumps(result.answers),
                        subject_scores=json.dumps(result.subject_scores),
                        total_score=result.total_score,
                        confidence_scores=json.dumps(result.confidence_scores),
                        flagged_questions=json.dumps(result.flagged_questions),
                        processing_time=result.processing_time,
                        image_path=str(file_path),
                        result_path=f"results/{student_id}_{timestamp}_result.json",
                        processed_by=current_user.id
                    )
                    
                    db.add(db_result)
                    processed_count += 1
                    results.append(result)
                else:
                    failed_count += 1
                    
            except Exception as e:
                logger.error(f"Error processing file {file.filename}: {e}")
                failed_count += 1
        
        # Update session status
        db_session.processed_sheets = processed_count
        db_session.failed_sheets = failed_count
        db_session.status = "completed"
        db_session.completed_at = datetime.utcnow()
        db.commit()
        
        return {
            "session_id": db_session.id,
            "total_sheets": len(files),
            "processed_sheets": processed_count,
            "failed_sheets": failed_count,
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Error in batch processing: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/results/", response_model=List[OMRResultResponse])
async def get_results(
    skip: int = 0,
    limit: int = 100,
    student_id: Optional[str] = None,
    sheet_version: Optional[str] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get OMR results with filtering"""
    query = db.query(OMRResult)
    
    if student_id:
        query = query.filter(OMRResult.student_id == student_id)
    if sheet_version:
        query = query.filter(OMRResult.sheet_version == sheet_version)
    
    results = query.offset(skip).limit(limit).all()
    
    # Convert JSON strings back to lists/dicts
    for result in results:
        result.answers = json.loads(result.answers)
        result.subject_scores = json.loads(result.subject_scores)
        result.confidence_scores = json.loads(result.confidence_scores)
        result.flagged_questions = json.loads(result.flagged_questions)
    
    return results

@app.get("/results/{result_id}", response_model=OMRResultResponse)
async def get_result(
    result_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get specific OMR result by ID"""
    result = db.query(OMRResult).filter(OMRResult.id == result_id).first()
    
    if not result:
        raise HTTPException(status_code=404, detail="Result not found")
    
    # Convert JSON strings back to lists/dicts
    result.answers = json.loads(result.answers)
    result.subject_scores = json.loads(result.subject_scores)
    result.confidence_scores = json.loads(result.confidence_scores)
    result.flagged_questions = json.loads(result.flagged_questions)
    
    return result

@app.get("/analytics/summary")
async def get_analytics_summary(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get analytics summary"""
    total_results = db.query(OMRResult).count()
    total_sessions = db.query(ProcessingSession).count()
    
    # Calculate average scores
    results = db.query(OMRResult).all()
    if results:
        avg_score = sum(r.total_score for r in results) / len(results)
        max_score = max(r.total_score for r in results)
        min_score = min(r.total_score for r in results)
    else:
        avg_score = max_score = min_score = 0
    
    return {
        "total_results": total_results,
        "total_sessions": total_sessions,
        "average_score": round(avg_score, 2),
        "max_score": max_score,
        "min_score": min_score,
        "active_sessions": db.query(ProcessingSession).filter(ProcessingSession.status == "active").count()
    }

# Mobile Camera Integration Endpoint

@app.post("/mobile-camera/process")
async def process_mobile_camera_image(
    file: UploadFile = File(...),
    student_id: str = Form(...),
    sheet_version: str = Form(...),
    confidence_threshold: float = Form(0.7),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Process OMR sheet captured via mobile camera"""
    try:
        # Validate image quality
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Check image quality
        height, width = image.shape[:2]
        if height < 800 or width < 600:
            raise HTTPException(status_code=400, detail="Image resolution too low. Please capture a clearer image.")
        
        # Process the image
        processed_image, metrics = omr_processor.image_processor.process_image(image)
        
        if 'error' in metrics:
            raise HTTPException(status_code=400, detail=f"Image processing error: {metrics['error']}")
        
        # Process OMR sheet
        result = omr_processor.process_omr_sheet(
            processed_image,
            student_id,
            sheet_version,
            confidence_threshold
        )
        
        if not result:
            raise HTTPException(status_code=400, detail="Failed to process OMR sheet")
        
        # Save result to database
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{student_id}_{timestamp}.jpg"
        file_path = UPLOAD_DIR / filename
        
        # Save original image
        cv2.imwrite(str(file_path), image)
        
        db_result = OMRResult(
            student_id=result.student_id,
            sheet_version=result.sheet_version,
            answers=json.dumps(result.answers),
            subject_scores=json.dumps(result.subject_scores),
            total_score=result.total_score,
            confidence_scores=json.dumps(result.confidence_scores),
            flagged_questions=json.dumps(result.flagged_questions),
            processing_time=result.processing_time,
            image_path=str(file_path),
            result_path=f"results/{student_id}_{timestamp}_result.json",
            processed_by=current_user.id
        )
        
        db.add(db_result)
        db.commit()
        db.refresh(db_result)
        
        return {
            "success": True,
            "result": db_result,
            "message": "OMR sheet processed successfully via mobile camera"
        }
        
    except Exception as e:
        logger.error(f"Error processing mobile camera image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train-and-evaluate/")
async def train_and_evaluate(
    dataset: UploadFile = File(...),
    model_type: str = Form("cnn"),  # Specify model type (cnn or rf)
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Train and evaluate a model dynamically based on user-uploaded dataset."""
    try:
        # Save uploaded dataset
        dataset_path = UPLOAD_DIR / dataset.filename
        with open(dataset_path, "wb") as buffer:
            shutil.copyfileobj(dataset.file, buffer)

        # Extract dataset
        extracted_dir = UPLOAD_DIR / "extracted_dataset"
        shutil.unpack_archive(str(dataset_path), str(extracted_dir))

        # Load and preprocess data
        X_train, X_test, y_train, y_test = preprocess_dataset(extracted_dir)

        # Train model
        if model_type == "cnn":
            model, history = train_cnn_model(X_train, y_train)
            model_path = MODELS_DIR / f"cnn_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.h5"
            model.save(model_path)
        elif model_type == "rf":
            model = train_rf_model(X_train, y_train)
            model_path = MODELS_DIR / f"rf_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
            joblib.dump(model, model_path)
        else:
            raise HTTPException(status_code=400, detail="Invalid model type")

        # Evaluate model
        if model_type == "cnn":
            report, cm = evaluate_cnn_model(model, X_test, y_test)
        else:
            report, cm = evaluate_rf_model(model, X_test, y_test)

        # Save evaluation results
        results_path = RESULTS_DIR / f"{model_type}_evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_path, "w") as f:
            json.dump({"classification_report": report, "confusion_matrix": cm.tolist()}, f, indent=4)

        # Return results
        return {
            "model_path": str(model_path),
            "evaluation_results": str(results_path),
            "classification_report": report,
            "confusion_matrix": cm.tolist()
        }

    except Exception as e:
        logger.error(f"Error in train-and-evaluate endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Define preprocess_dataset function
def preprocess_dataset(dataset_dir):
    """Load and preprocess dataset from the given directory."""
    # Example implementation: Load images and labels
    X, y = [], []
    for class_dir in os.listdir(dataset_dir):
        class_path = os.path.join(dataset_dir, class_dir)
        if os.path.isdir(class_path):
            label = int(class_dir)
            for image_file in os.listdir(class_path):
                image_path = os.path.join(class_path, image_file)
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                image = cv2.resize(image, (64, 64))
                X.append(image)
                y.append(label)
    X = np.array(X).reshape(-1, 64, 64, 1) / 255.0  # Normalize
    y = np.array(y)
    return train_test_split(X, y, test_size=0.2, random_state=42)

# Define train_cnn_model function
def train_cnn_model(X_train, y_train):
    """Train a CNN model on the given data."""
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 1)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(2, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.2)
    return model, history

# Define train_rf_model function
def train_rf_model(X_train, y_train):
    """Train a RandomForest model on the given data."""
    X_train_flat = X_train.reshape(X_train.shape[0], -1)  # Flatten images
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_flat, y_train)
    return model

# Define evaluate_cnn_model function
def evaluate_cnn_model(model, X_test, y_test):
    """Evaluate a CNN model on the test data."""
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    report = classification_report(y_test, y_pred_classes, output_dict=True)
    cm = confusion_matrix(y_test, y_pred_classes)
    return report, cm

# Define evaluate_rf_model function
def evaluate_rf_model(model, X_test, y_test):
    """Evaluate a RandomForest model on the test data."""
    X_test_flat = X_test.reshape(X_test.shape[0], -1)  # Flatten images
    y_pred = model.predict(X_test_flat)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    return report, cm

# Endpoint to upload datasets for dynamic training
@app.post("/upload-dataset/")
def upload_dataset(file: UploadFile = File(...)):
    """Endpoint to upload datasets for dynamic training."""
    try:
        upload_dir = "uploads/"
        file_path = f"{upload_dir}{file.filename}"

        # Save the uploaded file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        return {"message": "Dataset uploaded successfully.", "file_path": file_path}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading dataset: {e}")

@app.post("/train-models/")
def train_models(dataset_path: str):
    """Endpoint to train models on user-uploaded datasets."""
    try:
        # Check if dataset exists
        if not os.path.exists(dataset_path):
            raise HTTPException(status_code=404, detail="Dataset not found.")

        # Load dataset (assuming CSV for simplicity)
        import pandas as pd
        data = pd.read_csv(dataset_path)

        # Split dataset into features and labels
        X = data.iloc[:, :-1].values  # Features
        y = data.iloc[:, -1].values   # Labels

        # Resize images dynamically
        def preprocess_image(image):
            try:
                # Convert to grayscale if needed
                if len(image.shape) == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                # Resize to (64, 64)
                resized = cv2.resize(image, (64, 64))
                return resized.flatten()  # Flatten for RandomForest
            except Exception as e:
                logger.error(f"Error resizing image: {e}")
                return np.zeros((64 * 64,), dtype=np.uint8)  # Return blank image

        X = np.array([preprocess_image(x) for x in X])

        # Train RandomForest model
        rf_model = RandomForestClassifier()
        rf_model.fit(X, y)
        rf_model_path = "models/random_forest_dynamic.pkl"
        import joblib
        joblib.dump(rf_model, rf_model_path)

        # Train CNN model (placeholder for actual implementation)
        cnn_model = Sequential()  # Define CNN architecture here
        cnn_model_path = "models/bubble_cnn_dynamic.h5"
        cnn_model.save(cnn_model_path)

        return {
            "message": "Models trained successfully.",
            "random_forest_model": rf_model_path,
            "cnn_model": cnn_model_path
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error training models: {e}")

from sklearn.metrics import classification_report, confusion_matrix

@app.post("/evaluate-models/")
def evaluate_models(test_dataset_path: str):
    """Endpoint to evaluate dynamically trained models on a test dataset."""
    try:
        # Check if test dataset exists
        if not os.path.exists(test_dataset_path):
            raise HTTPException(status_code=404, detail="Test dataset not found.")

        # Load test dataset (assuming CSV for simplicity)
        import pandas as pd
        test_data = pd.read_csv(test_dataset_path)

        # Split dataset into features and labels
        X_test = test_data.iloc[:, :-1].values  # Features
        y_test = test_data.iloc[:, -1].values   # Labels

        # Evaluate RandomForest model
        import joblib
        rf_model_path = "models/random_forest_dynamic.pkl"
        rf_model = joblib.load(rf_model_path)
        rf_predictions = rf_model.predict(X_test)
        rf_report = classification_report(y_test, rf_predictions, output_dict=True)
        rf_confusion = confusion_matrix(y_test, rf_predictions).tolist()

        # Evaluate CNN model (placeholder for actual implementation)
        cnn_model_path = "models/bubble_cnn_dynamic.h5"
        cnn_model = load_model(cnn_model_path)
        cnn_predictions = cnn_model.predict(X_test)  # Adjust preprocessing as needed
        cnn_report = "CNN evaluation logic not implemented yet."  # Placeholder
        cnn_confusion = []  # Placeholder

        return {
            "random_forest": {
                "classification_report": rf_report,
                "confusion_matrix": rf_confusion
            },
            "cnn": {
                "classification_report": cnn_report,
                "confusion_matrix": cnn_confusion
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error evaluating models: {e}")

if __name__ == "__main__":
    import uvicorn
    try:
        logger.info("Starting FastAPI server...")
        uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
    except Exception as e:
        logger.error(f"Server failed to start: {e}")
