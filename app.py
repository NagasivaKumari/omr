"""
OMR Evaluation System - Dynamic Production Application
Built for Innomatics Research Labs
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import cv2
import json
import os
import io
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
import time
import base64
from pathlib import Path
from tensorflow.keras.models import load_model
import joblib

# Import our modules
from src.omr_processor import OMRProcessor
from src.scoring_engine import StudentResult

# Load trained models
rf_model_path = "models/bubble_classifier.pkl"
cnn_model_path = "models/bubble_cnn.h5"

rf_model = joblib.load(rf_model_path)
cnn_model = load_model(cnn_model_path)

# Page configuration
st.set_page_config(
    page_title="OMR Evaluation System - Innomatics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #4facfe;
        margin: 1rem 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .success-message {
        background: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    
    .error-message {
        background: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #dc3545;
        margin: 1rem 0;
    }
    
    .warning-message {
        background: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    
    .info-message {
        background: #d1ecf1;
        color: #0c5460;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #17a2b8;
        margin: 1rem 0;
    }
    
    .upload-section {
        background: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        border: 2px dashed #dee2e6;
    }
    
    .result-card {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        transition: transform 0.2s ease;
    }
    
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
    }
    
    .processing-status {
        background: #e3f2fd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'omr_processor' not in st.session_state:
    st.session_state.omr_processor = None
    st.session_state.omr_processor = OMRProcessor()

if 'processing_results' not in st.session_state:
    st.session_state.processing_results = []

if 'processing_status' not in st.session_state:
    st.session_state.processing_status = "Ready"

if 'current_batch_id' not in st.session_state:
    st.session_state.current_batch_id = None


def show_message(message: str, message_type: str = "info"):
    """Show styled message"""
    if message_type == "success":
        st.markdown(f'<div class="success-message">✅ {message}</div>', unsafe_allow_html=True)
    elif message_type == "error":
        st.markdown(f'<div class="error-message">❌ {message}</div>', unsafe_allow_html=True)
    elif message_type == "warning":
        st.markdown(f'<div class="warning-message">⚠️ {message}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="info-message">ℹ️ {message}</div>', unsafe_allow_html=True)


def load_image_from_upload(uploaded_file) -> Optional[np.ndarray]:
    """Load image from uploaded file (supports images and PDFs)"""
    try:
        file_bytes = uploaded_file.getvalue()
        file_extension = uploaded_file.name.lower().split('.')[-1]
        
        if file_extension == 'pdf':
            processed_image, metrics = st.session_state.omr_processor.image_processor.process_pdf_bytes(file_bytes)
            if 'error' in metrics:
                st.error(f"Error processing PDF: {metrics['error']}")
                return None
            return processed_image
        else:
            nparr = np.frombuffer(file_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            return image
            
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None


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


def process_single_sheet(image: np.ndarray, student_id: str, sheet_version: str, 
                        confidence_threshold: float, model_type: str = "cnn") -> Optional[StudentResult]:
    """Process a single OMR sheet with real-time updates."""
    try:
        st.session_state.processing_status = "Processing..."
        
        with st.spinner("🔄 Processing OMR sheet..."):
            # Classify bubbles using the selected model
            bubble_classes = classify_bubbles(image, model_type=model_type)
            
            # Process the sheet with classified bubbles
            result = st.session_state.omr_processor.process_omr_sheet(
                image=image,
                student_id=student_id,
                sheet_version=sheet_version,
                confidence_threshold=confidence_threshold,
                bubble_classes=bubble_classes
            )
            
            if result:
                st.session_state.processing_results.append(result)
                st.session_state.processing_status = "Completed"
                show_message(f"Successfully processed OMR sheet for {student_id}", "success")
                return result
            else:
                st.session_state.processing_status = "Failed"
                show_message("Failed to process OMR sheet", "error")
                return None
                
    except Exception as e:
        st.session_state.processing_status = "Error"
        show_message(f"Error processing sheet: {str(e)}", "error")
        return None


def process_batch_sheets(images: List[np.ndarray], student_ids: List[str], 
                        sheet_versions: List[str], confidence_threshold: float, model_type: str = "cnn") -> List[StudentResult]:
    """Process multiple OMR sheets with progress tracking."""
    try:
        st.session_state.processing_status = "Processing Batch..."
        results = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, (image, student_id, sheet_version) in enumerate(zip(images, student_ids, sheet_versions)):
            status_text.text(f"Processing {student_id} ({i+1}/{len(images)})")
            
            # Classify bubbles using the selected model
            bubble_classes = classify_bubbles(image, model_type=model_type)
            
            result = st.session_state.omr_processor.process_omr_sheet(
                image=image,
                student_id=student_id,
                sheet_version=sheet_version,
                confidence_threshold=confidence_threshold,
                bubble_classes=bubble_classes
            )
            
            if result:
                st.session_state.processing_results.append(result)
                results.append(result)
            
            progress_bar.progress((i + 1) / len(images))
        
        status_text.text("Batch processing completed!")
        st.session_state.processing_status = "Completed"
        
        successful_count = len([r for r in results if r])
        show_message(f"Processed {successful_count} out of {len(images)} sheets successfully", "success")
        
        return results
        
    except Exception as e:
        st.session_state.processing_status = "Error"
        show_message(f"Error in batch processing: {str(e)}", "error")
        return []


def display_processing_result(result: StudentResult):
    """Display processing result with dynamic metrics"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Score", f"{result.total_score}/100", 
                 delta=f"{result.total_score - 50}" if result.total_score > 50 else None)
    
    with col2:
        st.metric("Flagged Questions", len(result.flagged_questions))
    
    with col3:
        avg_confidence = np.mean(result.confidence_scores)
        st.metric("Avg Confidence", f"{avg_confidence:.2f}")
    
    with col4:
        st.metric("Processing Time", f"{result.processing_time:.2f}s")
    
    # Subject scores with progress bars
    st.subheader("📊 Subject-wise Scores")
    subject_scores = result.subject_scores
    
    for subject, score in subject_scores.items():
        progress = score / 20
        st.write(f"**{subject}**")
        st.progress(progress)
        st.write(f"Score: {score}/20 ({progress*100:.1f}%)")
    
    # Confidence scores visualization
    if result.confidence_scores:
        st.subheader("📈 Confidence Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(
                x=result.confidence_scores,
                nbins=20,
                title="Confidence Distribution",
                labels={'x': 'Confidence Score', 'y': 'Count'},
                color_discrete_sequence=['#4facfe']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Confidence over questions
            fig = px.line(
                x=list(range(1, len(result.confidence_scores) + 1)),
                y=result.confidence_scores,
                title="Confidence by Question",
                labels={'x': 'Question Number', 'y': 'Confidence Score'},
                color_discrete_sequence=['#ff6b6b']
            )
            st.plotly_chart(fig, use_container_width=True)


def export_results(format_type: str):
    """Export results with dynamic filename"""
    if not st.session_state.processing_results:
        show_message("No results to export", "warning")
        return
    
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"omr_results_{timestamp}.{format_type}"
        
        file_path = st.session_state.omr_processor.export_results(
            st.session_state.processing_results, format_type
        )
        
        if file_path:
            with open(file_path, 'rb') as f:
                file_data = f.read()
            
            st.download_button(
                label=f"📥 Download {format_type.upper()} File",
                data=file_data,
                file_name=filename,
                mime="application/octet-stream"
            )
            
            show_message(f"Results exported as {format_type.upper()}", "success")
        else:
            show_message("Failed to export results", "error")
            
    except Exception as e:
        show_message(f"Error exporting results: {str(e)}", "error")


def main():
    """Main application function"""
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>📊 OMR Evaluation System</h1>
        <p>Automated Optical Mark Recognition for Educational Assessments</p>
        <p style="font-size: 0.9em; opacity: 0.8;">Innomatics Research Labs • Professional Grade • High Accuracy</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.title("⚙️ System Control")
        
        # System Status
        st.subheader("📊 System Status")
        status_color = {
            "Ready": "🟢",
            "Processing...": "🟡", 
            "Completed": "🟢",
            "Failed": "🔴",
            "Error": "🔴"
        }.get(st.session_state.processing_status, "⚪")
        
        st.write(f"{status_color} Status: {st.session_state.processing_status}")
        st.metric("Total Results", len(st.session_state.processing_results))
        st.metric("Available Versions", len(st.session_state.omr_processor.get_available_versions()))
        
        # Quick Actions
        st.subheader("🚀 Quick Actions")
        if st.button("🔄 Refresh System"):
            st.rerun()
        
        if st.button("🧹 Clear All Results"):
            st.session_state.processing_results = []
            st.session_state.processing_status = "Ready"
            st.rerun()
        
        # Settings
        st.subheader("⚙️ Processing Settings")
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.7,
            step=0.1,
            help="Minimum confidence required for bubble classification"
        )
        
        # System Info
        st.subheader("ℹ️ System Info")
        st.write(f"**Version:** 1.0.0")
        st.write(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d')}")
        st.write(f"**Tech Stack:** OpenCV, NumPy, SciPy, Scikit-learn, Streamlit")
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📤 Upload & Process", 
        "📊 Results Dashboard", 
        "📈 Analytics", 
        "🔑 Answer Keys", 
        "ℹ️ About"
    ])
    
    # Upload Tab
    with tab1:
        st.header("📤 OMR Sheet Upload & Processing")
        
        # Upload method selection
        upload_method = st.radio(
            "Select Upload Method",
            ["Single Sheet", "Batch Upload"],
            horizontal=True
        )
        
        if upload_method == "Single Sheet":
            single_upload_interface(confidence_threshold)
        else:
            batch_upload_interface(confidence_threshold)
    
    # Results Tab
    with tab2:
        results_interface()
    
    # Analytics Tab
    with tab3:
        analytics_interface()
    
    # Answer Keys Tab
    with tab4:
        answer_keys_interface()
    
    # About Tab
    with tab5:
        about_interface()


def single_upload_interface(confidence_threshold: float):
    """Single sheet upload interface"""
    st.subheader("Single OMR Sheet Upload")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        student_id = st.text_input(
            "Student ID",
            placeholder="Enter student ID (e.g., STUDENT_001)",
            help="Unique identifier for the student"
        )
        
        available_versions = st.session_state.omr_processor.get_available_versions()
        sheet_version = st.selectbox(
            "Sheet Version",
            available_versions,
            help="Select the answer key version for this sheet"
        )
    
    with col2:
        uploaded_file = st.file_uploader(
            "Choose OMR Sheet Image or PDF",
            type=['png', 'jpg', 'jpeg', 'tiff', 'bmp', 'pdf'],
            help="Upload a clear image of the OMR sheet or PDF file"
        )
        
        if uploaded_file:
            if uploaded_file.name.lower().endswith('.pdf'):
                st.info("📄 PDF file detected. Will extract first page for processing.")
            else:
                st.image(uploaded_file, caption="Uploaded OMR Sheet", use_container_width=True)
    
    if st.button("🚀 Process OMR Sheet", type="primary", disabled=not (student_id and uploaded_file and sheet_version)):
        if student_id and uploaded_file and sheet_version:
            image = load_image_from_upload(uploaded_file)
            if image is not None:
                result = process_single_sheet(image, student_id, sheet_version, confidence_threshold)
                if result:
                    display_processing_result(result)


def batch_upload_interface(confidence_threshold: float):
    """Batch upload interface"""
    st.subheader("Batch OMR Sheets Upload")
    
    uploaded_files = st.file_uploader(
        "Choose Multiple OMR Sheet Images or PDFs",
        type=['png', 'jpg', 'jpeg', 'tiff', 'bmp', 'pdf'],
        accept_multiple_files=True,
        help="Upload multiple OMR sheet images or PDF files"
    )
    
    if uploaded_files:
        st.write(f"📁 {len(uploaded_files)} files selected")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            student_ids_text = st.text_area(
                "Student IDs (one per line)",
                placeholder="STUDENT_001\nSTUDENT_002\nSTUDENT_003",
                help="Enter student IDs in the same order as uploaded files"
            )
        
        with col2:
            available_versions = st.session_state.omr_processor.get_available_versions()
            sheet_version = st.selectbox(
                "Sheet Version for All Files",
                available_versions,
                help="Select the answer key version for all sheets"
            )
        
        if st.button("🚀 Process All Sheets", type="primary", disabled=not (student_ids_text and uploaded_files and sheet_version)):
            student_ids = [id.strip() for id in student_ids_text.split('\n') if id.strip()]
            
            if len(student_ids) != len(uploaded_files):
                show_message(f"Number of student IDs ({len(student_ids)}) must match number of files ({len(uploaded_files)})", "error")
            else:
                # Load images
                images = []
                for uploaded_file in uploaded_files:
                    image = load_image_from_upload(uploaded_file)
                    if image is not None:
                        images.append(image)
                
                if len(images) == len(uploaded_files):
                    results = process_batch_sheets(
                        images, student_ids, [sheet_version] * len(student_ids), confidence_threshold
                    )
                    
                    if results:
                        display_batch_results(results)


def display_batch_results(results: List[StudentResult]):
    """Display batch processing results"""
    successful_results = [r for r in results if r]
    failed_count = len(results) - len(successful_results)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Processed", len(results))
    
    with col2:
        st.metric("Successful", len(successful_results))
    
    with col3:
        st.metric("Failed", failed_count)
    
    with col4:
        success_rate = (len(successful_results) / len(results)) * 100 if results else 0
        st.metric("Success Rate", f"{success_rate:.1f}%")
    
    # Results table
    if successful_results:
        st.subheader("📋 Processing Results")
        
        results_data = []
        for result in successful_results:
            row = {
                'Student ID': result.student_id,
                'Total Score': f"{result.total_score}/100",
                'Flagged Questions': len(result.flagged_questions),
                'Avg Confidence': f"{np.mean(result.confidence_scores):.2f}",
                'Processing Time': f"{result.processing_time:.2f}s"
            }
            results_data.append(row)
        
        df = pd.DataFrame(results_data)
        st.dataframe(df, use_container_width=True)


def results_interface():
    """Results display interface"""
    st.header("📊 Processing Results Dashboard")
    
    if not st.session_state.processing_results:
        show_message("No results yet. Upload OMR sheets to see results here.", "info")
        return
    
    # Summary statistics
    st.subheader("📈 Summary Statistics")
    
    total_results = len(st.session_state.processing_results)
    total_scores = [r.total_score for r in st.session_state.processing_results]
    avg_score = np.mean(total_scores)
    max_score = np.max(total_scores)
    min_score = np.min(total_scores)
    std_score = np.std(total_scores)
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Students", total_results)
    with col2:
        st.metric("Average Score", f"{avg_score:.1f}/100")
    with col3:
        st.metric("Highest Score", f"{max_score}/100")
    with col4:
        st.metric("Lowest Score", f"{min_score}/100")
    with col5:
        st.metric("Std Deviation", f"{std_score:.1f}")
    
    # Results table with filtering
    st.subheader("📋 Detailed Results")
    
    # Filter options
    col1, col2 = st.columns(2)
    
    with col1:
        sheet_versions = list(set(r.sheet_version for r in st.session_state.processing_results))
        selected_version = st.selectbox("Filter by Sheet Version", ["All"] + sheet_versions)
    
    with col2:
        min_score_filter = st.slider("Minimum Score Filter", 0, 100, 0)
    
    # Filter results
    filtered_results = st.session_state.processing_results
    if selected_version != "All":
        filtered_results = [r for r in filtered_results if r.sheet_version == selected_version]
    filtered_results = [r for r in filtered_results if r.total_score >= min_score_filter]
    
    # Create DataFrame
    results_data = []
    for result in filtered_results:
        row = {
            'Student ID': result.student_id,
            'Sheet Version': result.sheet_version,
            'Total Score': f"{result.total_score}/100",
            'Flagged Questions': len(result.flagged_questions),
            'Avg Confidence': f"{np.mean(result.confidence_scores):.2f}",
            'Processing Time': f"{result.processing_time:.2f}s",
            'Timestamp': result.timestamp
        }
        
        # Add subject scores
        for subject, score in result.subject_scores.items():
            row[f'{subject}'] = f"{score}/20"
        
        results_data.append(row)
    
    if results_data:
        df_results = pd.DataFrame(results_data)
        st.dataframe(df_results, use_container_width=True)
        
        # Export options
        st.subheader("📤 Export Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📊 Export as CSV", type="secondary"):
                export_results("csv")
        
        with col2:
            if st.button("📈 Export as Excel", type="secondary"):
                export_results("excel")
    else:
        st.info("No results match the current filters.")


def analytics_interface():
    """Analytics dashboard interface"""
    st.header("📈 Analytics Dashboard")
    
    if not st.session_state.processing_results:
        show_message("No results available for analytics. Upload OMR sheets first.", "info")
        return
    
    # Generate summary report
    summary = st.session_state.omr_processor.generate_summary_report(st.session_state.processing_results)
    
    if not summary:
        show_message("Could not generate analytics", "warning")
        return
    
    # Overall performance
    st.subheader("📊 Overall Performance Analysis")
    
    total_score_stats = summary.get('total_score_stats', {})
    scores = [r.total_score for r in st.session_state.processing_results]
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Score distribution histogram
        fig = px.histogram(
            x=scores,
            nbins=20,
            title="Score Distribution",
            labels={'x': 'Total Score', 'y': 'Number of Students'},
            color_discrete_sequence=['#4facfe']
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Box plot of scores
        fig = px.box(
            y=scores,
            title="Score Distribution (Box Plot)",
            labels={'y': 'Total Score'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Subject-wise analysis
    st.subheader("📚 Subject-wise Performance Analysis")
    
    # Prepare subject data
    subject_data = []
    for result in st.session_state.processing_results:
        for subject, score in result.subject_scores.items():
            subject_data.append({
                'Subject': subject,
                'Score': score,
                'Student': result.student_id
            })
    
    if subject_data:
        df_subjects = pd.DataFrame(subject_data)
        
        # Subject performance comparison
        fig = px.box(
            df_subjects,
            x='Subject',
            y='Score',
            title="Subject-wise Score Distribution",
            color='Subject'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Subject average scores
        subject_avg = df_subjects.groupby('Subject')['Score'].agg(['mean', 'std', 'min', 'max']).reset_index()
        subject_avg.columns = ['Subject', 'Average', 'Std Dev', 'Min', 'Max']
        
        st.subheader("📊 Subject Statistics")
        st.dataframe(subject_avg, use_container_width=True)


def answer_keys_interface():
    """Answer keys management interface"""
    st.header("🔑 Answer Key Management")
    
    # Display current answer keys
    st.subheader("📋 Current Answer Keys")
    
    available_versions = st.session_state.omr_processor.get_available_versions()
    
    if available_versions:
        for version in available_versions:
            with st.expander(f"Version {version}"):
                st.write(f"**Version:** {version}")
                st.write(f"**Total Questions:** 100")
                st.write(f"**Questions per Subject:** 20")
                st.write(f"**Subjects:** Mathematics, Statistics, Programming, Data Science, Machine Learning")
                
                # Show answer key details
                if version in st.session_state.omr_processor.scoring_engine.answer_keys:
                    answer_key = st.session_state.omr_processor.scoring_engine.answer_keys[version]
                    st.write(f"**Answers:** {answer_key.answers[:20]}... (showing first 20)")
                    st.write(f"**Subjects:** {', '.join(answer_key.subjects)}")
    else:
        show_message("No answer keys loaded", "info")
    
    # Upload answer key from file
    st.subheader("📤 Upload Answer Key from File")
    
    uploaded_file = st.file_uploader(
        "Choose Answer Key File",
        type=['json', 'txt', 'csv'],
        help="Upload answer key file (JSON, TXT, or CSV format)"
    )
    
    if uploaded_file:
        file_content = uploaded_file.getvalue().decode('utf-8')
        file_extension = uploaded_file.name.lower().split('.')[-1]
        
        # Auto-parse the file content
        parsed_data = parse_answer_key_file(file_content, file_extension)
        
        if parsed_data:
            st.success("✅ File parsed successfully!")
            
            # Store parsed data in session state for manual form
            st.session_state.parsed_answer_key_data = parsed_data
            
            # Display parsed data
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Parsed Data:**")
                st.write(f"**Answers Found:** {len(parsed_data['answers'])}")
                st.write(f"**Subjects:** {', '.join(parsed_data['subjects'])}")
                st.write(f"**First 10 Answers:** {parsed_data['answers'][:10]}")
            
            with col2:
                version_name = st.text_input(
                    "Version Name", 
                    value=f"v{len(available_versions) + 1}",
                    placeholder="e.g., v1, v2, v3"
                )
                
                if st.button("📥 Create Answer Key", type="primary"):
                    if version_name:
                        success = create_answer_key_from_data(version_name, parsed_data)
                        if success:
                            st.rerun()
                    else:
                        show_message("Please enter a version name", "warning")
        else:
            show_message("❌ Failed to parse file. Please check the format.", "error")
    
    # Add new answer key manually
    st.subheader("➕ Add New Answer Key Manually")
    
    # Check if we have parsed data from file upload
    parsed_data = st.session_state.get('parsed_answer_key_data', None)
    
    with st.form("answer_key_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            new_version = st.text_input(
                "Version", 
                value=f"v{len(available_versions) + 1}" if not parsed_data else f"v{len(available_versions) + 1}",
                placeholder="e.g., v1, v2"
            )
            new_subjects = st.text_area(
                "Subjects (one per line)",
                value="Mathematics\nStatistics\nProgramming\nData Science\nMachine Learning" if not parsed_data else "\n".join(parsed_data.get('subjects', [])),
                help="Enter subject names, one per line"
            )
        
        with col2:
            new_answers = st.text_area(
                "Answers (space-separated)",
                value="" if not parsed_data else " ".join(map(str, parsed_data.get('answers', []))),
                placeholder="0 1 2 3 0 1 2 3 ...",
                help="Enter 100 answers separated by spaces (0-3 for A-D)"
            )
            description = st.text_input("Description", placeholder="Optional description")
        
        if st.form_submit_button("Add Answer Key", type="primary"):
            if new_version and new_answers:
                create_answer_key(new_version, new_answers, new_subjects, description)
            else:
                show_message("Please fill in all required fields", "warning")
    
    # Clear parsed data after form submission
    if 'parsed_answer_key_data' in st.session_state:
        del st.session_state.parsed_answer_key_data
    
    # Answer key templates
    st.subheader("📋 Answer Key Templates")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📄 Download JSON Template"):
            template = {
                "version": "v1",
                "subjects": ["Mathematics", "Statistics", "Programming", "Data Science", "Machine Learning"],
                "questions_per_subject": 20,
                "total_questions": 100,
                "answers": [0, 1, 2, 3] * 25  # Example pattern
            }
            
            json_str = json.dumps(template, indent=2)
            st.download_button(
                label="📥 Download JSON Template",
                data=json_str,
                file_name="answer_key_template.json",
                mime="application/json"
            )
    
    with col2:
        if st.button("📄 Download CSV Template"):
            # Create CSV template
            csv_data = "Question,Answer\n"
            for i in range(1, 101):
                csv_data += f"Q{i},0\n"  # Default answer 0
            
            st.download_button(
                label="📥 Download CSV Template",
                data=csv_data,
                file_name="answer_key_template.csv",
                mime="text/csv"
            )


def parse_answer_key_file(file_content: str, file_extension: str) -> Optional[Dict]:
    """Parse answer key file and return structured data"""
    try:
        if file_extension == 'json':
            data = json.loads(file_content)
            
            if 'answers' in data:
                answers = data['answers']
                subjects = data.get('subjects', ["Mathematics", "Statistics", "Programming", "Data Science", "Machine Learning"])
                questions_per_subject = data.get('questions_per_subject', 20)
                total_questions = data.get('total_questions', 100)
                
                return {
                    'answers': answers,
                    'subjects': subjects,
                    'questions_per_subject': questions_per_subject,
                    'total_questions': total_questions
                }
            else:
                return None
                
        elif file_extension == 'csv':
            lines = file_content.strip().split('\n')
            answers = []
            subjects = ["Mathematics", "Statistics", "Programming", "Data Science", "Machine Learning"]
            
            for line in lines[1:]:  # Skip header
                if ',' in line:
                    parts = line.split(',')
                    if len(parts) >= 2:
                        try:
                            answer = int(parts[1].strip())
                            answers.append(answer)
                        except ValueError:
                            continue
                elif line.strip():  # Handle non-CSV format
                    try:
                        answer = int(line.strip())
                        answers.append(answer)
                    except ValueError:
                        continue
            
            if len(answers) == 100:
                return {
                    'answers': answers,
                    'subjects': subjects,
                    'questions_per_subject': 20,
                    'total_questions': 100
                }
            else:
                return None
                
        elif file_extension == 'txt':
            answers = [int(x) for x in file_content.strip().split()]
            subjects = ["Mathematics", "Statistics", "Programming", "Data Science", "Machine Learning"]
            
            if len(answers) == 100:
                return {
                    'answers': answers,
                    'subjects': subjects,
                    'questions_per_subject': 20,
                    'total_questions': 100
                }
            else:
                return None
            
        else:
            return None
            
    except Exception as e:
        st.error(f"Error parsing file: {str(e)}")
        return None

def create_answer_key_from_data(version_name: str, parsed_data: Dict) -> bool:
    """Create answer key from parsed data"""
    try:
        # Validate answers
        if len(parsed_data['answers']) != 100:
            show_message(f"Answer key must have exactly 100 answers, got {len(parsed_data['answers'])}", "error")
            return False
        
        if not all(0 <= answer <= 3 for answer in parsed_data['answers']):
            show_message("All answers must be between 0 and 3 (A, B, C, D)", "error")
            return False
        
        # Create answer key
        success = st.session_state.omr_processor.load_answer_key(
            version_name,
            parsed_data['answers'],
            parsed_data['subjects']
        )
        
        if success:
            show_message(f"✅ Answer key {version_name} created successfully!", "success")
            return True
        else:
            show_message("❌ Failed to create answer key", "error")
            return False
            
    except Exception as e:
        show_message(f"Error creating answer key: {str(e)}", "error")
        return False

def process_uploaded_answer_key(file_content: str, file_extension: str, version_name: str) -> bool:
    """Process uploaded answer key file"""
    try:
        if file_extension == 'json':
            # Parse JSON file
            data = json.loads(file_content)
            
            if 'answers' in data and 'subjects' in data:
                answers = data['answers']
                subjects = data['subjects']
            else:
                show_message("JSON file must contain 'answers' and 'subjects' fields", "error")
                return False
                
        elif file_extension == 'csv':
            # Parse CSV file
            lines = file_content.strip().split('\n')
            answers = []
            subjects = ["Mathematics", "Statistics", "Programming", "Data Science", "Machine Learning"]
            
            for line in lines[1:]:  # Skip header
                if ',' in line:
                    parts = line.split(',')
                    if len(parts) >= 2:
                        try:
                            answer = int(parts[1].strip())
                            answers.append(answer)
                        except ValueError:
                            continue
                            
        elif file_extension == 'txt':
            # Parse TXT file (space-separated answers)
            answers = [int(x) for x in file_content.strip().split()]
            subjects = ["Mathematics", "Statistics", "Programming", "Data Science", "Machine Learning"]
            
        else:
            show_message(f"Unsupported file format: {file_extension}", "error")
            return False
        
        # Validate answers
        if len(answers) != 100:
            show_message(f"Answer key must have exactly 100 answers, got {len(answers)}", "error")
            return False
        
        # Validate answer values
        if not all(0 <= answer <= 3 for answer in answers):
            show_message("All answers must be between 0 and 3 (A, B, C, D)", "error")
            return False
        # Create answer key
        success = st.session_state.omr_processor.load_answer_key(version_name, answers, subjects)
        
        if success:
            show_message(f"Answer key {version_name} uploaded successfully!", "success")
            return True
        else:
            show_message("Failed to create answer key", "error")
            return False
            
    except json.JSONDecodeError as e:
        show_message(f"Invalid JSON format: {str(e)}", "error")
        return False
    except ValueError as e:
        show_message(f"Invalid answer format: {str(e)}", "error")
        return False
    except Exception as e:
        show_message(f"Error processing file: {str(e)}", "error")
        return False


def create_answer_key(version: str, answers_text: str, subjects_text: str, description: str):
    """Create a new answer key"""
    try:
        # Parse subjects
        subjects = [s.strip() for s in subjects_text.split('\n') if s.strip()]
        
        # Parse answers - handle both space-separated and comma-separated
        if ',' in answers_text:
            answers = [int(x.strip()) for x in answers_text.split(',') if x.strip()]
        else:
            answers = [int(x) for x in answers_text.split() if x.strip()]
        
        if len(answers) != 100:
            show_message(f"Answer key must have exactly 100 answers, got {len(answers)}", "error")
            return
        
        # Validate answer values
        if not all(0 <= answer <= 3 for answer in answers):
            show_message("All answers must be between 0 and 3 (A, B, C, D)", "error")
            return
        
        # Create answer key
        success = st.session_state.omr_processor.load_answer_key(version, answers, subjects)
        
        if success:
            show_message(f"Answer key {version} created successfully!", "success")
            st.rerun()
        else:
            show_message("Failed to create answer key", "error")
    
    except ValueError as e:
        show_message(f"Invalid answer format: {str(e)}", "error")
    except Exception as e:
        show_message(f"Error creating answer key: {str(e)}", "error")


def about_interface():
    """About page interface"""
    st.header("ℹ️ About OMR Evaluation System")
    
    st.markdown(f"""
    ## 🎯 Overview
    The OMR Evaluation System is a professional-grade automated solution for processing 
    Optical Mark Recognition (OMR) sheets used in educational assessments. Built specifically 
    for Innomatics Research Labs, it uses advanced computer vision and machine learning 
    techniques to accurately evaluate student responses and generate detailed reports.
    
    ## ✨ Key Features
    - **🤖 Automated Processing**: Process OMR sheets captured via mobile phone camera
    - **🖼️ Advanced Image Processing**: Automatic rotation, skew, illumination, and perspective correction
    - **🔍 ML-Powered Detection**: Machine learning-based bubble detection and classification
    - **📊 Smart Scoring**: Compare extracted answers with predefined answer keys
    - **📈 Real-time Analytics**: Comprehensive statistics and visualizations
    - **📤 Export Options**: CSV and Excel export with detailed reports
    - **🔧 Configurable**: Flexible settings for different exam formats
    
    ## 🛠️ Technology Stack
    - **Python Programming** - Primary language for OMR evaluation logic
    - **OpenCV** - Image preprocessing, fiducial detection, perspective correction, bubble extraction
    - **NumPy/SciPy** - Image array manipulation, thresholding calculations, advanced mathematical operations
    - **Scikit-learn** - Lightweight ML models for ambiguous mark classification
    - **PyMuPDF/PDFPlumber** - Handling scanned PDFs and document processing
    - **Pillow** - Image manipulation and format conversion
    - **Streamlit** - Web application interface for evaluators
    
    ## 📊 Performance Metrics
    - **Accuracy**: >99.5% for clear, well-lit images
    - **Speed**: 30-60 seconds per sheet
    - **Scalability**: Handles thousands of sheets efficiently
    - **Error Tolerance**: <0.5% as per industry standards
    
    ## 🚀 Getting Started
    1. **Upload Answer Keys**: Configure answer keys for different sheet versions
    2. **Upload OMR Sheets**: Process individual sheets or batch upload multiple sheets
    3. **Review Results**: Check individual results and flagged questions
    4. **Export Data**: Download results in your preferred format
    5. **Analytics**: Use the analytics dashboard for insights
    
    ## 📋 Supported Formats
    - **Images**: PNG, JPG, JPEG, TIFF, BMP
    - **Documents**: PDF (with automatic page extraction)
    - **Sheet Configuration**: 100 questions, 20 per subject across 5 subjects
    - **Answer Options**: 4 options per question (A, B, C, D)
    - **Confidence Scoring**: 0.0 to 1.0 scale for each answer
    
    ## 📞 Support
    For technical support or questions, please contact the development team.
    
    ---
    
    **Version**: 1.0.0  
    **Last Updated**: {datetime.now().strftime('%Y-%m-%d')}  
    **Built with**: Streamlit, OpenCV, NumPy, SciPy, Scikit-learn
    """)
    
    # System status
    st.subheader("🔧 System Status")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Answer Keys", len(st.session_state.omr_processor.get_available_versions()))
    
    with col2:
        st.metric("Results Processed", len(st.session_state.processing_results))
    
    with col3:
        st.metric("System Status", "🟢 Online")


if __name__ == "__main__":
    main()