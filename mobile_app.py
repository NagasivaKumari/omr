"""
Mobile-Friendly OMR Evaluation Frontend
Integrates with FastAPI backend for production use
"""

import streamlit as st
import requests
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import cv2
import io
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
import time
import base64
from pathlib import Path

# Page configuration for mobile
st.set_page_config(
    page_title="OMR Evaluation - Mobile",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="collapsed"  # Better for mobile
)

# Custom CSS for mobile optimization
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 1rem;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }
    
    .mobile-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        border-left: 4px solid #4facfe;
    }
    
    .success-message {
        background: #d4edda;
        color: #155724;
        padding: 0.8rem;
        border-radius: 8px;
        border-left: 4px solid #28a745;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    
    .error-message {
        background: #f8d7da;
        color: #721c24;
        padding: 0.8rem;
        border-radius: 8px;
        border-left: 4px solid #dc3545;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    
    .warning-message {
        background: #fff3cd;
        color: #856404;
        padding: 0.8rem;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    
    .info-message {
        background: #d1ecf1;
        color: #0c5460;
        padding: 0.8rem;
        border-radius: 8px;
        border-left: 4px solid #17a2b8;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    
    .mobile-button {
        width: 100%;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-radius: 8px;
        font-size: 1rem;
        font-weight: bold;
    }
    
    .camera-section {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border: 2px dashed #dee2e6;
        text-align: center;
    }
    
    .result-card {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 0.5rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }
    
    .metric-mobile {
        background: #f8f9fa;
        padding: 0.8rem;
        border-radius: 8px;
        text-align: center;
        margin: 0.3rem;
    }
    
    @media (max-width: 768px) {
        .main-header {
            padding: 0.8rem;
            font-size: 0.9rem;
        }
        
        .mobile-card {
            padding: 0.8rem;
        }
        
        .camera-section {
            padding: 1rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# Configuration
API_BASE_URL = "http://localhost:8000"  # FastAPI backend URL
AUTH_TOKEN = "admin"  # In production, implement proper JWT authentication

# Initialize session state
if 'auth_token' not in st.session_state:
    st.session_state.auth_token = AUTH_TOKEN
if 'user_info' not in st.session_state:
    st.session_state.user_info = {"username": "admin", "role": "admin"}
if 'processing_results' not in st.session_state:
    st.session_state.processing_results = []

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

def make_api_request(endpoint: str, method: str = "GET", data: dict = None, files: dict = None):
    """Make API request to backend"""
    try:
        headers = {"Authorization": f"Bearer {st.session_state.auth_token}"}
        url = f"{API_BASE_URL}{endpoint}"
        
        if method == "GET":
            response = requests.get(url, headers=headers)
        elif method == "POST":
            if files:
                response = requests.post(url, headers=headers, data=data, files=files)
            else:
                response = requests.post(url, headers=headers, json=data)
        else:
            response = requests.request(method, url, headers=headers, json=data)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
            
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to backend server. Please ensure the FastAPI server is running on port 8000.")
        return None
    except Exception as e:
        st.error(f"Request error: {str(e)}")
        return None

def mobile_camera_interface():
    """Mobile camera interface for OMR capture"""
    st.markdown('<div class="camera-section">', unsafe_allow_html=True)
    st.subheader("📱 Mobile Camera Capture")
    
    st.write("**Instructions:**")
    st.write("1. 📸 Capture OMR sheet with your mobile camera")
    st.write("2. 📤 Upload the image below")
    st.write("3. ⚡ Get instant results")
    
    # File upload for mobile
    uploaded_file = st.file_uploader(
        "📷 Upload OMR Sheet Image",
        type=['png', 'jpg', 'jpeg', 'tiff', 'bmp'],
        help="Capture or select an image of the OMR sheet"
    )
    
    if uploaded_file:
        # Display uploaded image
        st.image(uploaded_file, caption="Uploaded OMR Sheet", use_container_width=True)
        
        # Processing form
        with st.form("mobile_processing_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                student_id = st.text_input(
                    "Student ID",
                    placeholder="e.g., STUDENT_001",
                    help="Enter student identification"
                )
                
                sheet_version = st.selectbox(
                    "Sheet Version",
                    ["v1", "v2", "v3"],
                    help="Select answer key version"
                )
            
            with col2:
                confidence_threshold = st.slider(
                    "Confidence Threshold",
                    min_value=0.1,
                    max_value=1.0,
                    value=0.7,
                    step=0.1,
                    help="Minimum confidence for answers"
                )
            
            if st.form_submit_button("🚀 Process OMR Sheet", type="primary"):
                if student_id and uploaded_file:
                    process_mobile_omr(uploaded_file, student_id, sheet_version, confidence_threshold)
                else:
                    show_message("Please fill in all required fields", "warning")
    
    st.markdown('</div>', unsafe_allow_html=True)

def process_mobile_omr(uploaded_file, student_id: str, sheet_version: str, confidence_threshold: float):
    """Process OMR sheet via mobile camera"""
    try:
        show_message("🔄 Processing OMR sheet via mobile camera...", "info")
        
        # Prepare file for API
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        data = {
            "student_id": student_id,
            "sheet_version": sheet_version,
            "confidence_threshold": confidence_threshold
        }
        
        # Make API request
        result = make_api_request("/mobile-camera/process", "POST", data=data, files=files)
        
        if result and result.get("success"):
            show_message("✅ OMR sheet processed successfully!", "success")
            display_mobile_result(result["result"])
        else:
            show_message("❌ Failed to process OMR sheet", "error")
            
    except Exception as e:
        show_message(f"Error processing OMR sheet: {str(e)}", "error")

def display_mobile_result(result_data):
    """Display processing result in mobile-friendly format"""
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    
    # Convert JSON strings back to objects
    if isinstance(result_data.get('answers'), str):
        answers = json.loads(result_data['answers'])
    else:
        answers = result_data.get('answers', [])
    
    if isinstance(result_data.get('subject_scores'), str):
        subject_scores = json.loads(result_data['subject_scores'])
    else:
        subject_scores = result_data.get('subject_scores', {})
    
    if isinstance(result_data.get('confidence_scores'), str):
        confidence_scores = json.loads(result_data['confidence_scores'])
    else:
        confidence_scores = result_data.get('confidence_scores', [])
    
    if isinstance(result_data.get('flagged_questions'), str):
        flagged_questions = json.loads(result_data['flagged_questions'])
    else:
        flagged_questions = result_data.get('flagged_questions', [])
    
    # Display metrics in mobile-friendly format
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f'''
        <div class="metric-mobile">
            <h3>{result_data["total_score"]}/100</h3>
            <p>Total Score</p>
        </div>
        ''', unsafe_allow_html=True)
        
        st.markdown(f'''
        <div class="metric-mobile">
            <h3>{len(flagged_questions)}</h3>
            <p>Flagged Questions</p>
        </div>
        ''', unsafe_allow_html=True)
    
    with col2:
        avg_confidence = np.mean(confidence_scores) if confidence_scores else 0
        st.markdown(f'''
        <div class="metric-mobile">
            <h3>{avg_confidence:.2f}</h3>
            <p>Avg Confidence</p>
        </div>
        ''', unsafe_allow_html=True)
        
        st.markdown(f'''
        <div class="metric-mobile">
            <h3>{result_data["processing_time"]:.2f}s</h3>
            <p>Processing Time</p>
        </div>
        ''', unsafe_allow_html=True)
    
    # Subject scores
    st.subheader("📊 Subject-wise Scores")
    for subject, score in subject_scores.items():
        progress = score / 20
        st.write(f"**{subject}**: {score}/20")
        st.progress(progress)
    
    # Confidence visualization
    if confidence_scores:
        st.subheader("📈 Confidence Analysis")
        
        # Simple bar chart for mobile
        fig = px.bar(
            x=list(range(1, min(len(confidence_scores), 20) + 1)),  # Show first 20 for mobile
            y=confidence_scores[:20],
            title="Confidence by Question (First 20)",
            labels={'x': 'Question', 'y': 'Confidence'},
            color_discrete_sequence=['#4facfe']
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

def batch_processing_interface():
    """Batch processing interface"""
    st.subheader("📦 Batch Processing")
    
    st.write("**Upload multiple OMR sheets for batch processing:**")
    
    uploaded_files = st.file_uploader(
        "📁 Upload Multiple OMR Sheets",
        type=['png', 'jpg', 'jpeg', 'tiff', 'bmp', 'pdf'],
        accept_multiple_files=True,
        help="Select multiple OMR sheet images or PDFs"
    )
    
    if uploaded_files:
        st.write(f"📁 {len(uploaded_files)} files selected")
        
        with st.form("batch_processing_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                session_name = st.text_input(
                    "Session Name",
                    placeholder="e.g., Exam_Batch_1",
                    help="Name for this batch processing session"
                )
                
                student_ids_text = st.text_area(
                    "Student IDs (one per line)",
                    placeholder="STUDENT_001\nSTUDENT_002\nSTUDENT_003",
                    help="Enter student IDs in the same order as uploaded files"
                )
            
            with col2:
                sheet_versions_text = st.text_area(
                    "Sheet Versions (one per line)",
                    placeholder="v1\nv1\nv2",
                    help="Enter sheet versions for each file"
                )
                
                confidence_threshold = st.slider(
                    "Confidence Threshold",
                    min_value=0.1,
                    max_value=1.0,
                    value=0.7,
                    step=0.1
                )
            
            if st.form_submit_button("🚀 Process Batch", type="primary"):
                if session_name and student_ids_text and uploaded_files:
                    process_batch(uploaded_files, student_ids_text, sheet_versions_text, 
                                session_name, confidence_threshold)
                else:
                    show_message("Please fill in all required fields", "warning")

def process_batch(uploaded_files, student_ids_text: str, sheet_versions_text: str, 
                session_name: str, confidence_threshold: float):
    """Process batch of OMR sheets"""
    try:
        student_ids = [id.strip() for id in student_ids_text.split('\n') if id.strip()]
        sheet_versions = [v.strip() for v in sheet_versions_text.split('\n') if v.strip()]
        
        if len(student_ids) != len(uploaded_files):
            show_message(f"Number of student IDs ({len(student_ids)}) must match number of files ({len(uploaded_files)})", "error")
            return
        
        show_message(f"🔄 Processing {len(uploaded_files)} sheets in batch...", "info")
        
        # Prepare files for API
        files = []
        for file in uploaded_files:
            files.append(("files", (file.name, file.getvalue(), file.type)))
        
        data = {
            "student_ids": json.dumps(student_ids),
            "sheet_versions": json.dumps(sheet_versions),
            "confidence_threshold": confidence_threshold,
            "session_name": session_name
        }
        
        # Make API request
        result = make_api_request("/process-batch/", "POST", data=data, files=files)
        
        if result:
            show_message(f"✅ Batch processing completed! Processed {result['processed_sheets']} out of {result['total_sheets']} sheets", "success")
            
            # Display batch results
            st.subheader("📊 Batch Results Summary")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Sheets", result['total_sheets'])
            with col2:
                st.metric("Processed", result['processed_sheets'])
            with col3:
                st.metric("Failed", result['failed_sheets'])
            with col4:
                success_rate = (result['processed_sheets'] / result['total_sheets']) * 100 if result['total_sheets'] > 0 else 0
                st.metric("Success Rate", f"{success_rate:.1f}%")
            
    except Exception as e:
        show_message(f"Error in batch processing: {str(e)}", "error")

def results_dashboard():
    """Results dashboard"""
    st.subheader("📊 Results Dashboard")
    
    # Get results from API
    results = make_api_request("/results/?limit=50")
    
    if results:
        st.write(f"📋 Showing {len(results)} recent results")
        
        # Summary metrics
        total_scores = [r['total_score'] for r in results]
        avg_score = np.mean(total_scores)
        max_score = max(total_scores)
        min_score = min(total_scores)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Results", len(results))
        with col2:
            st.metric("Average Score", f"{avg_score:.1f}")
        with col3:
            st.metric("Highest Score", max_score)
        with col4:
            st.metric("Lowest Score", min_score)
        
        # Results table
        st.subheader("📋 Recent Results")
        
        results_data = []
        for result in results[:20]:  # Show first 20 for mobile
            row = {
                'Student ID': result['student_id'],
                'Version': result['sheet_version'],
                'Score': f"{result['total_score']}/100",
                'Processing Time': f"{result['processing_time']:.2f}s",
                'Date': result['created_at'][:10]
            }
            results_data.append(row)
        
        if results_data:
            df = pd.DataFrame(results_data)
            st.dataframe(df, use_container_width=True)
        
        # Analytics
        st.subheader("📈 Analytics")
        
        # Score distribution
        fig = px.histogram(
            x=total_scores,
            nbins=20,
            title="Score Distribution",
            labels={'x': 'Total Score', 'y': 'Count'},
            color_discrete_sequence=['#4facfe']
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        show_message("No results available. Process some OMR sheets first.", "info")

def answer_keys_management():
    """Answer keys management"""
    st.subheader("🔑 Answer Key Management")
    
    # Get current answer keys
    answer_keys = make_api_request("/answer-keys/")
    
    if answer_keys:
        st.write("📋 Current Answer Keys:")
        for key in answer_keys:
            with st.expander(f"Version {key['version']}"):
                st.write(f"**Version:** {key['version']}")
                st.write(f"**Total Questions:** {key['total_questions']}")
                st.write(f"**Questions per Subject:** {key['questions_per_subject']}")
                st.write(f"**Subjects:** {', '.join(key['subjects'])}")
                st.write(f"**Created:** {key['created_at'][:10]}")
    else:
        show_message("No answer keys found", "info")
    
    # Upload new answer key
    st.subheader("➕ Add New Answer Key")
    
    uploaded_key_file = st.file_uploader(
        "📄 Upload Answer Key File",
        type=['json', 'txt', 'csv'],
        help="Upload answer key file (JSON, TXT, or CSV format)"
    )
    
    if uploaded_key_file:
        file_content = uploaded_key_file.getvalue().decode('utf-8')
        file_extension = uploaded_key_file.name.lower().split('.')[-1]
        
        # Auto-parse the file content
        parsed_data = parse_answer_key_file_mobile(file_content, file_extension)
        
        if parsed_data:
            st.success("✅ File parsed successfully!")
            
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
                    value=f"v{len(answer_keys) + 1 if answer_keys else 1}",
                    placeholder="e.g., v1, v2, v3"
                )
                
                if st.button("📥 Create Answer Key", type="primary"):
                    if version_name:
                        success = create_answer_key_from_data_mobile(version_name, parsed_data)
                        if success:
                            st.rerun()
                    else:
                        show_message("Please enter a version name", "warning")
        else:
            show_message("❌ Failed to parse file. Please check the format.", "error")

def parse_answer_key_file_mobile(file_content: str, file_extension: str) -> Optional[Dict]:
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

def create_answer_key_from_data_mobile(version_name: str, parsed_data: Dict) -> bool:
    """Create answer key from parsed data"""
    try:
        # Validate answers
        if len(parsed_data['answers']) != 100:
            show_message(f"Answer key must have exactly 100 answers, got {len(parsed_data['answers'])}", "error")
            return False
        
        if not all(0 <= answer <= 3 for answer in parsed_data['answers']):
            show_message("All answers must be between 0 and 3 (A, B, C, D)", "error")
            return False
        
        # Create answer key via API
        answer_key_data = {
            "version": version_name,
            "answers": parsed_data['answers'],
            "subjects": parsed_data['subjects'],
            "questions_per_subject": parsed_data['questions_per_subject'],
            "total_questions": parsed_data['total_questions']
        }
        
        result = make_api_request("/answer-keys/", "POST", data=answer_key_data)
        
        if result:
            show_message(f"✅ Answer key {version_name} created successfully!", "success")
            return True
        else:
            show_message("❌ Failed to create answer key", "error")
            return False
            
    except Exception as e:
        show_message(f"Error creating answer key: {str(e)}", "error")
        return False

def process_answer_key_file(file_content: str, file_extension: str, version_name: str):
    """Process uploaded answer key file"""
    try:
        if file_extension == 'json':
            data = json.loads(file_content)
            answers = data.get('answers', [])
            subjects = data.get('subjects', ["Mathematics", "Statistics", "Programming", "Data Science", "Machine Learning"])
        elif file_extension == 'txt':
            answers = [int(x) for x in file_content.strip().split()]
            subjects = ["Mathematics", "Statistics", "Programming", "Data Science", "Machine Learning"]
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
        else:
            show_message("Unsupported file format", "error")
            return
        
        if len(answers) != 100:
            show_message(f"Answer key must have exactly 100 answers, got {len(answers)}", "error")
            return
        
        # Create answer key via API
        answer_key_data = {
            "version": version_name,
            "answers": answers,
            "subjects": subjects,
            "questions_per_subject": 20,
            "total_questions": 100
        }
        
        result = make_api_request("/answer-keys/", "POST", data=answer_key_data)
        
        if result:
            show_message(f"✅ Answer key {version_name} created successfully!", "success")
            st.rerun()
        else:
            show_message("❌ Failed to create answer key", "error")
            
    except Exception as e:
        show_message(f"Error processing answer key: {str(e)}", "error")

def main():
    """Main mobile application"""
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>📱 OMR Evaluation System</h1>
        <p>Mobile-Optimized OMR Processing</p>
        <p style="font-size: 0.8em; opacity: 0.8;">Innomatics Research Labs • Production Ready</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Check backend connection
    health = make_api_request("/health")
    if not health:
        st.error("❌ Backend server is not running. Please start the FastAPI server first.")
        st.code("uvicorn backend.main:app --host 0.0.0.0 --port 8000")
        return
    
    # Mobile-optimized tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📱 Mobile Camera", 
        "📦 Batch Process", 
        "📊 Results", 
        "🔑 Answer Keys"
    ])
    
    # Mobile Camera Tab
    with tab1:
        mobile_camera_interface()
    
    # Batch Processing Tab
    with tab2:
        batch_processing_interface()
    
    # Results Tab
    with tab3:
        results_dashboard()
    
    # Answer Keys Tab
    with tab4:
        answer_keys_management()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.8rem;">
        <p>📱 Mobile-Optimized OMR Evaluation System</p>
        <p>Built with FastAPI + Streamlit • Production Ready</p>
        <p>Version 1.0.0 • Innomatics Research Labs</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
