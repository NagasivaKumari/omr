"""
Startup Script for OMR Evaluation System
Runs both FastAPI backend and Streamlit frontend
"""

import subprocess
import sys
import time
import os
from pathlib import Path

def start_backend():
    """Start FastAPI backend server"""
    print("🚀 Starting FastAPI Backend Server...")
    
    backend_dir = Path("backend")
    if not backend_dir.exists():
        print("❌ Backend directory not found!")
        return None
    
    try:
        # Start backend server
        backend_process = subprocess.Popen([
            sys.executable, "-m", "uvicorn", 
            "main:app", 
            "--host", "0.0.0.0", 
            "--port", "8000", 
            "--reload"
        ], cwd=backend_dir)
        
        print("✅ Backend server started on http://localhost:8000")
        return backend_process
        
    except Exception as e:
        print(f"❌ Failed to start backend: {e}")
        return None

def start_frontend():
    """Start Streamlit frontend"""
    print("🚀 Starting Streamlit Frontend...")
    
    try:
        # Start frontend server
        frontend_process = subprocess.Popen([
            sys.executable, "-m", "streamlit", 
            "run", "mobile_app.py", 
            "--server.port", "8501",
            "--server.headless", "true"
        ])
        
        print("✅ Frontend server started on http://localhost:8501")
        return frontend_process
        
    except Exception as e:
        print(f"❌ Failed to start frontend: {e}")
        return None

def check_dependencies():
    """Check if required dependencies are installed"""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        "fastapi", "uvicorn", "streamlit", "sqlalchemy",
        "opencv-python", "numpy", "scipy", "scikit-learn",
        "requests", "plotly", "pandas"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("📦 Install them with: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies are installed")
    return True

def main():
    """Main startup function"""
    print("=" * 60)
    print("🎯 OMR Evaluation System - Production Startup")
    print("=" * 60)
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Start backend
    backend_process = start_backend()
    if not backend_process:
        return
    
    # Wait a moment for backend to start
    print("⏳ Waiting for backend to initialize...")
    time.sleep(3)
    
    # Start frontend
    frontend_process = start_frontend()
    if not frontend_process:
        backend_process.terminate()
        return
    
    print("\n" + "=" * 60)
    print("🎉 OMR Evaluation System is running!")
    print("=" * 60)
    print("📱 Frontend: http://localhost:8501")
    print("🔧 Backend API: http://localhost:8000")
    print("📚 API Docs: http://localhost:8000/docs")
    print("=" * 60)
    print("\n💡 Usage Instructions:")
    print("1. Open http://localhost:8501 in your browser")
    print("2. Go to 'Mobile Camera' tab for single sheet processing")
    print("3. Go to 'Batch Process' tab for multiple sheets")
    print("4. Go to 'Results' tab to view processed results")
    print("5. Go to 'Answer Keys' tab to manage answer keys")
    print("\n🛑 Press Ctrl+C to stop both servers")
    
    try:
        # Keep both processes running
        while True:
            time.sleep(1)
            
            # Check if processes are still running
            if backend_process.poll() is not None:
                print("❌ Backend server stopped unexpectedly")
                break
            
            if frontend_process.poll() is not None:
                print("❌ Frontend server stopped unexpectedly")
                break
                
    except KeyboardInterrupt:
        print("\n🛑 Shutting down servers...")
        
        # Terminate processes
        if backend_process:
            backend_process.terminate()
            print("✅ Backend server stopped")
        
        if frontend_process:
            frontend_process.terminate()
            print("✅ Frontend server stopped")
        
        print("👋 OMR Evaluation System stopped")

if __name__ == "__main__":
    main()
