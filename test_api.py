"""
Test script to check answer keys and upload new one
"""

import requests
import json

def test_api():
    base_url = "http://localhost:8000"
    headers = {"Authorization": "Bearer admin"}
    
    # Check existing answer keys
    print("🔍 Checking existing answer keys...")
    try:
        response = requests.get(f"{base_url}/answer-keys/", headers=headers)
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            answer_keys = response.json()
            print(f"Found {len(answer_keys)} answer keys:")
            for key in answer_keys:
                print(f"  - Version: {key['version']}")
        else:
            print(f"Error: {response.text}")
    except Exception as e:
        print(f"Error checking answer keys: {e}")
    
    # Try to upload a new version
    print("\n📤 Uploading new answer key version...")
    answer_key_data = {
        "version": "v2",
        "answers": [0, 1, 1, 2, 0, 1, 0, 2, 1, 0, 2, 1, 0, 1, 2, 0, 1, 2, 0, 1, 1, 0, 1, 1, 2, 0, 1, 2, 1, 0, 1, 0, 2, 1, 1, 0, 1, 2, 0, 1, 1, 1, 1, 2, 1, 0, 1, 2, 1, 0, 1, 0, 2, 1, 1, 0, 1, 2, 0, 1, 1, 2, 1, 1, 1, 0, 1, 2, 1, 0, 1, 0, 2, 1, 1, 0, 1, 2, 0, 1, 1, 1, 2, 1, 2, 0, 1, 2, 1, 0, 1, 0, 2, 1, 1, 0, 1, 2, 0, 1],
        "subjects": ["Mathematics", "Statistics", "Programming", "Data Science", "Machine Learning"],
        "questions_per_subject": 20,
        "total_questions": 100
    }
    
    try:
        response = requests.post(f"{base_url}/answer-keys/", json=answer_key_data, headers=headers)
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            print("✅ Answer key v2 uploaded successfully!")
        else:
            print(f"❌ Failed to upload: {response.text}")
    except Exception as e:
        print(f"Error uploading answer key: {e}")

if __name__ == "__main__":
    test_api()
