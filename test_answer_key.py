"""
Test script to upload answer key via API
"""

import requests
import json

# Test answer key upload
def test_answer_key_upload():
    url = "http://localhost:8000/answer-keys/"
    
    # Read the answer key
    with open("sample_data/answer_key_v1.json", "r") as f:
        answer_key_data = json.load(f)
    
    headers = {
        "Authorization": "Bearer admin",
        "Content-Type": "application/json"
    }
    
    try:
        response = requests.post(url, json=answer_key_data, headers=headers)
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.text}")
        
        if response.status_code == 200:
            print("✅ Answer key uploaded successfully!")
        else:
            print("❌ Failed to upload answer key")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_answer_key_upload()
