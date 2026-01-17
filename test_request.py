
import requests

url = 'http://localhost:5001/predict'
image_path = r'dataset\dataset\test\Strawberry___healthy\8c7b0f08-a935-47d6-8060-c4223c7c1be1___RS_HL 4801.JPG'

try:
    with open(image_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(url, files=files)
    
    print(f"Status Code: {response.status_code}")
    print("Response JSON:")
    print(response.json())
except Exception as e:
    print(f"Error: {e}")
