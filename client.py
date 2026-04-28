import os
import requests
import sys

def predict_image(image_path, server_url="http://localhost:8888/predict"):
    if not os.path.exists(image_path):
        print(f"Error: Could not find image file at '{image_path}'")
        return
        
    print(f"Sending image '{os.path.basename(image_path)}' to API Server ({server_url})...")
    
    with open(image_path, 'rb') as f:
        files = {
            "file": (os.path.basename(image_path), f, "image/jpeg")
        }
        
        try:
            response = requests.post(server_url, files=files)
            if response.status_code == 200:
                result = response.json()
                print("\n[+] Response from Server API:")
                print("========================================")
                print(f" - Message: {result.get('message')}")
            else:
                print(f"[-] API returned error {response.status_code}: {response.text}")
                
        except requests.exceptions.ConnectionError:
            print("\n[-] Connection Error: Could not send request to Server.")
            print("Please ensure you have started uvicorn on Port 8888.")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if len(sys.argv) > 1:
        test_image = sys.argv[1]
    else:
        test_image = os.path.join(base_dir, "Train", "Pasture", "Pasture_2.jpg")
        print(f"Using default test image: {test_image}")
        
    predict_image(test_image)