import requests
import os

def test_upload_resume():
    url = "http://127.0.0.1:8000/upload-resume"
    
    # Create a dummy PDF file for testing
    dummy_pdf_path = "test_resume.pdf"
    with open(dummy_pdf_path, "wb") as f:
        f.write(b"%PDF-1.4 header dummy content")
    
    try:
        with open(dummy_pdf_path, "rb") as f:
            files = {"file": (dummy_pdf_path, f, "application/pdf")}
            print(f"Sending POST request to {url}...")
            response = requests.post(url, files=files)
            
        print(f"Status Code: {response.status_code}")
        print(f"Response Body: {response.text}")
        
        if response.status_code == 200:
            print("SUCCESS: Upload endpoint is working correctly.")
        else:
            print("FAILURE: Upload endpoint returned an error.")
            
    except Exception as e:
        print(f"EXCEPTION: An error occurred: {e}")
    finally:
        # Cleanup
        if os.path.exists(dummy_pdf_path):
            os.remove(dummy_pdf_path)

if __name__ == "__main__":
    test_upload_resume()
