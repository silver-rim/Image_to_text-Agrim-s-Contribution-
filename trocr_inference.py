import os
import pandas as pd
import requests
from PIL import Image
# It's good practice to handle potential import errors
try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
except ImportError:
    print("Error: The 'transformers' library is not installed.")
    print("Please install it by running: pip install transformers torch pillow")
    exit()

class TrOCRInference:
    """
    A class to handle OCR tasks using a pre-trained TrOCR model.
    The model is loaded once during initialization for efficient inference.
    """
    def __init__(self, model_name='microsoft/trocr-base-handwritten'):
        """
        Initializes and loads the TrOCR model and processor.
        """
        print("Initializing TrOCR model and processor...")
        try:
            self.processor = TrOCRProcessor.from_pretrained(model_name)
            self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
            print("...Model and processor loaded successfully.")
        except Exception as e:
            print(f"\n❌ An error occurred while loading the model from Hugging Face.")
            print("This could be a network issue or a problem with the transformers library.")
            print(f"Error details: {e}")
            # If the model fails to load, we cannot proceed.
            raise

    def process_image(self, image_path_or_url):
        """
        Performs OCR on a single image.

        Args:

            image_path_or_url (str): The path to a local image file or a URL of an image.

        Returns:
            str: The recognized text, or None if an error occurred.
        """
        # --- Stage 1: Load Image ---
        print(f"\nStage 1: Loading image from '{image_path_or_url}'...")
        try:
            if image_path_or_url.startswith(('http://', 'https://')):
                image = Image.open(requests.get(image_path_or_url, stream=True).raw).convert("RGB")
            else:
                print(f"Attempting to open image from local path: {image_path_or_url}")
                image = Image.open(image_path_or_url).convert("RGB")
            print("...Image loaded successfully.")
        except Exception as e:
            print(f"\n❌ An error occurred while opening the image.")
            print("Please check if the URL is correct or if the local file path exists.")
            print(f"Error details: {e}")
            return None

        # --- Stage 2: Process and Generate Text ---
        print("\nStage 2: Processing image and generating text (this may take a moment)...")
        try:
            print("Encoding image...")
            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
            print("Generating text...")
            generated_ids = self.model.generate(pixel_values)
            print("Decoding text...")
            generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            print("...Text generated successfully.")
        except Exception as e:
            print(f"\n❌ An error occurred during text generation or processing.")
            print(f"Error details: {e}")
            return None

        return generated_text


if __name__ == '__main__':
    try:
        print("--- Starting OCR Process ---")
        ocr_engine = TrOCRInference()

        # --- Configuration for Dataset ---
        CROPPED_DIR = 'cropped/Test'  # Directory containing cropped images
        # Get a list of all image files in the directory
        image_files = [f for f in os.listdir(CROPPED_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))]
        
        results = []

        # --- Perform OCR on each image ---
        for image_file in image_files:
            image_path = os.path.join(CROPPED_DIR, image_file)
            recognized_text = ocr_engine.process_image(image_path)
            
            if recognized_text is not None:
                results.append({'filename': image_file, 'recognized_text': recognized_text})
                print(f"✅ Decoded Text for {image_file}: {recognized_text}")
            else:
                results.append({'filename': image_file, 'recognized_text': 'Error'}) 
                print(f"--- OCR process failed for {image_file}. ---")

        # --- Save Results to a Text File ---
        output_file = 'Cropped_inference.txt'
        with open(output_file, 'w') as f:
            for result in results:
                f.write(f"{result['filename']}: {result['recognized_text']}\n")
        
        print(f"\n--- All inferences saved to {output_file} ---")

    except Exception as e:
        print(f"\nA critical error occurred during script execution: {e}")