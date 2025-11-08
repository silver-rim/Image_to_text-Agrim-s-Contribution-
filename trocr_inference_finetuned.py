import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import os
import pandas as pd

class TrOCRInference:
    def __init__(self, model_path='./trocr_fine_tuned'):
        self.processor = TrOCRProcessor.from_pretrained(model_path)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_path)
        
    def predict_image(self, image_path):
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
        generated_ids = self.model.generate(pixel_values)
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return generated_text

if __name__ == "__main__":
    inference = TrOCRInference()
    
    test_dir = 'cropped/Test'
    results = []
    
    for filename in os.listdir(test_dir):
        if filename.endswith('.png'):
            image_path = os.path.join(test_dir, filename)
            try:
                text = inference.predict_image(image_path)
                results.append(f"{filename}: {text}")
                print(f"Processed {filename}: {text}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                results.append(f"{filename}: ERROR")
    
    with open('Cropped_inference_finetuned.txt', 'w') as f:
        f.write('\n'.join(results))
    
    print(f"Inference complete. Results saved to Cropped_inference_finetuned.txt")