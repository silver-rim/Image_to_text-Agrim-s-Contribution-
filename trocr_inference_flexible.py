import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import os
import pandas as pd

class TrOCRInference:
    def __init__(self, use_finetuned=True):
        if use_finetuned and os.path.exists('./trocr_fine_tuned'):
            print("Loading fine-tuned model...")
            self.processor = TrOCRProcessor.from_pretrained('./trocr_fine_tuned')
            self.model = VisionEncoderDecoderModel.from_pretrained('./trocr_fine_tuned')
        else:
            print("Loading pre-trained model...")
            self.processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
            self.model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')
        
    def predict_image(self, image_path):
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
        generated_ids = self.model.generate(pixel_values)
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return generated_text

if __name__ == "__main__":
    # Set to False to use pre-trained model, True to use fine-tuned if available
    use_finetuned = True
    inference = TrOCRInference(use_finetuned=use_finetuned)
    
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
    
    output_file = 'Cropped_inference_finetuned.txt' if use_finetuned else 'Cropped_inference_pretrained.txt'
    with open(output_file, 'w') as f:
        f.write('\n'.join(results))
    
    print(f"Inference complete. Results saved to {output_file}")