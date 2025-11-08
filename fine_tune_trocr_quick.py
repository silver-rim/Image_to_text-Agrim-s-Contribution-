import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import os

class OCRDataset(Dataset):
    def __init__(self, csv_file, image_dir, processor, max_target_length=128):
        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self):
        return min(len(self.data), 50)  # Limit to 50 samples for quick testing

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image_path = os.path.join(self.image_dir, row['filename'])
        text = str(row['text'])
        
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
        
        labels = self.processor.tokenizer(text, padding="max_length", max_length=self.max_target_length, truncation=True).input_ids
        labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]
        
        return {"pixel_values": pixel_values.squeeze(), "labels": torch.tensor(labels)}

def train_quick(model, train_dataloader, steps=10, lr=5e-5):
    """Quick training function for testing the pipeline"""
    model.train()
    optimizer = AdamW(model.parameters(), lr=lr)
    
    print(f"Starting quick training with {steps} steps...")
    
    for step, batch in enumerate(train_dataloader):
        if step >= steps:
            break
            
        pixel_values = batch["pixel_values"]
        labels = batch["labels"]
        
        outputs = model(pixel_values=pixel_values, labels=labels)
        loss = outputs.loss
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        if step % 2 == 0:
            print(f"Step {step+1}/{steps}, Loss: {loss.item():.4f}")
    
    print("Quick training completed!")
    return model

if __name__ == "__main__":
    processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
    model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')
    
    train_dataset = OCRDataset(csv_file='cropped/train_labels.csv', 
                              image_dir='cropped/Train', 
                              processor=processor)
    
    train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    
    print(f"Training on {len(train_dataset)} samples...")
    
    trained_model = train_quick(model, train_dataloader, steps=10)
    
    print("Saving fine-tuned model...")
    trained_model.save_pretrained('./trocr_fine_tuned')
    processor.save_pretrained('./trocr_fine_tuned')
    
    print("Fine-tuning complete! Model saved to ./trocr_fine_tuned")