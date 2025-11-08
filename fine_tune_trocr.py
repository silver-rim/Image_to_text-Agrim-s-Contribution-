import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import pandas as pd
import os

class OCRDataset(Dataset):
    def __init__(self, df, processor, image_dir):
        self.df = df
        self.processor = processor
        self.image_dir = image_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        filename = self.df['filename'][idx]
        text = self.df['text'][idx]
        image_path = os.path.join(self.image_dir, os.path.basename(filename))
        image = Image.open(image_path).convert("RGB")
        
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(text, padding="max_length", max_length=64, truncation=True).input_ids
        labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]
        
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}

def train(model, train_dataloader, epochs=1, lr=5e-5):
    model.train()
    optimizer = AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):
        for batch in train_dataloader:
            optimizer.zero_grad()
            input_ids = batch["labels"].to(model.device)
            pixel_values = batch["pixel_values"].to(model.device)

            outputs = model(pixel_values=pixel_values, labels=input_ids)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch + 1}, Loss: {loss.item()}")

if __name__ == "__main__":
    # Load data
    train_df = pd.read_csv('cropped/train_labels.csv')
    train_df['filename'] = train_df['filename'].apply(lambda x: os.path.basename(x))

    # Initialize processor and model
    processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
    model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')

    # Create Datasets
    train_dataset = OCRDataset(train_df, processor, 'cropped/Train')

    # Create DataLoaders
    train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)

    # Set model to training mode
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    # Fine-tune the model
    train(model, train_dataloader, epochs=1)

    # Save the fine-tuned model
    model.save_pretrained('./trocr_fine_tuned')
    processor.save_pretrained('./trocr_fine_tuned')