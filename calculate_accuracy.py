import pandas as pd
import os

def calculate_accuracy(ground_truth_file, predictions_file):
    # Read ground truth labels
    ground_truth_df = pd.read_csv(ground_truth_file)
    ground_truth = {}
    for _, row in ground_truth_df.iterrows():
        filename = os.path.basename(row['filename'])
        ground_truth[filename] = row['text']

    # Read predictions
    with open(predictions_file, 'r') as f:
        predictions = f.readlines()

    correct_predictions = 0
    total_predictions = 0

    for line in predictions:
        line = line.strip()
        if ':' in line:
            parts = line.split(':', 1)
            filename = parts[0].strip()
            prediction = parts[1].strip()

            if filename in ground_truth:
                total_predictions += 1
                if prediction.lower() == str(ground_truth[filename]).lower():
                    correct_predictions += 1

    accuracy = (correct_predictions / total_predictions) * 100 if total_predictions > 0 else 0
    return accuracy

if __name__ == "__main__":
    accuracy = calculate_accuracy('cropped/test_labels.csv', 'Cropped_inference.txt')
    print(f"Accuracy: {accuracy:.2f}%")