from google.colab import drive
drive.mount('/content/drive')

# Import necessary packages
!pip install ultralytics

from ultralytics import YOLO
import yaml
model = YOLO('yolov8n.pt')

# Paths to dataset
train_images = '/content/drive/MyDrive/dataset 141/train/images'
train_labels = '/content/drive/MyDrive/dataset 141/train/labels'
val_images = '/content/drive/MyDrive/dataset 141/test/images'
val_labels = '/content/drive/MyDrive/dataset 141/test/labels'

# Create or modify the data.yaml file
data_yaml = {
    'train': train_images,
    'val': val_images,
    'nc': 8,  # Adjust based on the actual number of classes
    'names': ['angle_0','angle_135','angle_180','angle_225','angle_270','angle_315','angle_45','angle_90']  # Replace with your actual class names
}

# Save the yaml configuration
with open('data.yaml', 'w') as yaml_file:
    yaml.dump(data_yaml, yaml_file, default_flow_style=False)

# Train the model with specific parameters

import gc # import garbage collector
import torch # import the torch module

# Clear the cache to release previously held GPU memory
torch.cuda.empty_cache()
gc.collect() # manually collect garbage
# Load a pretrained model or create a new one
model = YOLO('yolov8n.pt')  # Load a pretrained YOLOv8n model

results = model.train(
    data='data.yaml', # Changed data=data.yaml to data='data.yaml'
    epochs=8,  # Increase the number of epochs
    batch=8,  # Reduce batch size from 32 to 16 or even lower (8 or 4)
    imgsz=640,  # Reduce image size from 100 to 64 or 32
    lr0=0.0001,  # Decrease learning rate for fine-tuning
    optimizer='SGD',  # Try AdamW optimizer
    augment=True,  # Keep augmentation enabled
    patience=20,  # Increase patience for early stopping
    val=True,  # Validate after each epoch
    workers=4,  # Reduce the number of workers to lower memory pressure
    device='cpu'  # Use GPU if available
)

model.save('yolov8m_trained.pt')

import matplotlib.pyplot as plt
from PIL import Image
import os

# Path to your validation images directory
val_images = '/content/drive/MyDrive/dataset 141/test/images'

# Load the YOLOv8 model (either trained or the original)
model = YOLO('yolov8m_trained.pt')  # Use your trained model

# List a few sample images for visualization
sample_images = os.listdir(val_images)[:5]  # Get the first 5 images

# Generate predictions and visualize the results
for image_name in sample_images:
    image_path = os.path.join(val_images, image_name)

    # Perform inference on the image
    results = model(image_path)

    # Convert image to display format
    image = Image.open(image_path)
    plt.figure(figsize=(10, 10))

    # Plot original image with bounding boxes and labels
    plt.imshow(results[0].plot())  # The plot method visualizes predictions directly on the image
    plt.title(f"Predictions for {image_name}")
    plt.axis('off')
    plt.show()

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from ultralytics import YOLO

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from ultralytics import YOLO
import os

true_labels = []  # List to store true labels
predicted_labels = []  # List to store predicted labels

# Define the path to your validation images directory
valid_images_path = '/content/drive/MyDrive/dataset 141/test/images'  # Replace with your actual path

# Assuming you have the class names in the same order as during training
class_names = ['angle_0','angle_135','angle_180','angle_225','angle_270','angle_315','angle_45','angle_90']

# Example function to get true labels from a label file
def get_true_label(image_file):
    # Assuming there is a corresponding label file for each image
    label_file_path = os.path.join('/content/drive/MyDrive/dataset 141/test/labels', image_file.replace('.jpg', '.txt'))
    if os.path.exists(label_file_path):
        with open(label_file_path, 'r') as file:
            for line in file:
                # Assuming the first number in the label file corresponds to the class index
                true_label = int(line.split()[0])  # Adjust if label format is different
                return true_label
    return -1  # If label file does not exist or is empty
model = YOLO('yolov8m_trained.pt')
# Loop through your validation images
for image_file in os.listdir(valid_images_path):
    if image_file.endswith('.jpg'):  # Change the extension as needed
        image_path = os.path.join(valid_images_path, image_file)

        # Get the true label from the label file
        true_label = get_true_label(image_file)
        if true_label != -1:  # Only append if a valid label is found
            true_labels.append(true_label)

            # Predict using the model
            results = model.predict(image_path)

            # Assuming the first detection is the most confident
            if results[0].boxes:
                predicted_label = int(results[0].boxes.cls[0].item())  # Convert to int
            else:
                predicted_label = -1  # Assign a value that indicates no prediction

            predicted_labels.append(predicted_label)

# Convert lists to NumPy arrays for confusion matrix
true_labels = np.array(true_labels)
predicted_labels = np.array(predicted_labels)

# Remove any predictions that are -1 (indicating no prediction)
mask = predicted_labels != -1
true_labels = true_labels[mask]
predicted_labels = predicted_labels[mask]

# Calculate overall accuracy
correct_predictions = np.sum(true_labels == predicted_labels)
total_predictions = len(true_labels)
accuracy = (correct_predictions / total_predictions) * 100 if total_predictions > 0 else 0

print(f'Overall Accuracy: {accuracy:.2f}%')

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from ultralytics import YOLO
import os

true_labels = []  # List to store true labels
predicted_labels = []  # List to store predicted labels

# Define the path to your validation images directory
valid_images_path = '/content/drive/MyDrive/dataset 141/test/images'  # Replace with your actual path

# Assuming you have the class names in the same order as during training

class_names = ['angle_0','angle_135','angle_180','angle_225','angle_270','angle_315','angle_45','angle_90']

# Example function to get true labels from a label file
def get_true_label(image_file):
    # Assuming there is a corresponding label file for each image
    label_file_path = os.path.join('/content/drive/MyDrive/dataset 141/test/labels', image_file.replace('.jpg', '.txt'))
    if os.path.exists(label_file_path):
        with open(label_file_path, 'r') as file:
            for line in file:
                # Assuming the first number in the label file corresponds to the class index
                true_label = int(line.split()[0])  # Adjust if label format is different
                return true_label
    return -1  # If label file does not exist or is empty
model = YOLO('yolov8m_trained.pt')
# Loop through your validation images
for image_file in os.listdir(valid_images_path):
    if image_file.endswith('.jpg'):  # Change the extension as needed
        image_path = os.path.join(valid_images_path, image_file)

        # Get the true label from the label file
        true_label = get_true_label(image_file)
        if true_label != -1:  # Only append if a valid label is found
            true_labels.append(true_label)

            # Predict using the model
            results = model.predict(image_path)

            # Print the predictions to check if they are being made
            print(f"Predictions for {image_file}: {results}")

            # Assuming the first detection is the most confident
            if results[0].boxes:
                predicted_label = int(results[0].boxes.cls[0].item())  # Convert to int
            else:
                predicted_label = -1  # Assign a value that indicates no prediction

            predicted_labels.append(predicted_label)

# Convert lists to NumPy arrays for confusion matrix
true_labels = np.array(true_labels)
predicted_labels = np.array(predicted_labels)

# Remove any predictions that are -1 (indicating no prediction)
mask = predicted_labels != -1
true_labels = true_labels[mask]
predicted_labels = predicted_labels[mask]

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from ultralytics import YOLO
import os

# Map string labels to numerical indices
label_mapping = {'angle_0': 0, 'angle_45': 1,'angle_90':2,'angle_135':3,'angle_180':4,'angle_225':5,'angle_270':6,'angle_315':7}
class_names = ['angle_0','angle_135','angle_180','angle_225','angle_270','angle_315','angle_45','angle_90']

def get_true_label(image_file):
    label_file_path = os.path.join('/content/drive/MyDrive/dataset 141/test/labels', image_file.replace('.jpg', '.txt'))
    if os.path.exists(label_file_path):
        with open(label_file_path, 'r') as file:
            for line in file:
                true_label_str = line.split()[0]
                true_label = label_mapping.get(true_label_str, -1)
                return true_label
    return -1

true_labels = []
predicted_labels = []
valid_images_path = '/content/drive/MyDrive/dataset 141/test/images'
model = YOLO('yolov8m_trained.pt')

for image_file in os.listdir(valid_images_path):
    if image_file.endswith('.jpg'):
        image_path = os.path.join(valid_images_path, image_file)
        true_label = get_true_label(image_file)
        if true_label != -1:
            true_labels.append(true_label)
            results = model.predict(image_path)
            if results[0].boxes:
                predicted_label_str = results[0].boxes.cls[0].item()
                # Convert predicted label to numerical index using label_mapping
                predicted_label = label_mapping.get(class_names[int(predicted_label_str)], -1)

            else:
                predicted_label = -1
            predicted_labels.append(predicted_label)

true_labels = np.array(true_labels)
predicted_labels = np.array(predicted_labels)

mask = predicted_labels != -1
true_labels = true_labels[mask]
predicted_labels = predicted_labels[mask]

# Calculate overall accuracy
# ... (rest of your code for calculating accuracy, confusion matrix, etc.)

# Calculate class-wise accuracy
if true_labels.size > 0 and predicted_labels.size > 0:  # Check if arrays are not empty
    cm = confusion_matrix(true_labels, predicted_labels)
    class_accuracies = {}
    for i in range(len(class_names)):
        # Check if index i is within the bounds of the confusion matrix
        if i < cm.shape[0]:  # Ensure index i is valid for the confusion matrix
            TP = cm[i, i]  # True Positives
            FN = np.sum(cm[i, :]) - TP  # False Negatives
            if TP + FN > 0:  # To avoid division by zero
                class_accuracy = (TP / (TP + FN)) * 100
            else:
                class_accuracy = 0
            class_accuracies[class_names[i]] = class_accuracy
        else:
            print(f"Warning: Class {class_names[i]} not found in predictions.")
            class_accuracies[class_names[i]] = 0  # or another appropriate value

    # Print class-wise accuracies
    print("\nClass-wise Accuracy:")
    for class_name, acc in class_accuracies.items():
        print(f"{class_name}: {acc:.2f}%")
else:
    print("Warning: No true or predicted labels found, cannot calculate class-wise accuracy.")

# prompt: roc graph

from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import numpy as np

# Assuming you have true_labels and predicted_labels as defined in the previous code

# Check if true_labels and predicted_labels are empty
if true_labels.size == 0 or predicted_labels.size == 0:
    print("Warning: No true or predicted labels found, cannot generate ROC curve.")
else:
    # Binarize the labels for multi-class ROC curve
    y_true = label_binarize(true_labels, classes=np.arange(len(class_names)))
    y_pred = label_binarize(predicted_labels, classes=np.arange(len(class_names)))

    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(len(class_names)):
        fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_pred[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot ROC curve for each class
    plt.figure(figsize=(10, 8))
    for i in range(len(class_names)):
        plt.plot(fpr[i], tpr[i], label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')

    plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line representing random guessing
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.show()
