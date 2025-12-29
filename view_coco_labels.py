import json
from PIL import Image
import matplotlib.pyplot as plt
import os

# Paths
annotation_file = "./data/annotations/captions_train2017.json"
image_folder = "./data/train2017"

# Load annotations
with open(annotation_file, "r") as f:
    annotations = json.load(f)

# Pick an example image ID (or use your own)
example_image_id = annotations["annotations"][0]["image_id"]

# Find image file name
image_info = next(img for img in annotations["images"] if img["id"] == example_image_id)
image_filename = image_info["file_name"]

# Get all captions for that image
captions = [ann["caption"] for ann in annotations["annotations"] if ann["image_id"] == example_image_id]

# Show results
print(f"🖼️ Image file: {image_filename}")
print("📜 Captions:")
for i, cap in enumerate(captions):
    print(f"  {i+1}. {cap}")

# Show image
image_path = os.path.join(image_folder, image_filename)
if os.path.exists(image_path):
    img = Image.open(image_path)
    plt.imshow(img)
    plt.axis("off")
    plt.title(captions[0])  # Show first caption as title
    plt.show()
else:
    print("⚠️ Image file not found:", image_path)
