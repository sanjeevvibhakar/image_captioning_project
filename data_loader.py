import os
import json
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoTokenizer

class CocoCaptionDataset(Dataset):
    def __init__(self, img_dir, annotation_file, tokenizer_name='bert-base-uncased', max_length=30, transform=None):
        """
        img_dir: folder containing images (e.g. ./data/train2017/)
        annotation_file: path to COCO captions JSON (e.g. ./data/annotations/annotations/captions_train2017.json)
        tokenizer_name: HuggingFace tokenizer (default: bert-base-uncased)
        max_length: max token length for captions
        transform: torchvision image transforms
        """
        self.img_dir = img_dir
        self.transform = transform
        
        # Load COCO captions JSON file
        with open(annotation_file, 'r') as f:
            captions_data = json.load(f)
        
        self.img_id_to_filename = {item['id']: item['file_name'] for item in captions_data['images']}
        self.captions = captions_data['annotations']
        
        # Initialize a tokenizer for caption text
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        caption_entry = self.captions[idx]
        img_id = caption_entry['image_id']
        caption_text = caption_entry['caption']
        
        # Get image file path
        img_filename = self.img_id_to_filename[img_id]
        img_path = os.path.join(self.img_dir, img_filename)
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Tokenize caption and get tensors
        encoded_caption = self.tokenizer(
            caption_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return image, encoded_caption.input_ids.squeeze(), encoded_caption.attention_mask.squeeze()

# Define the image transformations for preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

if __name__ == "__main__":
    # Make sure this path matches your extracted annotation file location!
    train_img_dir = './data/train2017'
    train_annotation_file = './data/annotations/annotations/captions_train2017.json'  # <-- update path as needed

    train_dataset = CocoCaptionDataset(
        img_dir=train_img_dir,
        annotation_file=train_annotation_file,
        tokenizer_name='bert-base-uncased',
        max_length=30,
        transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)

    # Quick batch test to check outputs
    for images, input_ids, attention_mask in train_loader:
        print("Image batch shape:", images.shape)
        print("Token IDs batch shape:", input_ids.shape)
        print("Attention mask batch shape:", attention_mask.shape)
        break
