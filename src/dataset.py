import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import config

class WeatherDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def load_attributes(attr_dir):
    attr_map = {}
    for filename in os.listdir(attr_dir):
        if filename.endswith('.txt'):
            img_id = filename.split('.')[0]
            attr_path = os.path.join(attr_dir, filename)
            with open(attr_path, 'r', encoding='utf-8') as f:
                attrs = f.read().strip()
            attr_map[img_id] = attrs
    return attr_map

def parse_label(attr_str):
    parts = attr_str.split('+')
    if len(parts) == 1:
        return config.LABEL_MAPPING.get(parts[0], 0)
    else:
        primary_label = parts[0]
        return config.LABEL_MAPPING.get(primary_label, 0)

def prepare_data():
    attr_map = load_attributes(config.ATTR_DIR)
    
    image_paths = []
    labels = []
    
    for img_file in os.listdir(config.TRAIN_DIR):
        if img_file.endswith('.jpg'):
            img_id = img_file.split('.')[0]
            img_path = os.path.join(config.TRAIN_DIR, img_file)
            
            if img_id in attr_map:
                label = parse_label(attr_map[img_id])
                image_paths.append(img_path)
                labels.append(label)
    
    return image_paths, labels

def get_dataloaders():
    image_paths, labels = prepare_data()
    
    transform_train = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    transform_val = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = WeatherDataset(image_paths, labels, transform=None)
    
    total_size = len(dataset)
    train_size = int(total_size * config.TRAIN_SPLIT)
    val_size = int(total_size * config.VAL_SPLIT)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
    
    train_dataset.dataset.transform = transform_train
    val_dataset.dataset.transform = transform_val
    test_dataset.dataset.transform = transform_val
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4)
    
    return train_loader, val_loader, test_loader

if __name__ == '__main__':
    train_loader, val_loader, test_loader = get_dataloaders()
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    for images, labels in train_loader:
        print(f"Image shape: {images.shape}")
        print(f"Labels: {labels[:10]}")
        break