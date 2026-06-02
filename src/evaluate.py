import torch
import torch.nn as nn
from tqdm import tqdm
import os
import config
from .dataset import get_dataloaders
from .model import load_model

def evaluate(model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    _, _, test_loader = get_dataloaders()
    
    model = load_model(model_path)
    model = model.to(device)
    model.eval()
    
    criterion = nn.CrossEntropyLoss()
    
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Evaluating'):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            test_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    test_loss /= test_total
    test_acc = 100 * test_correct / test_total
    
    print(f'Test Loss: {test_loss:.4f}')
    print(f'Test Accuracy: {test_acc:.2f}%')
    
    return test_acc, all_preds, all_labels

def main():
    model_path = os.path.join(config.MODEL_DIR, 'best_model.pth')
    if os.path.exists(model_path):
        evaluate(model_path)
    else:
        print(f"Model not found at {model_path}")
        print("Please train the model first using python -m src.train")

if __name__ == '__main__':
    main()