import torch
from torchvision import transforms
from PIL import Image
import os
import config
from .model import load_model

class WeatherPredictor:
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = os.path.join(config.MODEL_DIR, 'best_model.pth')
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = load_model(model_path)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def predict(self, image_path):
        image = Image.open(image_path).convert('RGB')
        image = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
        
        label = config.WEATHER_LABELS[predicted.item()]
        confidence = probabilities[0][predicted.item()].item()
        
        return {
            'label': label,
            'confidence': round(confidence * 100, 2),
            'predictions': [
                {'label': config.WEATHER_LABELS[i], 'probability': round(probabilities[0][i].item() * 100, 2)}
                for i in range(config.NUM_CLASSES)
            ]
        }

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Weather Classification Prediction')
    parser.add_argument('--image', required=True, help='Path to the image file')
    parser.add_argument('--model', default=None, help='Path to the model file')
    
    args = parser.parse_args()
    
    predictor = WeatherPredictor(args.model)
    result = predictor.predict(args.image)
    
    print(f"Predicted Weather: {result['label']}")
    print(f"Confidence: {result['confidence']}%")
    print("\nAll predictions:")
    for pred in result['predictions']:
        print(f"  {pred['label']}: {pred['probability']}%")

if __name__ == '__main__':
    main()