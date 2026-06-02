import torch
import torch.nn as nn
import torchvision.models as models
import config

def build_model():
    model = models.mobilenet_v3_large(pretrained=True)
    
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_ftrs, config.NUM_CLASSES)
    
    return model

class WeatherModel(nn.Module):
    def __init__(self):
        super(WeatherModel, self).__init__()
        self.base_model = models.mobilenet_v3_large(pretrained=True)
        self.base_model.classifier[3] = nn.Linear(
            self.base_model.classifier[3].in_features, 
            config.NUM_CLASSES
        )
    
    def forward(self, x):
        return self.base_model(x)

def save_model(model, path):
    torch.save(model.state_dict(), path)

def load_model(path):
    model = build_model()
    state_dict = torch.load(path, map_location=torch.device('cpu'))
    
    model.load_state_dict(state_dict)
    model.eval()
    return model

if __name__ == '__main__':
    model = build_model()
    print(model)
    
    dummy_input = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")