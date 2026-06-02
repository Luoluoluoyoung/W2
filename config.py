import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, 'dataset', 'weather_attribute')
TRAIN_DIR = os.path.join(DATA_DIR, 'images')
ATTR_DIR = os.path.join(DATA_DIR, 'attributes')

MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

WEATHER_LABELS = [
    'Cloudy',
    'Sunny',
    'Rain',
    'Snow',
    'Fog',
    'Haze',
    'Thunder',
    'Drizzle',
    'Sunrise',
    'Sunset'
]

LABEL_MAPPING = {
    'Cloudy': 0,
    'Sunny': 1,
    'Rain': 2,
    'Snow': 3,
    'Fog': 4,
    'Haze': 5,
    'Thunder': 6,
    'Drizzle': 7,
    'Sunrise': 8,
    'Sunset': 9
}

NUM_CLASSES = len(WEATHER_LABELS)

IMAGE_SIZE = 224
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 50
WEIGHT_DECAY = 0.0001

TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1