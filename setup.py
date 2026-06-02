from setuptools import setup, find_packages

setup(
    name='weather_classification',
    version='1.0.0',
    description='Weather Classification using MobileNetV3-Large',
    author='',
    author_email='',
    packages=find_packages(),
    install_requires=[
        'torch>=2.0.0',
        'torchvision>=0.15.0',
        'Pillow>=9.0.0',
        'numpy>=1.24.0',
        'scikit-learn>=1.2.0',
        'Flask>=2.3.0',
        'gunicorn>=20.1.0',
        'pandas>=2.0.0',
        'matplotlib>=3.7.0',
        'tqdm>=4.65.0'
    ],
    entry_points={
        'console_scripts': [
            'weather-train=src.train:main',
            'weather-evaluate=src.evaluate:main',
            'weather-predict=src.predict:main',
        ],
    },
    include_package_data=True,
    zip_safe=False,
)