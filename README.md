# 天气分类识别系统

基于 MobileNetV3-Large 的天气图像分类项目，支持在 MO 平台部署。

## 项目结构

```
weather_classification/
├── config.py              # 配置文件
├── requirements.txt       # 依赖列表
├── setup.py              # 安装脚本
├── gunicorn.conf.py      # Gunicorn 配置
├── start.sh              # 启动脚本
├── src/
│   ├── __init__.py       # 包初始化
│   ├── model.py          # 模型定义
│   ├── dataset.py        # 数据集加载
│   ├── train.py          # 训练脚本
│   ├── evaluate.py       # 评估脚本
│   ├── predict.py        # 预测模块
│   └── app.py            # Flask 应用
├── templates/
│   └── index.html        # 前端页面
├── dataset/
│   └── weather_attribute/
│       ├── images/       # 图像文件
│       └── attributes/   # 属性标签
├── models/               # 模型保存目录
└── uploads/              # 上传文件目录
```

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- torchvision 0.15+

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据准备

数据集位于 `dataset/weather_attribute/` 目录下：
- `images/`: 包含天气图像（000001.jpg - 005699.jpg）
- `attributes/`: 包含对应标签文件

支持的天气类别：
- Cloudy (多云)
- Sunny (晴天)
- Rain (下雨)
- Snow (下雪)
- Fog (雾)
- Haze (雾霾)
- Thunder (雷电)
- Drizzle (毛毛雨)
- Sunrise (日出)
- Sunset (日落)

## 模型训练

```bash
python -m src.train
```

训练参数可在 `config.py` 中配置：
- 学习率: 0.001
- 批次大小: 32
- 训练轮数: 50
- 图像大小: 224x224

## 模型评估

```bash
python -m src.evaluate
```

## 预测

```bash
python -m src.predict --image path/to/image.jpg
```

## 启动服务

### 开发模式

```bash
python src/app.py
```

### 生产模式

```bash
bash start.sh
```

或使用 Gunicorn：

```bash
gunicorn -c gunicorn.conf.py src.app:app
```

服务启动后访问: http://localhost:5000

## API 接口

### POST /predict

上传图像并返回分类结果

**请求:**
```
POST /predict
Content-Type: multipart/form-data

image: <file>
```

**响应:**
```json
{
    "label": "Sunny",
    "confidence": 95.23,
    "predictions": [
        {"label": "Sunny", "probability": 95.23},
        {"label": "Cloudy", "probability": 2.15},
        ...
    ]
}
```

### GET /health

健康检查接口

## MO 平台部署指南

### 1. 准备工作

确保项目结构完整，包含：
- `requirements.txt`
- `gunicorn.conf.py`
- `start.sh`

### 2. 配置文件

在 MO 平台配置：
- **启动命令**: `bash start.sh`
- **端口**: 5000
- **环境变量**: 可配置 CUDA_VISIBLE_DEVICES 等

### 3. 模型文件

训练好的模型会自动保存到 `models/best_model.pth`

## 技术栈

- **框架**: Flask 2.3+
- **模型**: MobileNetV3-Large (PyTorch)
- **部署**: Gunicorn
- **前端**: HTML5 + JavaScript

## 许可证

MIT License