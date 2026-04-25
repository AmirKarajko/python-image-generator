# Python Image Generator
Generates images locally using the AI models in this code. These models are free, but not for commercial use.

## Setup
* Install older Python 3.10 version: https://www.python.org/downloads/release/python-31011/

* Install PyTorch: https://pytorch.org/
```
python -m pip update
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

python -m pip install diffusers transformers accelerate safetensors xformers

python -m pip install gradio
```

## Requirements
* GPU: 6GB+ VRAM
* RAM: 8GB+
* HDD: 6 GB

## Model Location
After installation, the model is downloaded to the path: "C:\Users\User\\.cache\huggingface\hub"
