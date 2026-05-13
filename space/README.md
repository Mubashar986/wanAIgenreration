---
title: WanVideoGenerator
emoji: 🎬
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: true
license: apache-2.0
short_description: Transform images into stunning AI-generated videos
hardware: zero-a10g
---

# 🎬 WanVideoGenerator

Transform your product images into stunning AI-generated commercial videos using the **Wan 2.2 TI2V-5B** model.

## Features
- **6 Style Presets:** Cinematic, Luxury, Tech Product, Fashion, Beauty, Food & Beverage
- **Custom Prompts:** Add your own creative direction
- **Adjustable Settings:** Frame count, quality steps, prompt strength, and seed control
- **API Access:** Call this Space programmatically from any backend

## How to Use
1. Upload a product image
2. Choose a video style
3. Click "Generate Video"
4. Download your AI-generated commercial

## API Usage
```python
from gradio_client import Client

client = Client("YOUR_USERNAME/wan-video-generator")
result = client.predict(
    input_image="path/to/image.jpg",
    style="Cinematic",
    custom_prompt="extra details here",
    api_name="/generate_video"
)
print(result)  # Path to generated video
```

## Model
- **Wan 2.2 TI2V-5B** by [Wan-AI](https://huggingface.co/Wan-AI)
- Supports both Text-to-Video and Image-to-Video
- 720p resolution at 24fps
- Apache 2.0 License
