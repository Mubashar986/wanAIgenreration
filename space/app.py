"""
WanVideoGenerator — Hugging Face Space (ZeroGPU Backend)

This Gradio app runs the Wan 2.2 TI2V-5B model on a free A100 GPU
provided by Hugging Face Spaces ZeroGPU. It serves as the GPU inference
backend for our WanVideoGenerator platform.

How it works:
1. The model is loaded once when the Space starts
2. When a request comes in, @spaces.GPU allocates an A100
3. The model generates a video from the input image + prompt
4. The video is returned as an MP4 file
5. The GPU is released when done

Our FastAPI backend calls this Space's API via `gradio_client`.
"""

import spaces
import gradio as gr
import torch
import numpy as np
import tempfile
import os
from PIL import Image

# ============================================================
# STYLE PRESETS — Pre-defined prompt templates for our platform
# ============================================================
STYLE_PRESETS = {
    "Cinematic": "A cinematic, dramatic shot with professional lighting, shallow depth of field, film grain, and smooth camera movement. 4K quality, photorealistic.",
    "Luxury": "An elegant, luxurious commercial shot with soft golden lighting, rich textures, and a sophisticated atmosphere. Premium quality, editorial style.",
    "Tech Product": "A sleek, modern tech product showcase with clean lighting, reflective surfaces, subtle rotation, and a minimalist dark background. Ultra high definition.",
    "Fashion": "A high-fashion editorial video with dramatic lighting, bold colors, confident movement, and magazine-quality aesthetics. Runway style.",
    "Beauty": "A soft, glowing beauty commercial with dewy lighting, gentle movement, close-up detail, and a warm pastel color palette. Skincare ad quality.",
    "Food & Beverage": "A mouth-watering food commercial with warm lighting, steam rising, rich colors, and appetizing close-up details. Restaurant ad quality.",
    "Custom": "",  # User provides their own prompt
}

# ============================================================
# MODEL LOADING — Runs once when the Space starts
# ============================================================
print("📦 Downloading and caching Wan 2.2 TI2V-5B model...")

from diffusers import WanImageToVideoPipeline
from diffusers.utils import export_to_video

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

# Load the pipeline (stays on CPU until @spaces.GPU is triggered)
pipe = WanImageToVideoPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16
)

# Enable memory optimizations
pipe.vae.enable_tiling()
pipe.vae.enable_slicing()

print("✅ Model cached and ready!")


# ============================================================
# GENERATION FUNCTION — Runs on A100 GPU via ZeroGPU
# ============================================================
@spaces.GPU(duration=300)  # Request GPU for up to 5 minutes
def generate_video(
    input_image: Image.Image,
    style: str,
    custom_prompt: str,
    num_frames: int = 33,
    num_steps: int = 30,
    guidance_scale: float = 3.5,
    seed: int = 42,
):
    """
    Generate a video from an input image using the Wan 2.2 model.

    Args:
        input_image: The source image (PIL Image)
        style: One of the style presets (Cinematic, Luxury, etc.)
        custom_prompt: Additional custom prompt text
        num_frames: Number of video frames (33 = ~2 seconds at 16fps)
        num_steps: Denoising steps (higher = better quality, slower)
        guidance_scale: How closely to follow the prompt (3-7 is good)
        seed: Random seed for reproducibility

    Returns:
        Path to the generated MP4 video file
    """
    if input_image is None:
        raise gr.Error("Please upload an image first!")

    # Build the final prompt from style preset + custom prompt
    style_prompt = STYLE_PRESETS.get(style, "")
    if custom_prompt and custom_prompt.strip():
        final_prompt = f"{style_prompt} {custom_prompt.strip()}"
    elif style_prompt:
        final_prompt = style_prompt
    else:
        raise gr.Error("Please select a style or enter a custom prompt!")

    # Negative prompt to avoid common quality issues
    negative_prompt = (
        "blurry, low quality, distorted, ugly, worst quality, "
        "low resolution, watermark, text overlay, static image, "
        "flickering, artifacts, deformed"
    )

    # Move model to GPU
    pipe.to("cuda")

    # Smart resize: maintain aspect ratio, fit within 480p area
    max_area = 480 * 832
    aspect_ratio = input_image.height / input_image.width
    mod_value = pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1]
    height = round(np.sqrt(max_area * aspect_ratio)) // mod_value * mod_value
    width = round(np.sqrt(max_area / aspect_ratio)) // mod_value * mod_value
    resized_image = input_image.resize((width, height))

    print(f"🎬 Generating video: {width}x{height}, {num_frames} frames, {num_steps} steps")
    print(f"📝 Prompt: {final_prompt[:100]}...")

    # Set the random seed for reproducibility
    generator = torch.Generator(device="cuda").manual_seed(seed)

    # Run inference
    output = pipe(
        image=resized_image,
        prompt=final_prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        guidance_scale=guidance_scale,
        num_inference_steps=num_steps,
        generator=generator,
    )

    video_frames = output.frames[0]

    # Save to a temporary file
    output_path = tempfile.mktemp(suffix=".mp4")
    export_to_video(video_frames, output_path, fps=16)

    print(f"✅ Video generated successfully: {output_path}")
    return output_path


# ============================================================
# GRADIO INTERFACE — Creates both the Web UI and the API
# ============================================================
with gr.Blocks(
    title="WanVideoGenerator — AI Video Generation",
    theme=gr.themes.Soft(primary_hue="violet"),
) as demo:

    gr.Markdown(
        """
        # 🎬 WanVideoGenerator
        ### Transform your images into stunning AI-generated videos
        Upload a product image, choose a style, and let Wan 2.2 create a premium commercial video.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            # Input controls
            input_image = gr.Image(
                label="Upload Product Image",
                type="pil",
                height=350,
            )
            style_dropdown = gr.Dropdown(
                label="Video Style",
                choices=list(STYLE_PRESETS.keys()),
                value="Cinematic",
            )
            custom_prompt = gr.Textbox(
                label="Custom Prompt (optional)",
                placeholder="Add extra details about the video you want...",
                lines=2,
            )

            with gr.Accordion("Advanced Settings", open=False):
                num_frames = gr.Slider(
                    label="Number of Frames",
                    minimum=17,
                    maximum=81,
                    value=33,
                    step=8,
                    info="More frames = longer video (17=1s, 33=2s, 49=3s, 81=5s)",
                )
                num_steps = gr.Slider(
                    label="Quality Steps",
                    minimum=15,
                    maximum=50,
                    value=30,
                    step=5,
                    info="More steps = higher quality but slower",
                )
                guidance_scale = gr.Slider(
                    label="Prompt Strength",
                    minimum=1.0,
                    maximum=10.0,
                    value=3.5,
                    step=0.5,
                    info="How strongly the video follows the prompt",
                )
                seed = gr.Number(
                    label="Seed",
                    value=42,
                    precision=0,
                    info="Same seed + same inputs = same output",
                )

            generate_btn = gr.Button(
                "🚀 Generate Video",
                variant="primary",
                size="lg",
            )

        with gr.Column(scale=1):
            # Output
            output_video = gr.Video(
                label="Generated Video",
                height=400,
            )

    # Connect the button to the generation function
    generate_btn.click(
        fn=generate_video,
        inputs=[
            input_image,
            style_dropdown,
            custom_prompt,
            num_frames,
            num_steps,
            guidance_scale,
            seed,
        ],
        outputs=output_video,
    )

# Launch the app (Gradio automatically creates the API too!)
demo.launch()
