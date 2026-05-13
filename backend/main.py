"""
WanVideoGenerator — FastAPI Backend

This is the main API server that:
1. Accepts image uploads + prompts from the Next.js frontend
2. Creates a generation job and queues it
3. Calls the Hugging Face Space (ZeroGPU) to generate the video
4. Returns the video URL to the frontend

Architecture:
  Frontend (Next.js) → This Backend (FastAPI) → HF Space (Gradio + A100 GPU)
"""

import os
import uuid
import time
import shutil
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Optional
from enum import Enum

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# APP CONFIGURATION
# ============================================================
app = FastAPI(
    title="WanVideoGenerator API",
    description="Backend API for the AI Image-to-Video Commercial Generation Platform",
    version="2.0.0",
)

# Allow CORS for the Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",     # Next.js dev server
        "http://127.0.0.1:3000",
        os.getenv("FRONTEND_URL", ""),
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directory to store uploaded images and generated videos
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Serve generated videos as static files
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# HF Space URL (set this in your .env file)
HF_SPACE_URL = os.getenv("HF_SPACE_URL", "Mubashar986/wan-video-generator")


# ============================================================
# DATA MODELS
# ============================================================
class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class VideoStyle(str, Enum):
    CINEMATIC = "Cinematic"
    LUXURY = "Luxury"
    TECH = "Tech Product"
    FASHION = "Fashion"
    BEAUTY = "Beauty"
    FOOD = "Food & Beverage"
    CUSTOM = "Custom"


class JobResponse(BaseModel):
    job_id: str
    status: JobStatus
    message: str
    created_at: str
    video_url: Optional[str] = None
    error: Optional[str] = None
    processing_time: Optional[float] = None


# In-memory job store (replace with Redis/PostgreSQL in production)
jobs: dict[str, dict] = {}


# ============================================================
# API ENDPOINTS
# ============================================================
@app.get("/")
def read_root():
    """Root endpoint with API info."""
    return {
        "name": "WanVideoGenerator API",
        "version": "2.0.0",
        "status": "running",
        "docs": "/docs",
        "endpoints": {
            "generate": "POST /api/generate",
            "status": "GET /api/status/{job_id}",
            "styles": "GET /api/styles",
            "health": "GET /health",
        },
    }


@app.get("/health")
def health_check():
    """Health check for monitoring."""
    return {
        "status": "ok",
        "hf_space": HF_SPACE_URL,
        "active_jobs": len([j for j in jobs.values() if j["status"] == JobStatus.PROCESSING]),
        "total_jobs": len(jobs),
    }


@app.get("/api/styles")
def get_styles():
    """Return available video style presets."""
    return {
        "styles": [
            {
                "id": "Cinematic",
                "name": "Cinematic",
                "description": "Dramatic lighting, film grain, smooth camera movement",
                "icon": "🎬",
            },
            {
                "id": "Luxury",
                "name": "Luxury",
                "description": "Golden lighting, rich textures, sophisticated atmosphere",
                "icon": "✨",
            },
            {
                "id": "Tech Product",
                "name": "Tech Product",
                "description": "Clean lighting, reflective surfaces, minimalist dark background",
                "icon": "💻",
            },
            {
                "id": "Fashion",
                "name": "Fashion",
                "description": "Bold colors, dramatic lighting, editorial magazine quality",
                "icon": "👗",
            },
            {
                "id": "Beauty",
                "name": "Beauty",
                "description": "Soft glowing light, gentle movement, warm pastel palette",
                "icon": "💄",
            },
            {
                "id": "Food & Beverage",
                "name": "Food & Beverage",
                "description": "Warm lighting, steam, rich colors, appetizing close-ups",
                "icon": "🍽️",
            },
            {
                "id": "Custom",
                "name": "Custom",
                "description": "Write your own prompt from scratch",
                "icon": "✏️",
            },
        ]
    }


@app.post("/api/generate", response_model=JobResponse)
async def generate_video(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(..., description="Product image to animate"),
    style: VideoStyle = Form(VideoStyle.CINEMATIC, description="Video style preset"),
    prompt: str = Form("", description="Custom prompt (optional)"),
    num_frames: int = Form(33, description="Number of frames (17-81)"),
    num_steps: int = Form(30, description="Quality steps (15-50)"),
    guidance_scale: float = Form(3.5, description="Prompt strength (1-10)"),
    seed: int = Form(42, description="Random seed"),
):
    """
    Submit a video generation job.
    
    Returns immediately with a job_id. Use GET /api/status/{job_id} to poll for completion.
    """
    # Validate file type
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, WebP)")

    # Create a unique job ID
    job_id = str(uuid.uuid4())
    timestamp = datetime.utcnow().isoformat()

    # Save the uploaded image
    file_ext = Path(image.filename or "upload.jpg").suffix or ".jpg"
    image_path = UPLOAD_DIR / f"{job_id}{file_ext}"
    with open(image_path, "wb") as f:
        shutil.copyfileobj(image.file, f)

    # Create job record
    jobs[job_id] = {
        "job_id": job_id,
        "status": JobStatus.QUEUED,
        "message": "Job queued, waiting for GPU...",
        "created_at": timestamp,
        "image_path": str(image_path),
        "style": style.value,
        "prompt": prompt,
        "num_frames": num_frames,
        "num_steps": num_steps,
        "guidance_scale": guidance_scale,
        "seed": seed,
        "video_url": None,
        "error": None,
        "processing_time": None,
    }

    # Queue the generation in the background
    background_tasks.add_task(
        process_generation_job, job_id
    )

    return JobResponse(
        job_id=job_id,
        status=JobStatus.QUEUED,
        message="Job queued! Use GET /api/status/{job_id} to check progress.",
        created_at=timestamp,
    )


@app.get("/api/status/{job_id}", response_model=JobResponse)
async def get_job_status(job_id: str):
    """
    Check the status of a video generation job.
    
    Poll this endpoint every few seconds from the frontend.
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = jobs[job_id]
    return JobResponse(
        job_id=job["job_id"],
        status=job["status"],
        message=job["message"],
        created_at=job["created_at"],
        video_url=job.get("video_url"),
        error=job.get("error"),
        processing_time=job.get("processing_time"),
    )


@app.get("/api/video/{job_id}")
async def get_video(job_id: str):
    """Download the generated video file."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = jobs[job_id]
    if job["status"] != JobStatus.COMPLETED:
        raise HTTPException(status_code=400, detail="Video not ready yet")

    video_path = OUTPUT_DIR / f"{job_id}.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found")

    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        filename=f"wanvideo_{job_id[:8]}.mp4",
    )


# ============================================================
# BACKGROUND PROCESSING
# ============================================================
async def process_generation_job(job_id: str):
    """
    Background task that calls the HF Space to generate the video.
    This runs asynchronously so the API can return immediately.
    """
    job = jobs[job_id]
    job["status"] = JobStatus.PROCESSING
    job["message"] = "Connecting to GPU and generating video..."

    start_time = time.time()

    try:
        # Import gradio_client (lazy import to avoid startup cost)
        from gradio_client import Client, handle_file

        # Connect to our HF Space
        client = Client(HF_SPACE_URL)

        # Call the generate_video function on the Space
        result = client.predict(
            input_image=handle_file(job["image_path"]),
            style=job["style"],
            custom_prompt=job["prompt"],
            num_frames=job["num_frames"],
            num_steps=job["num_steps"],
            guidance_scale=job["guidance_scale"],
            seed=job["seed"],
            api_name="/generate_video",
        )

        # The result is a path to the generated video on the HF server
        # Download it and save locally
        if result and os.path.exists(result):
            output_path = OUTPUT_DIR / f"{job_id}.mp4"
            shutil.copy2(result, output_path)
            job["video_url"] = f"/outputs/{job_id}.mp4"
        else:
            # result might be a URL or temp path from gradio_client
            output_path = OUTPUT_DIR / f"{job_id}.mp4"
            shutil.copy2(str(result), str(output_path))
            job["video_url"] = f"/outputs/{job_id}.mp4"

        processing_time = time.time() - start_time
        job["status"] = JobStatus.COMPLETED
        job["message"] = f"Video generated successfully in {processing_time:.1f} seconds!"
        job["processing_time"] = processing_time

    except Exception as e:
        job["status"] = JobStatus.FAILED
        job["error"] = str(e)
        job["message"] = f"Generation failed: {str(e)}"
        job["processing_time"] = time.time() - start_time


# ============================================================
# STARTUP
# ============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
