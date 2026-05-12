from fastapi import FastAPI

app = FastAPI(
    title="WanVideoGenerator API",
    description="Backend API for the AI Image-to-Video Commercial Generation Platform",
    version="1.0.0",
)

@app.get("/")
def read_root():
    return {"message": "Welcome to the WanVideoGenerator API"}

@app.get("/health")
def health_check():
    return {"status": "ok"}
