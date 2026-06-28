from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
import io

from app.model import predict, generate_gradcam_overlay

app = FastAPI(title="Casting Defect Detection API")


@app.get("/")
def root():
    return {"status": "ok", "message": "Casting defect detection API is running."}


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    """Accept a casting image, return the defect verdict + probabilities."""
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    result = predict(image)
    return JSONResponse(content=result)


@app.post("/gradcam")
async def gradcam_endpoint(file: UploadFile = File(...)):
    """Accept a casting image, return a Grad-CAM heatmap overlay PNG."""
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    png_bytes = generate_gradcam_overlay(image)
    return StreamingResponse(io.BytesIO(png_bytes), media_type="image/png")