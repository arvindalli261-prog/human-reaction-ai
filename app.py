import os
import shutil
from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional

from model_pipeline import predict_reaction

app = FastAPI(title="Human Reaction AI Engine")

# Setup templates and static directory
templates = Jinja2Templates(directory="templates")
os.makedirs("uploads", exist_ok=True)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/predict")
async def predict(
    text: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None)
):
    file_path = None
    if file and file.filename:
        file_path = f"uploads/{file.filename}"
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
    # Run the pipeline
    results = predict_reaction(text=text, media_path=file_path)
    
    # Clean up the file after prediction to save space
    if file_path and os.path.exists(file_path):
        os.remove(file_path)
        
    return results

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=True)
