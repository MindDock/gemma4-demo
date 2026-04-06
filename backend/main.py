import os
import io
import base64
import gc
from PIL import Image
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Gemma 4 M4 Vision API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

AVAILABLE_MODELS = [
    "mlx-community/gemma-4-E2B-it-4bit",
    "mlx-community/gemma-4-E4B-it-4bit",
    "mlx-community/gemma-4-26B-A4B-it-4bit",
    "mlx-community/gemma-4-31B-it-4bit"
]

current_model_id = None
model = None
processor = None
config = None

def load_ai_model(model_name: str):
    global current_model_id, model, processor, config
    if current_model_id == model_name and model is not None:
        return
    
    print(f"Loading model {model_name}...")
    if model is not None:
        del model
        del processor
        gc.collect()
        
    current_model_id = model_name
    from mlx_vlm import load
    model, processor = load(model_name)
    import mlx_vlm.utils as utils
    config = utils.load_config(model_name)
    print("Model loaded successfully")

class InferenceRequest(BaseModel):
    image_base64: str
    prompt: str
    max_tokens: int = 100

@app.get("/api/models")
def get_models():
    return {
        "models": AVAILABLE_MODELS,
        "current_model": current_model_id
    }

@app.post("/api/set_model")
def set_model(model_id: str = Body(..., embed=True)):
    if model_id not in AVAILABLE_MODELS:
        raise HTTPException(status_code=400, detail="Model not supported")
    try:
        load_ai_model(model_id)
        return {"status": "success", "current_model": current_model_id}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/inference")
def run_inference(request: InferenceRequest):
    global model, processor, config
    if model is None:
        try:
            load_ai_model(AVAILABLE_MODELS[0])
        except Exception as e:
            raise HTTPException(status_code=500, detail="Failed to load model on startup: " + str(e))
            
    try:
        from mlx_vlm import generate
        
        # Determine image
        if "," in request.image_base64:
            base64_data = request.image_base64.split(",")[1]
        else:
            base64_data = request.image_base64
            
        image_data = base64.b64decode(base64_data)
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        tmp_path = "tmp_image.jpg"
        image.save(tmp_path)
        
        # mlx_vlm.generate syntax:
        # generate(model, processor, prompt, image_processor=None, image=[image_path], verbose=False)
        # Note: image can be a list of paths handling multiple images.
        # Gemma 4 expects chat templates, so we attempt to format intelligently
        try:
            formatted_prompt = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": request.prompt}]}],
                tokenize=False, add_generation_prompt=True
            )
        except Exception:
            formatted_prompt = request.prompt
            
        result = generate(model, processor, formatted_prompt, image=[tmp_path], verbose=False, max_tokens=request.max_tokens)
        
        # MLX may return complex generation structures -> enforce python string
        result_text = str(result)
        
        return {"response": result_text}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
