# Gemma 4 Vision OS Demo

This repo contains a highly visual, dynamic camera demo tailored perfectly to test the brand-new Gemma 4 vision models natively on an Apple Silicon (M4) chip. 

By default, the backend is powered by Apple's `mlx-vlm` API ensuring optimal speed using unified memory framework (`mlx-metal`). The UI features dynamic bounding-boxes that render over a live WebRTC camera feed.

## Prerequisites
- macOS running Apple Silicon (M1/M2/M3/M4)
- Python 3.10+
- Node.js 18+

## Quick Start

### 1. Start the MLX API Backend
```bash
cd backend
source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8001
```
*Note: Upon the first inference query, the smallest model (E2B) will automatically download if it is the default. You can change this to 31B from the UI dropdown.*

### 2. Start the Frontend
```bash
cd frontend
npm install
npm run dev
```

Browse to `http://localhost:5173/`, accept the camera permissions, and begin interacting with Gemma 4 Vision!
