import base64, io, logging, threading, gc
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ConfigDict
from PIL import Image
from engine import Engine, BlockedImage
from video_engine import VideoEngine

app=FastAPI(title='Frame AI private prototype', docs_url=None, redoc_url=None, openapi_url=None)
engine=Engine()
lock=threading.Lock()
MAX_BODY=12*1024*1024

class Generation(BaseModel):
    model_config=ConfigDict(extra='forbid', str_strip_whitespace=True)
    mode: Literal['text','reference']
    prompt: str=Field(min_length=1,max_length=2000)
    style: Literal['Cinematic','Dreamscape','Neon noir','Minimal']
    aspect_ratio: Literal['1:1','16:9','9:16','4:3']
    model: Literal['sd15']
    reference_image: str|None=Field(default=None,max_length=11_200_000)

@app.middleware('http')
async def private_guard(request: Request, call_next):
    if request.url.path in ('/generate','/generate-video'):
        # Same-origin only, no cross-origin API or public proxy.
        origin=request.headers.get('origin')
        if origin and origin != f'{request.url.scheme}://{request.url.netloc}':
            return JSONResponse({'detail':'Cross-origin access denied'},403)
        if request.headers.get('content-type','').split(';')[0].strip()!='application/json':
            return JSONResponse({'detail':'JSON required'},415)
        try: n=int(request.headers.get('content-length','-1'))
        except ValueError: n=-1
        if n<0 or n>MAX_BODY: return JSONResponse({'detail':'Invalid request size'},413)
        body=await request.body()
        if len(body)>MAX_BODY: return JSONResponse({'detail':'Request too large'},413)
    response=await call_next(request)
    response.headers['Cache-Control']='no-store'
    response.headers['X-Content-Type-Options']='nosniff'
    return response

@app.get('/')
def index(): return FileResponse(Path(__file__).with_name('index.html'))

@app.get('/health')
def health():
    try:
        import torch
        gpu=torch.cuda.is_available()
    except ImportError: gpu=False
    return {'service':'Frame AI','version':'0.3','gpu_available':gpu,'model_loaded':engine.pipe is not None}

def decode_reference(value):
    try:
        prefix, data=value.split(',',1)
        if prefix not in ('data:image/png;base64','data:image/jpeg;base64','data:image/webp;base64'): raise ValueError()
        raw=base64.b64decode(data,validate=True)
        if len(raw)>8*1024*1024: raise ValueError()
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('PNG','JPEG','WEBP') or im.width*im.height>16_000_000: raise ValueError()
            im.load()
            return im.copy()
    except Exception: raise HTTPException(400,'Invalid reference image (PNG/JPEG/WebP, max 8 MB and 16 MP)')

@app.post('/generate')
def generate(r: Generation):
    if (r.mode=='reference') != bool(r.reference_image):
        raise HTTPException(400,'Reference image must match selected mode')
    reference=decode_reference(r.reference_image) if r.reference_image else None
    if not lock.acquire(blocking=False): raise HTTPException(429,'GPU busy. Retry after current request finishes.')
    try:
        img,seed=engine.generate(r.prompt,r.style,r.aspect_ratio,reference)
        out=io.BytesIO(); img.save(out,format='PNG')
        return {'image_url':'data:image/png;base64,'+base64.b64encode(out.getvalue()).decode(),'seed':seed,'model':'sd15'}
    except BlockedImage: raise HTTPException(422,'Image blocked by safety checker')
    except Exception:
        logging.exception('Generation failed')
        raise HTTPException(503,'Generation unavailable. Check GPU, installed dependencies and model download on the server.')
    finally: lock.release()


class VideoGeneration(BaseModel):
    model_config=ConfigDict(extra='forbid',str_strip_whitespace=True)
    mode: Literal['text','reference']
    prompt: str=Field(min_length=1,max_length=2000)
    camera: Literal['Static','Dolly in','Orbit','Tracking shot','Pan left']
    duration: Literal[3,5]
    aspect_ratio: Literal['16:9','9:16','1:1']
    model: Literal['ltx-video']
    reference_image: str|None=Field(default=None,max_length=11_200_000)

@app.post('/generate-video')
def generate_video(r: VideoGeneration):
    if (r.mode=='reference') != bool(r.reference_image):
        raise HTTPException(400,'Reference image must match selected mode')
    reference=decode_reference(r.reference_image) if r.reference_image else None
    if not lock.acquire(blocking=False): raise HTTPException(429,'GPU busy')
    try:
        engine.pipe=None; engine.edit=None; gc.collect()
        try:
            import torch
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        except ImportError: pass
        data,seed=VideoEngine().generate(r.prompt,r.camera,r.duration,r.aspect_ratio,reference)
        return {'video_url':'data:video/mp4;base64,'+base64.b64encode(data).decode(),'seed':seed,'model':'ltx-video'}
    except BlockedImage: raise HTTPException(422,'Video blocked by safety checker')
    except Exception:
        logging.exception('Video generation failed')
        raise HTTPException(503,'Video unavailable. Check GPU, memory, dependencies and model weights.')
    finally: lock.release()
