"""Experimental private LTX video inference. GPU and model weights required."""
import gc, secrets, tempfile
from pathlib import Path
from PIL import ImageOps
from engine import MODEL, BlockedImage

VIDEO_MODEL='Lightricks/LTX-Video'
SIZES={'16:9':(512,288),'9:16':(288,512),'1:1':(384,384)}
FPS=8

class VideoEngine:
    def generate(self, prompt, camera, duration, aspect_ratio, reference=None):
        import torch
        import numpy as np
        from diffusers import LTXPipeline, LTXImageToVideoPipeline
        from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
        from transformers import CLIPImageProcessor
        from diffusers.utils import export_to_video
        if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required')
        # Keep the independent image safety checker on CPU; reject flagged frames.
        checker=StableDiffusionSafetyChecker.from_pretrained(MODEL,subfolder='safety_checker').eval()
        processor=CLIPImageProcessor.from_pretrained(MODEL,subfolder='feature_extractor')
        def check(images):
            for i in range(0,len(images),8):
                batch=[im.convert('RGB') for im in images[i:i+8]]
                pixels=processor(batch,return_tensors='pt').pixel_values
                with torch.inference_mode():
                    _,flags=checker(clip_input=pixels,images=[np.asarray(im).copy() for im in batch])
                if any(flags): raise BlockedImage('Video safety check failed')
        if reference is not None: check([reference])
        cls=LTXImageToVideoPipeline if reference is not None else LTXPipeline
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        pipe=None
        seed=secrets.randbelow(2**32)
        w,h=SIZES[aspect_ratio]
        try:
            pipe=cls.from_pretrained(VIDEO_MODEL,torch_dtype=dtype)
            pipe.enable_model_cpu_offload()
            pipe.vae.enable_tiling()
            args=dict(prompt=prompt+'. Camera: '+camera,negative_prompt='low quality, distorted, blurry',width=w,height=h,num_frames=duration*FPS+1,frame_rate=FPS,num_inference_steps=25,guidance_scale=3.0,generator=torch.Generator(device='cpu').manual_seed(seed),output_type='pil')
            if reference is not None: args['image']=ImageOps.fit(ImageOps.exif_transpose(reference).convert('RGB'),(w,h))
            frames=pipe(**args).frames[0][:duration*FPS]
            if len(frames)!=duration*FPS: raise RuntimeError('Unexpected frame count')
            check(frames)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'clip.mp4'
                export_to_video(frames,str(path),fps=FPS,macro_block_size=16)
                return path.read_bytes(),seed
        finally:
            del pipe
            gc.collect(); torch.cuda.empty_cache()
