"""Frame AI image inference. Loads weights only when requested."""
import base64, io, secrets
from PIL import Image, ImageOps

MODEL = 'stable-diffusion-v1-5/stable-diffusion-v1-5'
SIZES = {'1:1': (512,512), '16:9': (640,360), '9:16': (360,640), '4:3': (576,432)}
STYLES = {'Cinematic':'cinematic lighting, film still', 'Dreamscape':'dreamlike atmosphere, soft lighting', 'Neon noir':'neon lighting, moody atmosphere', 'Minimal':'minimal composition, clean shapes'}
Image.MAX_IMAGE_PIXELS = 16_000_000

class BlockedImage(Exception): pass

class Engine:
    def __init__(self):
        self.pipe = None
        self.edit = None
    def load(self):
        if self.pipe is not None: return
        import torch
        from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU unavailable. Use a GPU runtime for inference.')
        pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, use_safetensors=True)
        if pipe.safety_checker is None: raise RuntimeError('Safety checker unavailable')
        pipe.to('cuda')
        pipe.enable_attention_slicing()
        self.edit = StableDiffusionImg2ImgPipeline(**pipe.components)
        self.pipe = pipe
    def generate(self, prompt, style='Cinematic', aspect_ratio='1:1', reference=None, seed=None):
        import torch
        self.load()
        if seed is None: seed = secrets.randbelow(2**32)
        w,h = SIZES[aspect_ratio]
        # Diffusion model requires dimensions divisible by 8.
        args = dict(prompt=prompt+', '+STYLES[style], num_inference_steps=25,
                    guidance_scale=7.0, generator=torch.Generator(device='cuda').manual_seed(seed))
        if reference is None:
            output = self.pipe(**args, width=w, height=h)
        else:
            ref = ImageOps.fit(ImageOps.exif_transpose(reference).convert('RGB'), (w,h))
            output = self.edit(**args, image=ref, strength=0.65)
        if output.nsfw_content_detected is None or any(output.nsfw_content_detected):
            raise BlockedImage('Image blocked by safety checker.')
        return output.images[0], seed
