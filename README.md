# Frame AI v0.4

A mobile-responsive creative studio prototype with image and experimental video generation integration. No paid API required by the code. GPU access and model downloads are separate requirements.

## Free website preview (GitHub Pages)
Expected website URL (after successful Pages deployment): https://tnaveenrohini.github.io/frame-ai/

Go to Settings → Pages → Deploy from a branch → main / (root) → Save. The website URL will appear in Pages when deployment succeeds. Static hosting runs the offline image demo and request export; it **cannot execute Python or AI models**. Do not publish private images, API keys or generated outputs to the repository.

## Private GPU engine
Install a compatible CUDA-enabled PyTorch build, then:
```sh
python -m pip install -r requirements.txt
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 and choose Settings → Detect local engine → Save settings. Image Studio uses Stable Diffusion 1.5. Video Studio uses LTX-Video for text or reference image, 3 or 5 seconds, silent MP4 at 8 fps. Camera selections are prompt hints, not exact camera trajectories. Video endpoint is same-origin only. This server is a private prototype, not authenticated production hosting; never expose it publicly. The image model is released from memory before video inference.

## Mobile GPU testing
Upload `frame-ai-colab.ipynb` (image) or `frame-ai-video-colab.ipynb` (video) to Google Colab. Choose a GPU runtime when available and run cells in order. These notebooks run independently; they do not host a website or an API. Free GPU quota, RAM, VRAM and runtime duration may prevent inference. No guarantee of free video generation.

## Models and testing
- Stable Diffusion 1.5: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
- LTX-Video: https://huggingface.co/Lightricks/LTX-Video
- Review model licenses and use restrictions before distribution or commercial use. The video safety check applies the SD image checker to input and generated frames; it is not comprehensive moderation.
- `python -m pytest -q test_server.py`: 12 API tests, using mocked inference. Python and JavaScript syntax checks passed. Real GPU inference and public deployment have not been tested.

## Run in Colab
- [Image notebook](https://colab.research.google.com/github/Tnaveenrohini/frame-ai/blob/main/frame-ai-colab.ipynb)
- [Video notebook](https://colab.research.google.com/github/Tnaveenrohini/frame-ai/blob/main/frame-ai-video-colab.ipynb)

## v0.4 Online AI
Image Studio and Video Studio now offer opt-in embeds of the official FLUX.1 Schnell and LTX-2.5 Hugging Face Spaces, with direct provider and Colab fallback links. These are third-party tools, not a dedicated Frame AI server. Login, quota, uptime, provider policies and generation limits apply. Prompts and uploaded images entered into these tools are sent to the provider; generated outputs are not automatically imported. No paid API or billing is configured. The original v0.3 private Python backend remains experimental and has not been GPU-tested. The embeds have not been tested end to end.
