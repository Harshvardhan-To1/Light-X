import os
import sys
import fal
import shutil
import tempfile
import asyncio
from pydantic import BaseModel, Field
from typing import Optional, List
from types import SimpleNamespace

class LightXRequest(BaseModel):
    video_url: str = Field(description="URL of the input video")
    prompt: Optional[str] = Field(None, description="Prompt for video generation")
    negative_prompt: str = Field(
        "The video is not of a high quality, it has a low resolution. Watermark present in each frame. The background is solid. Strange body and strange trajectory. Distortion.",
        description="Negative prompt"
    )
    refine_prompt: str = Field(
        ". The video is of high quality, and the view is very clear. High quality, masterpiece, best quality, highres, ultra-detailed, fantastic.",
        description="Refine prompt appended to caption"
    )
    seed: int = Field(43, description="Random seed")
    video_length: int = Field(49, description="Length of video frames")
    fps: int = Field(10, description="FPS for saved video")
    stride: int = Field(1, description="Sampling stride")
    radius_scale: float = Field(1.0, description="Scale factor for spherical radius")
    camera: str = Field("traj", description="'traj' or 'target'")
    mode: str = Field("gradual", description="'gradual', 'bullet', 'direct', 'dolly-zoom'")
    mask: bool = Field(False, description="Clean the pcd if true")
    traj_txt_url: Optional[str] = Field(None, description="URL for trajectory txt file (required for camera='traj')")
    relit_txt_url: Optional[str] = Field(None, description="URL for relighting parameters txt file")
    target_pose: Optional[List[float]] = Field(None, description="Target camera pose <theta phi r x y> (required for camera='target')")
    near: float = Field(0.0001, description="Near clipping plane")
    far: float = Field(10000.0, description="Far clipping plane")
    anchor_idx: int = Field(0, description="Anchor frame index")
    diffusion_guidance_scale: float = Field(6.0, description="Guidance scale")
    diffusion_inference_steps: int = Field(50, description="Inference steps")
    depth_inference_steps: int = Field(5, description="Depth inference steps")
    depth_guidance_scale: float = Field(1.0, description="Depth guidance scale")
    window_size: int = Field(110, description="Window size")
    overlap: int = Field(25, description="Overlap size")
    max_res: int = Field(1024, description="Max resolution")
    relit_vd: bool = Field(False, description="Enable video relighting")
    recam_vd: bool = Field(False, description="Enable video re-camera")
    relit_cond_type: str = Field("ic", description="'ic', 'ref', 'hdr', 'bg'")
    relit_cond_img_url: Optional[str] = Field(None, description="URL for condition image")
    ref_id: int = Field(0, description="Frame index to use as reference")

class LightXResponse(BaseModel):
    video: fal.toolkit.File = Field(description="Generated video")
    input_video: Optional[fal.toolkit.File] = Field(None, description="Processed input video")
    viz_video: Optional[fal.toolkit.File] = Field(None, description="Visualization video")

class LightXApp(fal.App):
    machine_type = "GPU-H100"
    requirements = [
        "accelerate>=0.26.0",
        "albumentations",
        "beautifulsoup4",
        "datasets",
        "decord",
        "diffusers==0.32.0",
        "einops",
        "flash-attn@https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
        "ftfy",
        "func_timeout",
        "gradio",
        "huggingface_hub",
        "imageio[ffmpeg,pyav]",
        "librosa",
        "mmgp",
        "moviepy",
        "numpy",
        "omegaconf",
        "onnxruntime",
        "openai",
        "opencv-python-headless",
        "retinaface-pytorch",
        "safetensors",
        "scikit-image",
        "sentencepiece",
        "soundfile",
        "tensorboard",
        "tensorflow",
        "timm",
        "tomesd",
        "torch==2.6.0+cu124",
        "torchvision==0.21.0+cu124",
        "torchdiffeq",
        "torchsde",
        "transformers>=4.46.2",
        "pydantic",
        "aiohttp",
        "--extra-index-url",
        "https://download.pytorch.org/whl/cu124",
    ]

    async def setup(self):
        import torch
        from huggingface_hub import snapshot_download

        # Ensure current directory is in python path
        cwd = os.getcwd()
        if cwd not in sys.path:
            sys.path.append(cwd)

        models_dir = "/data/models"
        os.makedirs(models_dir, exist_ok=True)

        # --- Handle IC-Light Paths for Persistence ---
        iclight_dir = os.path.join(models_dir, "iclight")
        os.makedirs(iclight_dir, exist_ok=True)

        iclight_tool_dir = os.path.join(cwd, "tools", "iclight")

        # Symlink tools/iclight/da/checkpoints -> /data/models/iclight/da_checkpoints
        da_ckpt_target = os.path.join(iclight_dir, "da_checkpoints")
        os.makedirs(da_ckpt_target, exist_ok=True)
        da_ckpt_link = os.path.join(iclight_tool_dir, "da", "checkpoints")

        os.makedirs(os.path.dirname(da_ckpt_link), exist_ok=True)

        if os.path.exists(da_ckpt_link):
            if os.path.islink(da_ckpt_link):
                os.unlink(da_ckpt_link)
            elif os.path.isdir(da_ckpt_link):
                shutil.rmtree(da_ckpt_link)
        os.symlink(da_ckpt_target, da_ckpt_link)

        # Symlink tools/iclight/checkpoints -> /data/models/iclight/checkpoints
        ckpt_target = os.path.join(iclight_dir, "checkpoints")
        os.makedirs(ckpt_target, exist_ok=True)
        ckpt_link = os.path.join(iclight_tool_dir, "checkpoints")

        os.makedirs(os.path.dirname(ckpt_link), exist_ok=True)

        if os.path.exists(ckpt_link):
            if os.path.islink(ckpt_link):
                os.unlink(ckpt_link)
            elif os.path.isdir(ckpt_link):
                shutil.rmtree(ckpt_link)
        os.symlink(ckpt_target, ckpt_link)

        # --- Import demo to trigger IC-Light load ---
        print("Importing demo to load IC-Light models...")
        from demo import LightX

        # --- Download HF Models ---
        self.model_paths = {
            "cogvideox": "alibaba-pai/CogVideoX-Fun-V1.1-5b-InP",
            "lightx": "tqliu/Light-X",
            "blip2": "Salesforce/blip2-opt-2.7b",
            "depthcrafter": "tencent/DepthCrafter",
            "svd": "stabilityai/stable-video-diffusion-img2vid-xt"
        }

        self.local_paths = {}
        for name, repo_id in self.model_paths.items():
            local_dir = os.path.join(models_dir, name)
            if not os.path.exists(local_dir):
                print(f"Downloading {name}...")
                snapshot_download(repo_id=repo_id, local_dir=local_dir)
            self.local_paths[name] = local_dir

        # --- Initialize LightX ---
        print("Initializing LightX...")
        opts = SimpleNamespace(
            recam_vd=True,
            device="cuda",
            unet_path=self.local_paths["depthcrafter"],
            pre_train_path=self.local_paths["svd"],
            cpu_offload="model",
            blip_path=self.local_paths["blip2"],
            transformer_path=self.local_paths["lightx"],
            model_name=self.local_paths["cogvideox"],
            weight_dtype=torch.bfloat16,
            sampler_name="DDIM_Origin",
            low_gpu_memory_mode=False
        )

        # This will load pipeline, captioner (BLIP2), Warper, and DepthCrafter
        self.lightx = LightX(opts)

        # Explicit verification to be sure
        if not hasattr(self.lightx, 'depth_estimater'):
            print("Explicitly loading DepthCrafter...")
            from tools.depthcrafter.depth_infer import DepthCrafterDemo
            self.lightx.depth_estimater = DepthCrafterDemo(
                unet_path=opts.unet_path,
                pre_train_path=opts.pre_train_path,
                cpu_offload=opts.cpu_offload,
                device=opts.device,
            )

        print("Setup complete.")

    @fal.endpoint("/")
    async def generate(self, request: LightXRequest) -> LightXResponse:
        import torch
        import aiohttp
        from transformers import AutoProcessor, Blip2ForConditionalGeneration
        from tools.depthcrafter.depth_infer import DepthCrafterDemo
        from tools.utils import Warper

        async def download_file(url, target_path):
            print(f"Downloading {url} to {target_path}")
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    response.raise_for_status()
                    with open(target_path, 'wb') as f:
                        async for chunk in response.content.iter_chunked(8192):
                            f.write(chunk)
            return target_path

        with tempfile.TemporaryDirectory() as temp_dir:
            opts = SimpleNamespace(**request.model_dump())
            opts.save_dir = temp_dir
            opts.device = "cuda"
            opts.weight_dtype = torch.bfloat16

            opts.model_name = self.local_paths["cogvideox"]
            opts.transformer_path = self.local_paths["lightx"]
            opts.blip_path = self.local_paths["blip2"]
            opts.unet_path = self.local_paths["depthcrafter"]
            opts.pre_train_path = self.local_paths["svd"]
            opts.cpu_offload = "model"
            opts.sampler_name = "DDIM_Origin"
            opts.low_gpu_memory_mode = False

            opts.video_path = os.path.join(temp_dir, "input_video.mp4")
            await download_file(request.video_url, opts.video_path)

            if request.camera == 'traj':
                if not request.traj_txt_url:
                     raise ValueError("traj_txt_url is required when camera='traj'")
                opts.traj_txt = os.path.join(temp_dir, "traj.txt")
                await download_file(request.traj_txt_url, opts.traj_txt)

            if request.relit_vd:
                if request.relit_txt_url:
                    opts.relit_txt = os.path.join(temp_dir, "relit.txt")
                    await download_file(request.relit_txt_url, opts.relit_txt)
                else:
                    opts.relit_txt = None

                if request.relit_cond_img_url:
                    ext = os.path.splitext(request.relit_cond_img_url)[1] or ".png"
                    opts.relit_cond_img = os.path.join(temp_dir, f"relit_cond{ext}")
                    await download_file(request.relit_cond_img_url, opts.relit_cond_img)
                else:
                    opts.relit_cond_img = None
            else:
                 opts.relit_txt = None
                 opts.relit_cond_img = None

            # Reload if needed (due to deletions in previous runs)
            if opts.recam_vd and not hasattr(self.lightx, 'depth_estimater'):
                print("Reloading depth estimator...")
                self.lightx.depth_estimater = DepthCrafterDemo(
                    unet_path=opts.unet_path,
                    pre_train_path=opts.pre_train_path,
                    cpu_offload=opts.cpu_offload,
                    device=opts.device,
                )

            if not hasattr(self.lightx, 'funwarp'):
                 self.lightx.funwarp = Warper(device=opts.device)

            if not hasattr(self.lightx, 'captioner'):
                print("Reloading captioner...")
                self.lightx.caption_processor = AutoProcessor.from_pretrained(opts.blip_path)
                self.lightx.captioner = Blip2ForConditionalGeneration.from_pretrained(
                    opts.blip_path, torch_dtype=torch.float16
                ).to(opts.device)

            await asyncio.to_thread(self.lightx.infer, opts)

            output_path = os.path.join(temp_dir, "gen.mp4")
            if not os.path.exists(output_path):
                raise Exception("Generation failed: gen.mp4 not found")

            response = LightXResponse(
                video=fal.toolkit.File.from_path(output_path),
            )

            input_path = os.path.join(temp_dir, "input.mp4")
            if os.path.exists(input_path):
                 response.input_video = fal.toolkit.File.from_path(input_path)

            viz_path = os.path.join(temp_dir, "viz.mp4")
            if os.path.exists(viz_path):
                 response.viz_video = fal.toolkit.File.from_path(viz_path)

            return response
