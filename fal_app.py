import os
import sys
import fal
import asyncio
import requests
import torch
import gc
import shutil
import tempfile
from pydantic import BaseModel, Field
from typing import Optional, List
from types import SimpleNamespace
from huggingface_hub import snapshot_download

# Ensure current directory is in python path
sys.path.append(os.getcwd())

from demo import LightX
from tools.depthcrafter.depth_infer import DepthCrafterDemo
from transformers import AutoProcessor, Blip2ForConditionalGeneration
from tools.utils import Warper

# Define helper to download files
def download_file(url, target_path):
    print(f"Downloading {url} to {target_path}")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    with open(target_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    return target_path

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
        "accelerate==1.7.0",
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
        "--extra-index-url",
        "https://download.pytorch.org/whl/cu124",
    ]

    async def setup(self):
        models_dir = "/data/models"
        os.makedirs(models_dir, exist_ok=True)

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
                print(f"Downloading {name} from {repo_id}")
                snapshot_download(repo_id=repo_id, local_dir=local_dir)
            else:
                print(f"{name} already exists at {local_dir}")
            self.local_paths[name] = local_dir

        # Initialize LightX with default opts to load pipeline
        opts = SimpleNamespace(
            recam_vd=True, # Load optional components initially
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

        print("Initializing LightX...")
        self.lightx = LightX(opts)
        # Store initial opts for reloading if needed
        self.init_opts = opts
        print("LightX initialized.")

    @fal.endpoint("/")
    async def generate(self, request: LightXRequest) -> LightXResponse:
        with tempfile.TemporaryDirectory() as temp_dir:
            # Prepare opts
            opts = SimpleNamespace(**request.model_dump())
            opts.save_dir = temp_dir
            opts.device = "cuda"
            opts.weight_dtype = torch.bfloat16

            # Map model paths
            opts.model_name = self.local_paths["cogvideox"]
            opts.transformer_path = self.local_paths["lightx"]
            opts.blip_path = self.local_paths["blip2"]
            opts.unet_path = self.local_paths["depthcrafter"]
            opts.pre_train_path = self.local_paths["svd"]
            opts.cpu_offload = "model"
            opts.sampler_name = "DDIM_Origin"
            opts.low_gpu_memory_mode = False

            # Helper to download files
            opts.video_path = os.path.join(temp_dir, "input_video.mp4")
            download_file(request.video_url, opts.video_path)

            if request.camera == 'traj':
                if not request.traj_txt_url:
                     raise ValueError("traj_txt_url is required when camera='traj'")
                opts.traj_txt = os.path.join(temp_dir, "traj.txt")
                download_file(request.traj_txt_url, opts.traj_txt)

            if request.relit_vd:
                if not request.relit_txt_url:
                     # Maybe optional if we have defaults? Code assumes it exists in infer
                     if request.relit_cond_img_url is None:
                         # If image is provided, txt might not be needed?
                         # infer code checks opts.relit_txt even if image provided?
                         # infer code:
                         # if opts.relit_cond_img is None: relit_params = parse_params(opts.relit_txt)
                         pass
                     else:
                         # if image provided, txt might be skipped in infer logic
                         pass

                if request.relit_txt_url:
                    opts.relit_txt = os.path.join(temp_dir, "relit.txt")
                    download_file(request.relit_txt_url, opts.relit_txt)
                else:
                    opts.relit_txt = None

                if request.relit_cond_img_url:
                    ext = os.path.splitext(request.relit_cond_img_url)[1] or ".png"
                    opts.relit_cond_img = os.path.join(temp_dir, f"relit_cond{ext}")
                    download_file(request.relit_cond_img_url, opts.relit_cond_img)
                else:
                    opts.relit_cond_img = None
            else:
                 opts.relit_txt = None
                 opts.relit_cond_img = None

            # Handle reloading of deleted components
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

            # Run inference
            print("Running inference...")
            self.lightx.infer(opts)
            print("Inference complete.")

            # Collect outputs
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
