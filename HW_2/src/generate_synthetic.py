import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from diffusers import UniPCMultistepScheduler
from PIL import Image
import numpy as np
import argparse
import os
from tqdm import tqdm


def setup_pipeline(device='cuda'):
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-canny",
        torch_dtype=torch.float16
    )
    
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None
    )
    
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    
    return pipe


def generate_images(pipe, prompt, num_images, control_image=None, output_dir='data/synthetic'):
    os.makedirs(output_dir, exist_ok=True)
    
    results = []
    
    for i in tqdm(range(num_images), desc=f'Generating {prompt}'):
        if control_image is not None:
            image = pipe(
                prompt,
                control_image,
                num_inference_steps=20
            ).images[0]
        else:
            image = pipe(prompt, num_inference_steps=20).images[0]
        
        output_path = os.path.join(output_dir, f'{prompt.replace(" ", "_")}_{i}.png')
        image.save(output_path)
        results.append(output_path)
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt', required=True, type=str, help='Text prompt for generation')
    parser.add_argument('--num_images', default=10, type=int, help='Number of images to generate')
    parser.add_argument('--control_image', default=None, type=str, help='Path to control image')
    parser.add_argument('--output_dir', default='data/synthetic', type=str)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)
    args = parser.parse_args()
    
    device = torch.device(args.device)
    pipe = setup_pipeline(device)
    
    control_img = None
    if args.control_image:
        control_img = Image.open(args.control_image).convert('RGB')
    
    results = generate_images(
        pipe,
        args.prompt,
        args.num_images,
        control_img,
        args.output_dir
    )
    
    print(f'Generated {len(results)} images to {args.output_dir}')


if __name__ == '__main__':
    main()

