import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

class StableDiffusionGuidance:
    """
    Uses Stable Diffusion to guide 3D generation
    This is the KEY to text-to-3D!
    """
    
    def __init__(self, device='cuda', fp16=True, model_key="stabilityai/stable-diffusion-2-1-base"):
        self.device = device
    
        # FORCE float32 if using CPU
        if device == 'cpu':
            self.fp16 = False
            print("⚠️ CPU detected - using float32 (will be slower)")
        else:
            self.fp16 = fp16
    
        print(f"Loading Stable Diffusion from {model_key}...")
        print("This will download ~5GB of models (one-time only)")
    
        # Load the full pipeline
        dtype = torch.float32 if device == 'cpu' else (torch.float16 if self.fp16 else torch.float32)
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_key,
            torch_dtype=dtype,
            safety_checker=None  # Disable for speed
        )
        self.pipe.to(device)
        
        # Use DDIM scheduler for better quality
        self.pipe.scheduler = DDIMScheduler.from_config(
            self.pipe.scheduler.config
        )
        
        # Extract individual components
        self.vae = self.pipe.vae
        self.unet = self.pipe.unet
        self.tokenizer = self.pipe.tokenizer
        self.text_encoder = self.pipe.text_encoder
        
        # Set everything to eval mode (no training these)
        self.vae.eval()
        self.unet.eval()
        self.text_encoder.eval()
        
        # Disable gradients for memory efficiency
        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        
        print("✓ Stable Diffusion loaded successfully!")
    
    @torch.no_grad()
    def get_text_embeddings(self, prompt, negative_prompt=""):
        """
        Convert text to embeddings that guide generation
        
        Args:
            prompt: what you want to generate (e.g., "a red car")
            negative_prompt: what you DON'T want (e.g., "blurry, bad")
        
        Returns:
            text_embeddings: (2, 77, 1024) - [negative, positive]
        """
        # Tokenize positive prompt
        text_input = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt"
        )
        
        # Encode to embeddings
        text_embeddings = self.text_encoder(
            text_input.input_ids.to(self.device)
        )[0]
        
        # Tokenize negative prompt
        uncond_input = self.tokenizer(
            negative_prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt"
        )
        
        # Encode negative
        uncond_embeddings = self.text_encoder(
            uncond_input.input_ids.to(self.device)
        )[0]
        
        # Concatenate for classifier-free guidance
        # [0] = negative, [1] = positive
        text_embeddings = torch.cat([uncond_embeddings, text_embeddings])
        
        return text_embeddings
    
    def encode_images(self, images):
        """
        Encode images to latent space
    
        Args:
            images: (B, 3, H, W) in range [-1, 1]
    
        Returns:
            latents: (B, 4, H/8, W/8)
        """
        # Encode - KEEP GRADIENTS!
        latents = self.vae.encode(images).latent_dist.sample()
    
        # Scale (VAE uses this scaling factor)
        latents = latents * self.vae.config.scaling_factor

        return latents

    def decode_latents(self, latents):
        """
        Decode latents back to images
        
        Args:
            latents: (B, 4, H/8, W/8)
        
        Returns:
            images: (B, 3, H, W) in range [-1, 1]
        """
        # Unscale
        latents = latents / self.vae.config.scaling_factor
        
        # Decode
        images = self.vae.decode(latents).sample
        
        return images
    
    def compute_sds_loss(
    self, 
    rendered_images, 
    text_embeddings, 
    guidance_scale=100,
    grad_scale=1.0
):
        """
        Score Distillation Sampling - THE MAGIC HAPPENS HERE!
    
        This is how we use 2D diffusion to guide 3D generation.
    
        Args:
        rendered_images: (B, 3, H, W) in range [0, 1] or [-1, 1]
        text_embeddings: (2, 77, 1024) from get_text_embeddings
        guidance_scale: higher = stronger text guidance
        grad_scale: scale the gradient
    
        Returns:
        loss: scalar loss for backprop
        """
        # Ensure images are in range [-1, 1]
        if rendered_images.min() >= 0:
            rendered_images = rendered_images * 2 - 1
    
        # Make sure input requires grad
        if not rendered_images.requires_grad:
            rendered_images = rendered_images.clone().requires_grad_(True)
    
            # Encode to latent space (need gradients here!)
        latents = self.encode_images(rendered_images)
    
        # Sample random timestep (which noise level to use)
        timesteps = torch.randint(
            50,  # min timestep (less noisy)
            950,  # max timestep (more noisy)
            (latents.shape[0],),
            device=self.device,
            dtype=torch.long
        )
    
        # Add noise to latents
        noise = torch.randn_like(latents)
        noisy_latents = self.pipe.scheduler.add_noise(latents, noise, timesteps)
    
        # Predict the noise with U-Net
        latent_model_input = torch.cat([noisy_latents] * 2)
        timestep_model_input = torch.cat([timesteps] * 2)
    
        with torch.no_grad():
            noise_pred = self.unet(
                latent_model_input,
                timestep_model_input,
                encoder_hidden_states=text_embeddings
            ).sample
    
        # Split predictions: [negative, positive]
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
    
        # Classifier-free guidance
        noise_pred = noise_pred_uncond + guidance_scale * (
            noise_pred_text - noise_pred_uncond
        )
    
        # Compute gradient direction
        grad = (noise_pred - noise).detach()  # Detach the gradient direction
    
        # Weight by timestep
        w = (1 - self.pipe.scheduler.alphas_cumprod[timesteps])
        w = w.view(-1, 1, 1, 1)
    
        grad = w * grad * grad_scale
    
        # SDS loss: we want latents to move in the direction of grad
        # This is the key trick - we use stop gradient on target
        loss = 0.5 * F.mse_loss(latents, (latents - grad).detach(), reduction='sum')
    
        return loss


# Test code
if __name__ == "__main__":
    print("Testing Stable Diffusion integration...")
    print("This will download models on first run (~5GB)")
    
    # Check if CUDA available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    if device == 'cpu':
        print("\nWARNING: Running on CPU will be VERY slow!")
        print("Consider using Google Colab with GPU for better performance")
    
    # Initialize
    sd = StableDiffusionGuidance(device=device, fp16=(device=='cuda'))
    
    # Test text encoding
    print("\n1. Testing text encoding...")
    prompt = "a red sports car"
    embeddings = sd.get_text_embeddings(prompt)
    print(f"   ✓ Text embeddings shape: {embeddings.shape}")
    
    # Test with dummy image
    print("\n2. Testing SDS loss computation...")
    dummy_image = torch.rand(1, 3, 512, 512).to(device)
    if device == 'cuda' and sd.fp16:
        dummy_image = dummy_image.half()
    
    loss = sd.compute_sds_loss(dummy_image, embeddings, guidance_scale=100)
    print(f"   ✓ SDS loss: {loss.item():.4f}")
    
    print("\n✓ Stable Diffusion integration working correctly!")
    print("\nYou're ready to train text-to-3D models! 🚀")