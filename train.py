import torch
import torch.optim as optim
import numpy as np
from pathlib import Path
import imageio
from tqdm import tqdm
import argparse

# Import our components
from src.models.nerf import NeRF
from src.models.stable_diffusion import StableDiffusionGuidance
from src.rendering.renderer import VolumeRenderer
from src.utils.camera import generate_camera_poses


class Text3DTrainer:
    """
    Main trainer for Text-to-3D generation
    This brings everything together!
    """
    
    def __init__(
        self,
        prompt,
        negative_prompt="ugly, blurry, low quality",
        output_dir="outputs",
        device="cuda",
        image_size=64,
        num_iterations=1000,
        learning_rate=1e-3,
        guidance_scale=100
    ):
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.device = device
        self.image_size = image_size
        self.num_iterations = num_iterations
        self.guidance_scale = guidance_scale
        
        print("=" * 60)
        print(f"Text-to-3D Generation")
        print("=" * 60)
        print(f"Prompt: '{prompt}'")
        print(f"Output: {output_dir}")
        print(f"Device: {device}")
        print(f"Image size: {image_size}x{image_size}")
        print(f"Iterations: {num_iterations}")
        print("=" * 60)
        
        # Initialize NeRF
        print("\n[1/3] Initializing NeRF...")
        self.nerf = NeRF().to(device)
        print(f"      ✓ NeRF has {sum(p.numel() for p in self.nerf.parameters()):,} parameters")
        
        # Initialize Stable Diffusion
        print("\n[2/3] Loading Stable Diffusion...")
        self.sd = StableDiffusionGuidance(device=device)
        self.text_embeddings = self.sd.get_text_embeddings(
            prompt, 
            negative_prompt
        )
        print(f"      ✓ Text embeddings ready")
        
        # Initialize renderer
        print("\n[3/3] Setting up renderer...")
        self.renderer = VolumeRenderer(num_samples=64)
        self.focal = image_size / 2
        print(f"      ✓ Renderer ready")
        
        # Optimizer
        self.optimizer = optim.Adam(self.nerf.parameters(), lr=learning_rate)
        
        print("\n✓ All systems ready! Starting training...\n")
    
    def train_step(self, iteration):
        """Single training iteration"""
        
        # Generate random camera pose
        angle = np.random.uniform(0, 360)
        elevation = np.random.uniform(-30, 30)
        pose = generate_camera_poses(
            num_poses=1, 
            radius=3.0, 
            angle=angle, 
            elevation=elevation
        )[0]
        pose = torch.from_numpy(pose).float()
        
        # Render image from NeRF
        self.nerf.train()
        rgb, depth, acc = self.renderer.render(
            self.nerf,
            self.image_size,
            self.image_size,
            self.focal,
            pose,
            device=self.device
        )
        
        # Prepare for Stable Diffusion
        # RGB is (H, W, 3), need (1, 3, H, W)
        rgb = rgb.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        
        # IMPORTANT: Ensure rgb requires gradients
        if not rgb.requires_grad:
            rgb = rgb.clone().requires_grad_(True)
        
        # Compute SDS loss
        loss = self.sd.compute_sds_loss(
            rgb,
            self.text_embeddings,
            guidance_scale=self.guidance_scale
        )
        
        # Check if loss has gradient
        if not loss.requires_grad:
            print("⚠️ Warning: Loss does not require grad, skipping backward")
            return 0.0, rgb.detach(), depth.detach()
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Clip gradients to prevent explosion
        torch.nn.utils.clip_grad_norm_(self.nerf.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        return loss.item(), rgb.detach(), depth.detach()
    
    def train(self):
        """Main training loop"""
        
        losses = []
        pbar = tqdm(range(self.num_iterations), desc="Training")
        
        for iteration in pbar:
            # Train step
            loss, rgb, depth = self.train_step(iteration)
            losses.append(loss)
            
            # Update progress bar
            avg_loss = np.mean(losses[-100:]) if len(losses) > 100 else np.mean(losses)
            pbar.set_postfix({'loss': f'{loss:.4f}', 'avg_loss': f'{avg_loss:.4f}'})
            
            # Save preview every 100 iterations
            if (iteration + 1) % 100 == 0:
                self.save_preview(iteration + 1, rgb, depth)
            
            # Save checkpoint every 250 iterations
            if (iteration + 1) % 250 == 0:
                self.save_checkpoint(iteration + 1)
        
        # Final save
        print("\n✓ Training complete!")
        self.save_checkpoint(self.num_iterations)
        
        # Render final video
        print("\nRendering 360° video...")
        self.render_video()
        
        print(f"\n✓ All outputs saved to: {self.output_dir}")
        print(f"  - Preview images: preview_*.png")
        print(f"  - Checkpoints: checkpoint_*.pth")
        print(f"  - Video: rotation_video.mp4")
    
    def save_preview(self, iteration, rgb, depth):
        """Save preview image"""
        # RGB to numpy
        rgb_np = rgb[0].permute(1, 2, 0).cpu().numpy()
        rgb_np = np.clip(rgb_np * 255, 0, 255).astype(np.uint8)
        
        # Depth to numpy
        depth_np = depth.cpu().numpy()
        depth_np = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)
        depth_np = (depth_np * 255).astype(np.uint8)
        
        # Save
        preview_path = self.output_dir / f"preview_{iteration:05d}_rgb.png"
        depth_path = self.output_dir / f"preview_{iteration:05d}_depth.png"
        
        imageio.imwrite(preview_path, rgb_np)
        imageio.imwrite(depth_path, depth_np)
    
    def save_checkpoint(self, iteration):
        """Save model checkpoint"""
        checkpoint = {
            'iteration': iteration,
            'model_state_dict': self.nerf.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'prompt': self.prompt,
        }
        
        checkpoint_path = self.output_dir / f"checkpoint_{iteration:05d}.pth"
        torch.save(checkpoint, checkpoint_path)
    
    def render_video(self, num_frames=120, fps=30):
        """Render 360-degree rotation video"""
        self.nerf.eval()
        self.renderer.training = False
        
        frames = []
        
        for i in tqdm(range(num_frames), desc="Rendering video"):
            angle = (i / num_frames) * 360
            pose = generate_camera_poses(
                num_poses=1,
                radius=3.0,
                angle=angle,
                elevation=0
            )[0]
            pose = torch.from_numpy(pose).float()
            
            with torch.no_grad():
                rgb, _, _ = self.renderer.render(
                    self.nerf,
                    self.image_size * 2,  # Render at higher res for video
                    self.image_size * 2,
                    self.focal * 2,
                    pose,
                    device=self.device
                )
            
            # Convert to uint8
            rgb_np = rgb.cpu().numpy()
            rgb_np = np.clip(rgb_np * 255, 0, 255).astype(np.uint8)
            frames.append(rgb_np)
        
        # Save video
        video_path = self.output_dir / "rotation_video.mp4"
        imageio.mimsave(str(video_path), frames, fps=fps, quality=8)
        print(f"✓ Video saved to: {video_path}")


def main():
    parser = argparse.ArgumentParser(description='Text-to-3D Generation')
    parser.add_argument('--prompt', type=str, required=True, help='Text prompt')
    parser.add_argument('--negative', type=str, default='ugly, blurry, low quality', help='Negative prompt')
    parser.add_argument('--output', type=str, default='outputs', help='Output directory')
    parser.add_argument('--iterations', type=int, default=1000, help='Number of iterations')
    parser.add_argument('--size', type=int, default=64, help='Image size')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda or cpu)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--guidance', type=float, default=100, help='Guidance scale')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = Text3DTrainer(
        prompt=args.prompt,
        negative_prompt=args.negative,
        output_dir=args.output,
        device=args.device,
        image_size=args.size,
        num_iterations=args.iterations,
        learning_rate=args.lr,
        guidance_scale=args.guidance
    )
    
    # Train!
    trainer.train()


if __name__ == "__main__":
    main()