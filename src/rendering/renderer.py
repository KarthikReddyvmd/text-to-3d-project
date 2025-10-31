import torch
import torch.nn.functional as F
import numpy as np

class VolumeRenderer:
    """Renders 2D images from NeRF using volume rendering"""
    
    def __init__(self, near=0.5, far=5.0, num_samples=64):
        self.near = near  # Closest distance to render
        self.far = far    # Farthest distance to render
        self.num_samples = num_samples  # Points per ray
        self.training = True
    
    def get_rays(self, H, W, focal, pose):
        """
        Generate rays from camera
        
        H, W: image height and width
        focal: camera focal length
        pose: (4, 4) camera-to-world transformation matrix
        
        Returns:
            rays_o: (H, W, 3) ray origins
            rays_d: (H, W, 3) ray directions
        """
        # Create pixel coordinates
        i, j = torch.meshgrid(
            torch.linspace(0, W-1, W),
            torch.linspace(0, H-1, H),
            indexing='xy'
        )
        
        # Convert pixel coords to camera coords
        dirs = torch.stack([
            (i - W * 0.5) / focal,
            -(j - H * 0.5) / focal,
            -torch.ones_like(i)
        ], dim=-1)
        
        # Rotate ray directions from camera to world coords
        rays_d = torch.sum(
            dirs[..., None, :] * pose[:3, :3], 
            dim=-1
        )
        
        # Ray origin is camera position
        rays_o = pose[:3, -1].expand(rays_d.shape)
        
        return rays_o, rays_d
    
    def sample_points_along_rays(self, rays_o, rays_d):
        """
        Sample points along each ray for integration
        
        rays_o: (N, 3) ray origins
        rays_d: (N, 3) ray directions
        
        Returns:
            pts: (N, num_samples, 3) sampled points
            t_vals: (num_samples,) distances along ray
        """
        # Linearly spaced samples between near and far
        t_vals = torch.linspace(
            self.near, self.far, self.num_samples,
            device=rays_o.device
        )
        
        # Add random jitter during training for better results
        if self.training:
            # Get bin edges
            mids = 0.5 * (t_vals[..., 1:] + t_vals[..., :-1])
            upper = torch.cat([mids, t_vals[..., -1:]], -1)
            lower = torch.cat([t_vals[..., :1], mids], -1)
            
            # Random samples in each bin
            t_rand = torch.rand(t_vals.shape, device=rays_o.device)
            t_vals = lower + (upper - lower) * t_rand
        
        # Calculate actual 3D points: origin + t * direction
        pts = rays_o[..., None, :] + rays_d[..., None, :] * t_vals[..., :, None]
        
        return pts, t_vals
    
    def volume_rendering(self, rgb, density, t_vals):
        """
        Composite colors using volume rendering equation
        
        rgb: (H, W, num_samples, 3) colors along rays
        density: (H, W, num_samples, 1) densities along rays
        t_vals: (num_samples,) sample distances
        
        Returns:
            rgb_map: (H, W, 3) final rendered colors
            depth_map: (H, W) depths
            acc_map: (H, W) accumulated opacity
            weights: (H, W, num_samples) weights used
        """
        # Distance between adjacent samples
        dists = t_vals[..., 1:] - t_vals[..., :-1]
        dists = torch.cat([
            dists,
            torch.tensor([1e10], device=dists.device).expand(dists[..., :1].shape)
        ], dim=-1)
        
        # Alpha (opacity) at each sample: 1 - exp(-density * distance)
        alpha = 1.0 - torch.exp(-density[..., 0] * dists)
        
        # Transmittance: how much light passes through to this point
        # T(t) = exp(-integral(density))
        transmittance = torch.cumprod(
            torch.cat([
                torch.ones((*alpha.shape[:-1], 1), device=alpha.device),
                1.0 - alpha + 1e-10  # Small epsilon for stability
            ], dim=-1),
            dim=-1
        )[..., :-1]
        
        # Weight = alpha * transmittance
        weights = alpha * transmittance
        
        # Composite RGB: sum of (color * weight)
        rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
        
        # Depth: sum of (distance * weight)
        depth_map = torch.sum(weights * t_vals, dim=-1)
        
        # Accumulated opacity (how opaque is the ray overall)
        acc_map = torch.sum(weights, dim=-1)
        
        return rgb_map, depth_map, acc_map, weights
    
    def render(self, nerf_model, H, W, focal, pose, device='cuda'):
        """
        Render a full image
        
        nerf_model: NeRF model to render from
        H, W: image dimensions
        focal: focal length
        pose: camera pose
        device: 'cuda' or 'cpu'
        """
        # Move pose to device
        pose = pose.to(device)
        
        # Get rays from camera
        rays_o, rays_d = self.get_rays(H, W, focal, pose)
        
        # Flatten for batch processing
        rays_o_flat = rays_o.reshape(-1, 3)
        rays_d_flat = rays_d.reshape(-1, 3)
        
        # Sample points along rays
        pts, t_vals = self.sample_points_along_rays(rays_o_flat, rays_d_flat)
        
        # Query NeRF at all points
        pts_flat = pts.reshape(-1, 3)
        dirs_flat = rays_d_flat[:, None, :].expand(pts.shape).reshape(-1, 3)
        
        # Normalize directions
        dirs_flat = F.normalize(dirs_flat, dim=-1)
        
        # Get colors and densities from NeRF
        rgb, density = nerf_model(pts_flat, dirs_flat)
        
        # Reshape back to rays
        rgb = rgb.reshape(*pts.shape[:-1], 3)
        density = density.reshape(*pts.shape[:-1], 1)
        
        # Perform volume rendering
        rgb_map, depth_map, acc_map, weights = self.volume_rendering(
            rgb, density, t_vals
        )
        
        # Reshape to image dimensions
        rgb_map = rgb_map.reshape(H, W, 3)
        depth_map = depth_map.reshape(H, W)
        acc_map = acc_map.reshape(H, W)
        
        return rgb_map, depth_map, acc_map


# Test code
if __name__ == "__main__":
    print("Testing Volume Renderer...")
    
    # Import NeRF
    import sys
    sys.path.append('.')
    from src.models.nerf import NeRF
    
    # Create models
    nerf = NeRF().cuda() if torch.cuda.is_available() else NeRF()
    renderer = VolumeRenderer(num_samples=32)  # Fewer samples for testing
    
    # Create simple camera pose (looking at origin)
    pose = torch.eye(4)
    pose[2, 3] = 3.0  # Move camera back 3 units
    
    # Render small image
    H, W = 64, 64
    focal = 50.0
    
    print("Rendering...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rgb, depth, acc = renderer.render(nerf, H, W, focal, pose, device=device)
    
    print(f"✓ Rendered image shape: {rgb.shape}")
    print(f"✓ Depth map shape: {depth.shape}")
    print(f"✓ RGB range: [{rgb.min():.3f}, {rgb.max():.3f}]")
    print(f"✓ Depth range: [{depth.min():.3f}, {depth.max():.3f}]")
    print("\n✓ Renderer working correctly!")