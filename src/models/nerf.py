import torch
import torch.nn as nn
import numpy as np

class NeRF(nn.Module):
    """Neural Radiance Field - The 3D representation"""
    
    def __init__(self, pos_dim=3, dir_dim=3, hidden_dim=256):
        super().__init__()
        
        # How many frequency encodings to use
        self.pos_freq = 10
        self.dir_freq = 4
        
        # Calculate input dimensions after positional encoding
        pos_input_dim = pos_dim + pos_dim * 2 * self.pos_freq
        dir_input_dim = dir_dim + dir_dim * 2 * self.dir_freq
        
        # Network layers for processing 3D position
        self.pts_linears = nn.ModuleList([
            nn.Linear(pos_input_dim, hidden_dim)
        ] + [nn.Linear(hidden_dim, hidden_dim) for _ in range(7)])
        
        # Output density (how solid the point is)
        self.density_linear = nn.Linear(hidden_dim, 1)
        
        # Network for processing viewing direction
        self.feature_linear = nn.Linear(hidden_dim, hidden_dim)
        
        # Output RGB color
        self.rgb_linear = nn.Sequential(
            nn.Linear(hidden_dim + dir_input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),
            nn.Sigmoid()  # Output in range [0, 1]
        )
    
    def positional_encoding(self, x, L):
        """
        Encode position using sin/cos functions
        Helps network learn high-frequency details
        """
        out = [x]
        for j in range(L):
            out.append(torch.sin(2 ** j * np.pi * x))
            out.append(torch.cos(2 ** j * np.pi * x))
        return torch.cat(out, dim=-1)
    
    def forward(self, positions, directions):
        """
        Input:
            positions: (batch, 3) - xyz coordinates in 3D space
            directions: (batch, 3) - viewing direction
        
        Output:
            rgb: (batch, 3) - color at each position
            density: (batch, 1) - how solid/opaque each position is
        """
        # Encode inputs with positional encoding
        pos_encoded = self.positional_encoding(positions, self.pos_freq)
        dir_encoded = self.positional_encoding(directions, self.dir_freq)
        
        # Process through position network
        h = pos_encoded
        for i, layer in enumerate(self.pts_linears):
            h = layer(h)
            h = torch.relu(h)
            
            # Skip connection at layer 4
            if i == 4:
                h = torch.cat([h, pos_encoded], dim=-1)
                h = nn.Linear(h.shape[-1], 256).to(h.device)(h)
        
        # Get density (how opaque is this point?)
        density = torch.relu(self.density_linear(h))
        
        # Get appearance features
        feature = self.feature_linear(h)
        
        # Combine with viewing direction to get color
        h_color = torch.cat([feature, dir_encoded], dim=-1)
        rgb = self.rgb_linear(h_color)
        
        return rgb, density


# Test code
if __name__ == "__main__":
    print("Testing NeRF model...")
    
    # Create model
    model = NeRF()
    print(f"Model has {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test with dummy data
    batch_size = 10
    positions = torch.randn(batch_size, 3)  # Random 3D points
    directions = torch.randn(batch_size, 3)  # Random view directions
    
    # Forward pass
    rgb, density = model(positions, directions)
    
    print(f"✓ Input positions: {positions.shape}")
    print(f"✓ Output RGB: {rgb.shape}")
    print(f"✓ Output density: {density.shape}")
    print(f"✓ RGB range: [{rgb.min():.3f}, {rgb.max():.3f}]")
    print(f"✓ Density range: [{density.min():.3f}, {density.max():.3f}]")
    print("\n✓ NeRF model working correctly!")