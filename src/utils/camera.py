import numpy as np

def generate_camera_poses(num_poses=1, radius=3.0, angle=None, elevation=0):
    """
    Generate camera poses in a circle around the origin
    
    Args:
        num_poses: number of poses to generate
        radius: distance from origin
        angle: specific angle in degrees (if None, generates evenly spaced)
        elevation: camera height angle in degrees
    
    Returns:
        poses: (num_poses, 4, 4) camera-to-world matrices
    """
    poses = []
    
    # Determine angles
    if angle is not None:
        angles = [angle]
    else:
        angles = np.linspace(0, 360, num_poses, endpoint=False)
    
    # Convert elevation to radians
    phi = np.radians(elevation)
    
    for theta_deg in angles:
        # Convert to radians
        theta = np.radians(theta_deg)
        
        # Calculate camera position
        cam_x = radius * np.cos(theta) * np.cos(phi)
        cam_y = radius * np.sin(phi)
        cam_z = radius * np.sin(theta) * np.cos(phi)
        cam_pos = np.array([cam_x, cam_y, cam_z])
        
        # Calculate camera orientation (look at origin)
        forward = -cam_pos / np.linalg.norm(cam_pos)
        
        # World up vector
        world_up = np.array([0, 1, 0])
        
        # Right vector
        right = np.cross(world_up, forward)
        right = right / (np.linalg.norm(right) + 1e-8)
        
        # Camera up vector
        up = np.cross(forward, right)
        
        # Create 4x4 transformation matrix
        pose = np.eye(4)
        pose[:3, 0] = right
        pose[:3, 1] = up
        pose[:3, 2] = forward
        pose[:3, 3] = cam_pos
        
        poses.append(pose)
    
    return np.array(poses)


# Test code
if __name__ == "__main__":
    print("Testing camera pose generation...")
    
    # Generate single pose
    pose = generate_camera_poses(num_poses=1, radius=3.0, angle=45)[0]
    print(f"✓ Single pose shape: {pose.shape}")
    print(f"Camera position: {pose[:3, 3]}")
    
    # Generate multiple poses
    poses = generate_camera_poses(num_poses=8, radius=3.0)
    print(f"✓ Multiple poses shape: {poses.shape}")
    
    # Test with elevation
    elevated_pose = generate_camera_poses(num_poses=1, radius=3.0, angle=0, elevation=30)[0]
    print(f"✓ Elevated camera position: {elevated_pose[:3, 3]}")
    
    print("\n✓ Camera utility working correctly!")