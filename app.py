import gradio as gr
import torch
import os
from pathlib import Path
from train import Text3DTrainer

def generate_3d(prompt, negative_prompt, iterations, image_size):
    """Generate 3D model from text"""
    try:
        # Create output directory
        safe_prompt = prompt.replace(' ', '_').replace('/', '_')[:50]
        output_dir = f"outputs/gradio_{safe_prompt}"
        
        # Create trainer
        trainer = Text3DTrainer(
            prompt=prompt,
            negative_prompt=negative_prompt,
            output_dir=output_dir,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            image_size=int(image_size),
            num_iterations=int(iterations),
            learning_rate=1e-3,
            guidance_scale=100
        )
        
        # Train
        trainer.train()
        
        # Return video and sample image
        video_path = Path(output_dir) / "rotation_video.mp4"
        
        # Find last preview image
        preview_files = sorted(Path(output_dir).glob("preview_*_rgb.png"))
        preview_path = preview_files[-1] if preview_files else None
        
        return str(video_path), str(preview_path) if preview_path else None
        
    except Exception as e:
        return None, str(e)

# Create interface
with gr.Blocks(title="Text-to-3D Generator") as demo:
    gr.Markdown("""
    # 🎨 Text-to-3D AI Generator
    Generate 3D models from text descriptions using Neural Radiance Fields and Stable Diffusion
    
    **Tips for best results:**
    - Use simple, clear descriptions (e.g., "a red sports car", "a wooden chair")
    - Start with 500-1000 iterations for testing
    - Avoid complex scenes with multiple objects
    - Be patient - generation takes 5-15 minutes depending on iterations
    """)
    
    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(
                label="Text Prompt",
                placeholder="a blue ceramic vase",
                lines=2
            )
            
            negative_input = gr.Textbox(
                label="Negative Prompt (what you DON'T want)",
                value="ugly, blurry, low quality, distorted",
                lines=2
            )
            
            iterations_slider = gr.Slider(
                minimum=100,
                maximum=2000,
                value=500,
                step=100,
                label="Training Iterations (more = better quality but slower)"
            )
            
            size_slider = gr.Slider(
                minimum=64,
                maximum=128,
                value=64,
                step=64,
                label="Image Size (larger = better quality but slower)"
            )
            
            generate_btn = gr.Button("Generate 3D Model", variant="primary")
        
        with gr.Column():
            video_output = gr.Video(label="360° Rotation Video")
            image_output = gr.Image(label="Preview Image")
            
            gr.Markdown("""
            ### Examples to try:
            - "a red sports car"
            - "a wooden chair"
            - "a blue ceramic cup"
            - "a golden crown"
            - "a green cactus in a pot"
            - "a silver robot head"
            """)
    
    generate_btn.click(
        fn=generate_3d,
        inputs=[prompt_input, negative_input, iterations_slider, size_slider],
        outputs=[video_output, image_output]
    )

if __name__ == "__main__":
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)