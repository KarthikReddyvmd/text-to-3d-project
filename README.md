
# 🎨 Text-to-3D AI Generator

Generate high-quality 3D models from text descriptions using Neural Radiance Fields (NeRF) and Stable Diffusion.

![Demo](assets/demo.gif)

## 🌟 Features

- **Text-to-3D Generation**: Create 3D objects from natural language descriptions
- **NeRF-based Representation**: High-quality implicit 3D modeling
- **Stable Diffusion Guidance**: Leverages powerful 2D diffusion models
- **360° Rotation Videos**: Automatic video generation of your models
- **Web Interface**: Easy-to-use Gradio interface
- **Customizable Parameters**: Control quality, speed, and style

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- NVIDIA GPU with 8GB+ VRAM (recommended)
- CUDA 11.8+

### Installation
```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/text-to-3d-ai.git
cd text-to-3d-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### Command Line Usage
```bash
# Basic generation
python train.py --prompt "a blue ceramic vase" --iterations 1000

# With custom parameters
python train.py \
    --prompt "a red sports car" \
    --negative "ugly, blurry, low quality" \
    --iterations 2000 \
    --size 128 \
    --output outputs/my_car \
    --guidance 100
```

### Web Interface
```bash
python app.py
```

Then open http://localhost:7860 in your browser.

## 📊 Results

### Example Generations

| Prompt | Result |
|--------|--------|
| "a blue ceramic vase" | ![vase](outputs/examples/vase.png) |
| "a red sports car" | ![car](outputs/examples/car.png) |
| "a wooden chair" | ![chair](outputs/examples/chair.png) |

### Training Progress

Training typically takes 5-15 minutes for 1000 iterations on a modern GPU.

![Training Progress](assets/training_progress.png)

## 🛠️ How It Works

### Architecture

1. **NeRF Model**: 8-layer MLP that represents 3D space implicitly
2. **Volume Rendering**: Differentiable rendering to generate 2D images
3. **Stable Diffusion**: Provides text-conditioned guidance via Score Distillation Sampling (SDS)
4. **Optimization Loop**: Iteratively refines NeRF to match text description

### Score Distillation Sampling (SDS)

The key innovation that enables text-to-3D generation:
Render 2D view from random angle
Add noise to rendered image
Use Stable Diffusion to predict the noise
Compute gradient that tells us how to improve 3D model
Update NeRF parameters


## 📁 Project Structure
text-to-3d-project/
├── src/
│   ├── models/
│   │   ├── nerf.py              # NeRF architecture
│   │   ├── stable_diffusion.py  # SD integration & SDS
│   │   └── text_encoder.py      # CLIP text encoder
│   ├── rendering/
│   │   └── renderer.py          # Volume rendering
│   └── utils/
│       ├── camera.py            # Camera pose generation
│       └── mesh_extraction.py   # Mesh export utilities
├── outputs/                      # Generated results
├── train.py                      # Main training script
├── app.py                        # Gradio web interface
├── requirements.txt
└── README.md

## ⚙️ Configuration

### Command Line Arguments

- `--prompt`: Text description of what to generate (required)
- `--negative`: Negative prompt (default: "ugly, blurry, low quality")
- `--iterations`: Number of training iterations (default: 1000)
- `--size`: Rendered image size (default: 64)
- `--output`: Output directory (default: "outputs")
- `--device`: Device to use (default: "cuda")
- `--lr`: Learning rate (default: 0.001)
- `--guidance`: Guidance scale for SDS (default: 100)

### Tips for Better Results

1. **Simple prompts work best**: "a red car" > "a futuristic cyberpunk sports car racing through neon city"
2. **Start with low iterations**: Test with 300-500 iterations, then scale up
3. **Use negative prompts**: Add "blurry, distorted, low quality" to negative
4. **Higher guidance scale**: Try 100-150 for stronger text adherence
5. **Batch generation**: Generate multiple views and pick the best

## 🎓 Technical Details

### Dependencies

- PyTorch 2.0+
- Diffusers (Hugging Face)
- Transformers
- Gradio
- trimesh, matplotlib, imageio

### Model Details

- **NeRF**: 8-layer MLP with 256 hidden dimensions
- **Positional Encoding**: 10 frequencies for position, 4 for direction
- **Stable Diffusion**: SD 2.1 base model
- **Rendering**: 64 samples per ray, volume rendering

### GPU Requirements

- **Minimum**: 6GB VRAM (will be slow, use size=64)
- **Recommended**: 12GB+ VRAM (size=128, faster iterations)
- **Optimal**: 24GB+ VRAM (size=256, high quality)

### Training Time

| Iterations | Quality | Time (RTX 3080) |
|------------|---------|-----------------|
| 500 | Low | ~5 min |
| 1000 | Medium | ~10 min |
| 2000 | High | ~20 min |
| 5000 | Very High | ~50 min |

## 🐛 Troubleshooting

### Out of Memory
```bash
# Reduce image size
python train.py --prompt "..." --size 64

# Or use CPU (slow)
python train.py --prompt "..." --device cpu
```

### Poor Quality Results

- Increase iterations: `--iterations 2000`
- Use better negative prompt
- Try different random seeds
- Increase guidance scale: `--guidance 150`

### Slow Training

- Use smaller image size: `--size 64`
- Reduce samples in renderer (edit `src/rendering/renderer.py`)
- Use Google Colab with T4/A100 GPU

## 🎯 Future Improvements

- [ ] Mesh extraction and export (.obj, .ply)
- [ ] Multi-view consistency loss
- [ ] Texture refinement stage
- [ ] Support for multiple objects
- [ ] Interactive editing
- [ ] Real-time preview during training
- [ ] Model fine-tuning options

## 📄 Citation

This project is based on DreamFusion:
```bibtex
@article{poole2022dreamfusion,
  title={DreamFusion: Text-to-3D using 2D Diffusion},
  author={Poole, Ben and Jain, Ajay and Barron, Jonathan T and Mildenhall, Ben},
  journal={arXiv preprint arXiv:2209.14988},
  year={2022}
}
```

## 🙏 Acknowledgments

- [DreamFusion](https://dreamfusion3d.github.io/) by Google Research
- [Stable Diffusion](https://github.com/Stability-AI/stablediffusion) by Stability AI
- [NeRF](https://www.matthewtancik.com/nerf) original paper
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)

## 📜 License

MIT License - see LICENSE file for details

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- Email: your.email@example.com

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## ⭐ Star History

If you find this project useful, please consider giving it a star!

---
=======
# text-to-3d-project
>>>>>>> bdbe07df72eca2f24d33bd6c8faea70d463d25e7
