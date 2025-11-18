# Q&A Session 1: Inference Modes Comparison

**Date:** 2025-11-18
**Topic:** Understanding the differences between Full, Tiny, and Tiny Long Video modes

---

## Question

What is the difference between these three inference modes in FlashVSR v1.1?
- `infer_flashvsr_v1.1_full.py`
- `infer_flashvsr_v1.1_tiny.py`
- `infer_flashvsr_v1.1_tiny_long_video.py`

---

## Answer

The three modes represent different trade-offs between **quality**, **memory usage**, and **video length support**. Here's a detailed breakdown:

### 1. **Full Mode** - Maximum Quality

**Pipeline:** `FlashVSRFullPipeline`

**Key Components:**
- Uses the complete **VAE (Variational Autoencoder)** model from `Wan2.1_VAE.pth`
- Loads diffusion model from `diffusion_pytorch_model_streaming_dmd.safetensors`
- Uses `Causal_LQ4x_Proj` for low-quality input projection
- VAE encoder is disabled (only decoder is used)

**Characteristics:**
- **Highest quality output** - Full VAE decoder preserves maximum detail
- **Highest VRAM usage** - Full VAE model must be loaded in memory
- **Slowest inference** - Full VAE computation is expensive
- **Tiling support** - Can enable tiling to reduce VRAM at cost of speed
- **Best for:** Short to medium videos where quality is paramount

**Code Reference:** `examples/WanVSR/infer_flashvsr_v1.1_full.py:167`

---

### 2. **Tiny Mode** - Balanced Performance

**Pipeline:** `FlashVSRTinyPipeline`

**Key Components:**
- **No VAE model loaded** - Replaced with lightweight TCDecoder
- Uses **TCDecoder** (Tiny Conditional Decoder) with multi-scale channels `[512, 256, 128, 128]`
- Loads only the diffusion model
- Uses `Causal_LQ4x_Proj` for low-quality input projection

**Characteristics:**
- **Good quality** - TCDecoder approximates VAE output efficiently
- **Medium VRAM usage** - Significantly lower than Full mode
- **Fastest inference** - Lightweight decoder speeds up processing
- **Best for:** Processing multiple shorter videos with good quality/speed balance

**Code Reference:** `examples/WanVSR/infer_flashvsr_v1.1_tiny.py:180`

---

### 3. **Tiny Long Video Mode** - Maximum Length Support

**Pipeline:** `FlashVSRTinyLongPipeline`

**Key Components:**
- Same as Tiny mode - uses **TCDecoder** instead of full VAE
- **CPU-based frame loading** - Frames loaded to CPU first, then transferred to GPU

**Characteristics:**
- **Lowest VRAM usage** - Frames stay on CPU to minimize GPU memory
- **Medium inference speed** - CPU-GPU transfer adds overhead vs Tiny
- **Slightly lower output quality** - Uses `quality=5` (vs `quality=6` in other modes)
- **Progress monitoring** - Shows frame loading progress for long videos
- **Best for:** Very long videos or memory-constrained environments

**Code Reference:** `examples/WanVSR/infer_flashvsr_v1.1_tiny_long_video.py:184`

---

## Quick Comparison Table

| Mode | Pipeline | Decoder | Frame Loading | VRAM | Quality | Speed | Max Video Length |
|------|----------|---------|---------------|------|---------|-------|------------------|
| **Full** | `FlashVSRFullPipeline` | Full VAE | GPU | High | Best | Slow | Short-Medium |
| **Tiny** | `FlashVSRTinyPipeline` | TCDecoder | GPU | Medium | Good | Fast | Short-Medium |
| **Tiny Long** | `FlashVSRTinyLongPipeline` | TCDecoder | CPU | Low | Good | Medium | Very Long |

---

## Key Technical Differences

### Decoder Architecture

**Full Mode:**
```python
# Uses complete VAE decoder
pipe.vae.model.encoder = None  # Encoder disabled
pipe.vae.model.conv1 = None
```

**Tiny & Tiny Long:**
```python
# Uses lightweight TCDecoder
multi_scale_channels = [512, 256, 128, 128]
pipe.TCDecoder = build_tcdecoder(
    new_channels=multi_scale_channels,
    new_latent_channels=16+768
)
```

### Memory Management Strategy

**Full & Tiny:**
```python
# Load frames directly to GPU
video_data, length = load_video(path, device='cuda')
```

**Tiny Long:**
```python
# Load frames to CPU first (saves VRAM)
video_data, length = load_video(path, device='cpu')
```

### Shared Inference Parameters

All three modes use identical core inference settings:
- `sparse_ratio=2.0` - Controls attention sparsity (1.5=faster, 2.0=more stable)
- `kv_ratio=3.0` - Key-value attention ratio
- `local_range=11` - Local attention range (9=sharper, 11=more stable)
- `color_fix=True` - Enable color correction
- `num_inference_steps=1` - Single-step diffusion inference
- `cfg_scale=1.0` - Classifier-free guidance scale

---

## Decision Guide

**Choose Full Mode when:**
- You need maximum output quality
- Processing relatively short videos
- You have sufficient VRAM (8GB+ recommended)
- Quality is more important than speed

**Choose Tiny Mode when:**
- You want fast processing with good quality
- Processing multiple videos in batch
- You have moderate VRAM (6GB+ recommended)
- You need a balance between speed and quality

**Choose Tiny Long Video Mode when:**
- Processing very long videos (minutes or longer)
- Working with limited VRAM (4GB+ might work)
- You encounter OOM (Out Of Memory) errors with other modes
- Video length is more important than absolute maximum quality

---

## Implementation Files

- Full Mode: `examples/WanVSR/infer_flashvsr_v1.1_full.py`
- Tiny Mode: `examples/WanVSR/infer_flashvsr_v1.1_tiny.py`
- Tiny Long Video: `examples/WanVSR/infer_flashvsr_v1.1_tiny_long_video.py`

---

## Related Components

- **TCDecoder Implementation:** `diffsynth/models/tcdecoder.py`
- **Pipeline Implementations:** `diffsynth/pipelines/flashvsr_full.py`, `diffsynth/pipelines/flashvsr_tiny.py`, `diffsynth/pipelines/flashvsr_tiny_long.py`
- **VAE Models:** Located in `diffsynth/models/`
