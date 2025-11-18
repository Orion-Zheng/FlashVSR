# Q&A Session 3: Inference Code Walkthrough

**Date:** 2025-11-18
**Topic:** Understanding what the inference code does and how to interpret the output

---

## Question

What does each part of the inference code do? How do I understand the output when running FlashVSR?

---

## Answer: Complete Inference Pipeline Breakdown

The inference script follows a **4-stage pipeline**: Model Initialization → Input Preparation → Diffusion Inference → Output Saving

Let's walk through each stage and map it to the output you see.

---

## Stage 1: Model Initialization

### Code: `init_pipeline()` (lines 174-194)

```python
def init_pipeline():
    # Load model manager
    mm = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    mm.load_models([
        "./FlashVSR-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors",
    ])

    # Create pipeline
    pipe = FlashVSRTinyPipeline.from_model_manager(mm, device="cuda")

    # Load LQ projection layer
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(...)
    pipe.denoising_model().LQ_proj_in.load_state_dict(...)

    # Load TCDecoder
    pipe.TCDecoder = build_tcdecoder(...)
    pipe.TCDecoder.load_state_dict(...)

    # Initialize cross-attention KV cache
    pipe.init_cross_kv()

    return pipe
```

### Output Explained:

```
Using wan_video_dit from ./FlashVSR-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors.
```
**Meaning:** Successfully loaded the diffusion transformer (DiT) model from the safetensors file.

```
No wan_video_vae models available.
```
**Meaning:** No full VAE model loaded (expected in Tiny mode - uses TCDecoder instead).

```
<All keys matched successfully>
```
**Meaning:** All weights from `LQ_proj_in.ckpt` and `TCDecoder.ckpt` loaded correctly (no missing or unexpected parameters).

---

## Stage 2: Input Preparation

### Code: `prepare_input_tensor()` (lines 87-172)

This function performs **5 critical operations**:

#### Operation 1: **Read Video Metadata**

```python
# Read first frame to get dimensions
first = Image.fromarray(rdr.get_data(0)).convert('RGB')
w0, h0 = first.size

# Count total frames
total = count_frames(rdr)

# Get FPS
fps_val = meta.get('fps', 30)
```

### Output Explained:

```
[example0.mp4] Original Resolution: 384x384 | Original Frames: 85 | FPS: 30
```
**Breakdown:**
- **Original Resolution: 384x384** - Input video dimensions (width × height)
- **Original Frames: 85** - Number of frames in the input video
- **FPS: 30** - Frames per second (used for output video)

---

#### Operation 2: **Compute Target Dimensions**

```python
def compute_scaled_and_target_dims(w0, h0, scale=4.0, multiple=128):
    # Compute scaled dimensions (4x upscale)
    sW = int(round(w0 * scale))  # 384 * 4 = 1536
    sH = int(round(h0 * scale))  # 384 * 4 = 1536

    # Round to nearest multiple of 128 (required by model architecture)
    tW = (sW // 128) * 128  # 1536 // 128 * 128 = 1536
    tH = (sH // 128) * 128  # 1536 // 128 * 128 = 1536

    return sW, sH, tW, tH
```

### Output Explained:

```
[example0.mp4] Scaled (x4.00): 1536x1536 -> Target (128-multiple): 1536x1536
```
**Breakdown:**
- **Scaled (x4.00): 1536x1536** - After 4× super-resolution, dimensions would be 1536×1536
- **Target (128-multiple): 1536x1536** - Final dimensions after rounding to nearest 128 multiple
  - **Why 128?** The model's architecture (with 8×8 patches and downsampling) requires dimensions divisible by 128

**Example where rounding occurs:**
```
Input: 400x300
Scaled (x4.00): 1600x1200
Target (128-multiple): 1536x1152  # Rounded down to nearest 128
```

---

#### Operation 3: **Frame Padding**

```python
def largest_8n1_leq(n):
    # Find largest number of form (8n+1) less than or equal to n
    return ((n - 1) // 8) * 8 + 1

# Pad video with last frame repeated 4 times
idx = list(range(total)) + [total-1] * 4  # [0,1,2,...,84,84,84,84,84]
F = largest_8n1_leq(len(idx))  # len=89 -> F=89 (8*11+1=89)
```

**Why padding?** FlashVSR uses **streaming processing with 8-frame chunks**. The model requires:
- Total frames in format: `8n + 1` (e.g., 9, 17, 25, 33, ..., 89, 97)
- Padding ensures the last chunk is complete

### Output Explained:

```
[example0.mp4] Target Frames (8n-3): 85
```
**Breakdown:**
- **Target Frames: 85** - Number of output frames (original frame count)
- **(8n-3)** - Formula showing the relationship to internal processing
  - Input: 85 frames + 4 padding = 89 frames total
  - 89 = 8×11 + 1 (satisfies the 8n+1 requirement)
  - Output: 89 - 4 = 85 frames (removes padding)

**Mathematical explanation:**
```
Original frames:     85
Padded frames:       85 + 4 = 89
Streaming format:    89 = 8n + 1, where n = 11
Output frames:       89 - 4 = 85 (8n-3 = 8*11-3 = 85)
```

---

#### Operation 4: **Bicubic Upscaling and Center Crop**

```python
def upscale_then_center_crop(img, scale, tW, tH):
    w0, h0 = img.size
    sW = int(round(w0 * scale))
    sH = int(round(h0 * scale))

    # Bicubic upscale to 4x
    up = img.resize((sW, sH), Image.BICUBIC)

    # Center crop to target dimensions (handles rounding)
    l = (sW - tW) // 2
    t = (sH - tH) // 2
    return up.crop((l, t, l + tW, t + tH))
```

**Why upscale then crop?**
- Input video provides **low-quality reference** at target resolution
- Bicubic upscaling creates initial 4× version
- Model **refines** this bicubic result to add realistic details
- Center crop handles cases where scaling doesn't align with 128-multiple

---

#### Operation 5: **Convert to Tensor**

```python
def pil_to_tensor_neg1_1(img, dtype=torch.bfloat16, device='cuda'):
    # Convert PIL image to tensor
    t = torch.from_numpy(np.asarray(img, np.uint8))

    # Normalize from [0, 255] to [-1, 1]
    t = t.permute(2,0,1) / 255.0 * 2.0 - 1.0

    return t.to(dtype)
```

**Result:** Tensor of shape `(1, 3, F, H, W)` where:
- 1 = batch size
- 3 = RGB channels
- F = number of frames (89 including padding)
- H, W = height, width (1536, 1536)

### Warning Explained:

```
/home/andy/FlashVSR/examples/WanVSR/infer_flashvsr_v1.1_tiny.py:38: UserWarning:
The given NumPy array is not writable, and PyTorch does not support non-writable tensors.
```

**Meaning:** Non-critical warning from imageio's memory management. The array is read-only, but PyTorch copies it anyway. Can be safely ignored.

---

## Stage 3: Diffusion Inference (The Core Processing)

### Code: `pipe(...)` (lines 219-226)

```python
video = pipe(
    prompt="",
    negative_prompt="",
    cfg_scale=1.0,          # Classifier-free guidance (must be 1.0)
    num_inference_steps=1,  # Single-step diffusion
    seed=seed,

    # Input video
    LQ_video=LQ,            # Low-quality input tensor
    num_frames=F,           # Number of frames (89)
    height=th,              # Target height (1536)
    width=tw,               # Target width (1536)

    # Streaming parameters
    is_full_block=False,    # Use sparse attention (not full)
    if_buffer=True,         # Enable buffering

    # Sparse attention parameters
    topk_ratio=sparse_ratio*768*1280/(th*tw),  # Controls sparsity
    kv_ratio=3.0,           # Key-value attention ratio
    local_range=11,         # Local attention window size

    # Post-processing
    color_fix=True,         # Enable color correction
)
```

### Pipeline Internal Processing (in `flashvsr_tiny.py`)

The pipeline processes the video in **streaming chunks of 8 frames**:

```python
process_total_num = (num_frames - 1) // 8 - 2  # For 89 frames: (89-1)//8-2 = 9

for cur_process_idx in range(process_total_num):  # 0 to 8 (9 iterations)
    # 1. Project low-quality input
    LQ_latents = LQ_proj_in.stream_forward(LQ_video[...])

    # 2. Diffusion denoising with sparse attention
    noise_pred = dit.forward(
        cur_latents,
        LQ_latents=LQ_latents,
        pre_cache_k=pre_cache_k,  # KV cache from previous chunk
        pre_cache_v=pre_cache_v,
        topk_ratio=topk_ratio,    # Sparse attention
        local_range=local_range,
    )

    # 3. Update latents
    cur_latents = cur_latents - noise_pred

    # 4. Accumulate for batch decode
    latents_total.append(cur_latents)
```

### Output Explained:

```
100%|█████████████████████████████████████████████████████████████████████████████████| 9/9 [00:07<00:00,  1.16it/s]
```

**Breakdown:**
- **9/9** - Processing 9 chunks (calculated as `(89-1)//8-2 = 9`)
- **00:07** - Total processing time: 7 seconds
- **1.16it/s** - Processing speed: 1.16 chunks per second

**Why 9 chunks for 89 frames?**
```
Frame distribution across chunks:
- Chunk 0: Frames 0-24 (25 frames) - Initial setup
- Chunks 1-8: Frames 17-89 (8 chunks × 8 frames each)
- Total chunks: 9
```

---

## Stage 4: Decoding and Saving

### Code: TCDecoder + Color Correction

```python
# Decode all latents at once (Tiny mode)
frames = TCDecoder.decode_video(latents, ...)

# Color correction (wavelet-based)
if color_fix:
    frames = ColorCorrector(
        frames,                    # High-quality output
        LQ_video,                  # Low-quality reference
        method='adain'             # Adaptive Instance Normalization
    )

# Convert tensor to video frames
video = tensor2video(video)  # [-1,1] -> [0,255] -> PIL Images
```

### Code: Save to File

```python
def save_video(frames, save_path, fps=30, quality=6):
    w = imageio.get_writer(save_path, fps=fps, quality=quality)
    for f in tqdm(frames, desc=f"Saving {save_path}"):
        w.append_data(np.array(f))
    w.close()
```

### Output Explained:

```
Saving FlashVSR_v1.1_Tiny_example0_seed0.mp4: 100%|█████████████████████████████████| 85/85 [00:00<00:00, 85.89it/s]
```

**Breakdown:**
- **Saving FlashVSR_v1.1_Tiny_example0_seed0.mp4** - Output filename format
- **85/85** - Saving 85 frames (padding removed)
- **00:00** - Time to save (very fast, < 1 second)
- **85.89it/s** - Saving speed: 85.89 frames per second

---

## Complete Output Walkthrough: Example 1

Let's analyze the second video in detail:

```
[example1.mp4] Original Resolution: 672x384 | Original Frames: 93 | FPS: 30
[example1.mp4] Scaled (x4.00): 2688x1536 -> Target (128-multiple): 2688x1536
[example1.mp4] Target Frames (8n-3): 93
100%|███████████████████████████████████████████████████████████████████████████████| 10/10 [00:14<00:00,  1.40s/it]
Saving FlashVSR_v1.1_Tiny_example1_seed0.mp4: 100%|█████████████████████████████████| 93/93 [00:01<00:00, 67.08it/s]
```

### Step-by-step breakdown:

1. **Input Analysis:**
   - Original: 672×384 pixels, 93 frames, 30 FPS

2. **Resolution Computation:**
   - Scaled: 672×4 = 2688, 384×4 = 1536
   - Target: 2688 (divisible by 128 ✓), 1536 (divisible by 128 ✓)

3. **Frame Padding:**
   - Original: 93 frames
   - Padded: 93 + 4 = 97 frames
   - Streaming format: 97 = 8×12 + 1 ✓
   - Output: 97 - 4 = 93 frames (8×12-3 = 93)

4. **Chunk Processing:**
   - Total chunks: (97-1)//8-2 = 10 chunks
   - Processing time: 14 seconds
   - Speed: 1.40 seconds per chunk

5. **Output:**
   - 93 frames saved at 2688×1536 resolution
   - Saved in 1 second

---

## Performance Analysis Across Examples

| Video | Resolution | Frames | Chunks | Time | Speed | Output Size |
|-------|-----------|--------|--------|------|-------|-------------|
| example0 | 384×384 | 85 | 9 | 7s | 1.16it/s | 1536×1536 |
| example1 | 672×384 | 93 | 10 | 14s | 1.40s/it | 2688×1536 |
| example2 | 384×672 | 93 | 10 | 14s | 1.41s/it | 1536×2688 |
| example3 | 640×480 | 77 | 8 | 14s | 1.75s/it | 2560×1920 |

### Key Observations:

1. **Processing time scales with resolution**, not frame count:
   - example0 (1536×1536, 85 frames): 7s
   - example1 (2688×1536, 93 frames): 14s (2× larger width, 2× longer)

2. **Chunks calculated as:** `(padded_frames - 1) // 8 - 2`
   - 85+4=89 → (89-1)//8-2 = 9 chunks
   - 93+4=97 → (97-1)//8-2 = 10 chunks

3. **Higher resolution = slower per-chunk processing:**
   - 1536×1536: 1.16it/s (fastest)
   - 2560×1920: 1.75s/it (slowest due to largest area)

---

## Key Parameters Explained

### Sparse Attention Parameters

```python
topk_ratio = sparse_ratio * 768 * 1280 / (th * tw)
```

**Explanation:**
- `sparse_ratio=2.0` - Higher = more stable, lower = faster
- `768×1280` - Reference resolution
- Adjusts sparsity based on actual resolution
- Higher resolution → lower topk_ratio (more sparse)

**Example:**
```
For 1536×1536: topk_ratio = 2.0 * 768 * 1280 / (1536*1536) = 0.833
For 2688×1536: topk_ratio = 2.0 * 768 * 1280 / (2688*1536) = 0.476
```

### Local Range

```python
local_range=11  # Recommended: 9 or 11
```
- **9** → Sharper details, less temporal stability
- **11** → More stable results, slightly softer

### Color Fix

```python
color_fix=True
```
- Uses **AdaIN (Adaptive Instance Normalization)** to match color distribution
- Transfers color characteristics from bicubic input to SR output
- Prevents color shift artifacts

---

## Common Questions

### Q1: Why does "Target Frames" show (8n-3)?

**A:** FlashVSR processes videos in streaming chunks:
- Input is padded to `8n+1` frames (e.g., 89 = 8×11+1)
- Processing happens in 8-frame windows
- Output removes 4 padding frames: `8n+1-4 = 8n-3`

### Q2: Why must dimensions be multiples of 128?

**A:** Model architecture requirements:
1. Patchification: 2×2 patches → divide by 2
2. VAE/DiT downsampling: 8× → divide by 8
3. Total: divide by 16
4. For stability with various block sizes: round to 128 (16×8)

### Q3: What's the difference between chunks and frames?

**A:**
- **Frames:** Individual video frames (85, 93, etc.)
- **Chunks:** Processing units (9, 10, etc.)
- Each chunk processes ~8-24 frames with overlapping windows
- Chunks enable streaming processing for long videos

### Q4: Why does processing time vary?

**A:** Processing time depends on:
1. **Resolution** (main factor): 2688×1536 takes 2× longer than 1536×1536
2. **Sparse attention ratio**: Lower topk_ratio = faster but may reduce quality
3. **GPU utilization**: Block-sparse attention efficiency varies by GPU

---

## Summary: Inference Pipeline Flow

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. INITIALIZATION                                               │
│    • Load DiT model (diffusion transformer)                     │
│    • Load LQ_proj_in (low-quality projection)                   │
│    • Load TCDecoder (lightweight decoder)                       │
│    • Initialize KV cache for cross-attention                    │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ 2. INPUT PREPARATION                                            │
│    • Read video metadata (resolution, frames, FPS)              │
│    • Compute target dimensions (4× scale, round to 128)         │
│    • Pad frames to 8n+1 format                                  │
│    • Bicubic upscale + center crop                              │
│    • Convert to tensor [-1, 1]                                  │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ 3. STREAMING INFERENCE (chunk by chunk)                         │
│    For each chunk (9-10 chunks for typical video):             │
│    • Project LQ input through LQ_proj_in                        │
│    • Diffusion denoising with sparse attention                  │
│    • Cache KV for next chunk (temporal consistency)             │
│    • Accumulate latents                                         │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ 4. DECODING & POST-PROCESSING                                   │
│    • Decode all latents with TCDecoder                          │
│    • Apply color correction (AdaIN)                             │
│    • Convert to PIL images [0, 255]                             │
│    • Save as MP4 video                                          │
└─────────────────────────────────────────────────────────────────┘
```

---

## Related Files

- **Main inference script:** `examples/WanVSR/infer_flashvsr_v1.1_tiny.py`
- **Pipeline implementation:** `diffsynth/pipelines/flashvsr_tiny.py`
- **Input preparation functions:** Lines 87-172 in inference script
- **Model initialization:** Lines 174-194 in inference script
