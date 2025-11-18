# Q&A Session 2: What is "Long Video"?

**Date:** 2025-11-18
**Topic:** Understanding the definition of "long video" in FlashVSR context

---

## Question

What is the definition of "Long Video" in the context of FlashVSR's Tiny Long Video mode?

---

## Answer

**"Long video" in FlashVSR refers to videos that would cause GPU out-of-memory (OOM) errors if all frames were processed and kept in VRAM simultaneously.** It's not strictly about duration or file size, but rather about **memory management strategy**.

### The Core Difference: Memory Management Strategy

The key distinction is **when and where decoded frames are stored**:

#### **Tiny Mode** (Standard)
- Accumulates **all latents** in GPU memory during processing
- Decodes **all frames at once** after diffusion processing completes
- Keeps everything in VRAM throughout the pipeline
- **Risk:** OOM errors for longer videos

#### **Tiny Long Video Mode** (Memory-Optimized)
- Decodes each chunk **immediately** after processing
- Moves decoded frames **to CPU** right away
- Only keeps the current processing chunk in VRAM
- **Benefit:** Can handle arbitrarily long videos without OOM

---

## Technical Implementation Details

### 1. Different Processing Pipelines

**Tiny Mode** (`diffsynth/pipelines/flashvsr_tiny.py:346-417`):
```python
latents_total = []  # Accumulate latents in GPU memory

for cur_process_idx in tqdm(range(process_total_num)):
    # ... diffusion processing ...
    latents_total.append(cur_latents)  # Keep in VRAM

latents = torch.cat(latents_total, dim=2)  # All latents in VRAM

# Decode everything at once
frames = self.TCDecoder.decode_video(latents.transpose(1, 2), ...)
```

**Tiny Long Mode** (`diffsynth/pipelines/flashvsr_tiny_long.py:349-431`):
```python
frames_total = []  # Will store frames on CPU

for cur_process_idx in tqdm(range(process_total_num)):
    # ... diffusion processing ...

    # Decode current chunk IMMEDIATELY
    cur_frames = self.TCDecoder.decode_video(
        cur_latents.transpose(1, 2), ...
    )

    # Move to CPU right away (saves VRAM!)
    frames_total.append(cur_frames.to('cpu'))

frames = torch.cat(frames_total, dim=2)  # Concatenate from CPU
```

### 2. Input Frame Loading Strategy

**Tiny Mode** (`infer_flashvsr_v1.1_tiny.py:112`):
```python
# Load frames directly to GPU
video_data, length = load_video(path, device='cuda')
```

**Tiny Long Mode** (`infer_flashvsr_v1.1_tiny_long_video.py:113,167`):
```python
# Load frames to CPU first
video_data, length = load_video(path, device='cpu')

# Only transfer to GPU when immediately needed
LQ_video[:, :, cur_idx:next_idx, :, :].to(self.device)
```

### 3. Progress Monitoring

Tiny Long mode includes frame loading progress indicators because processing many frames takes time:

```python
# infer_flashvsr_v1.1_tiny_long_video.py:114-115
print(count_img, len(paths), end = '\r')
```

This isn't present in standard Tiny mode since it processes shorter videos.

---

## Memory Usage Comparison

### Scenario: Processing a 200-frame video at 768x1408 resolution

| Mode | Latents in VRAM | Decoded Frames in VRAM | Peak VRAM |
|------|-----------------|------------------------|-----------|
| **Tiny** | All 200 frames | All 200 frames | **High** |
| **Tiny Long** | Current chunk only (~8 frames) | Current chunk only (~8 frames) | **Low** |

The difference becomes critical as video length increases:
- **100 frames**: Both modes work fine
- **300 frames**: Tiny mode might cause OOM, Tiny Long works
- **1000+ frames**: Tiny mode will OOM, Tiny Long handles it

---

## Example Videos Analysis

Interestingly, the example videos show that "long" isn't about file size:

```bash
# Example videos in the repository:
example0.mp4: 4.9MB  # Used in Tiny mode
example1.mp4: 10MB   # Used in Tiny mode (largest file!)
example2.mp4: 7.6MB  # Used in Tiny mode
example3.mp4: 7.1MB  # Used in Tiny mode
example4.mp4: 1.5MB  # Used in Tiny Long mode (smallest file!)
```

This suggests `example4.mp4` likely has:
- More frames (even if lower bitrate/quality)
- Higher resolution input
- Or serves as a demonstration of the memory-efficient processing strategy

---

## When is a Video "Long"?

A video is "long" when:

1. **Frame count × resolution** would cause accumulated latents to exceed available VRAM
2. You encounter OOM errors with standard Tiny mode
3. You need to process videos longer than ~100-200 frames (depends on GPU VRAM)

### Memory Formula (Approximate)

For bfloat16 latents at 16 channels:
```
VRAM (latents) ≈ (num_frames / 4) × (height / 8) × (width / 8) × 16 × 2 bytes
```

Example for 768×1408 @ 200 frames:
```
VRAM ≈ (200/4) × (768/8) × (1408/8) × 16 × 2
     ≈ 50 × 96 × 176 × 32 bytes
     ≈ 26.4 MB (just for latents)
```

Decoded frames require even more memory (3 channels × full resolution).

---

## Streaming Decode: The Key Innovation

The critical innovation in Tiny Long mode is **streaming decode**:

```python
# Tiny: Batch decode (all at once)
for chunk in video:
    latents.append(process(chunk))
frames = decode(all_latents)  # Requires all latents in VRAM

# Tiny Long: Streaming decode (chunk by chunk)
for chunk in video:
    latent = process(chunk)
    frame = decode(latent)     # Decode immediately
    frames_cpu.append(frame.to('cpu'))  # Offload to CPU
    del latent  # Free VRAM
```

This approach is similar to streaming video encoding/decoding used in professional video software.

---

## Decision Guide

**Use Tiny Mode when:**
- Video has < 100-150 frames
- You have 8GB+ VRAM
- You want fastest processing (batch decode is faster)

**Use Tiny Long Mode when:**
- Video has 200+ frames (or any length where Tiny mode causes OOM)
- You have limited VRAM (< 8GB)
- Video length is unpredictable
- You're willing to trade slight speed reduction for unlimited length support

---

## Performance Trade-offs

| Aspect | Tiny | Tiny Long |
|--------|------|-----------|
| **VRAM Usage** | High (scales with video length) | Low (constant, ~8 frames) |
| **Processing Speed** | Faster (batch decode) | Slightly slower (streaming decode + CPU transfers) |
| **Max Video Length** | Limited by VRAM | Unlimited (bounded by system RAM) |
| **Memory Pattern** | Accumulative | Constant |

---

## Summary

**"Long video" = Videos requiring memory-optimized streaming processing**

The Tiny Long Video mode solves the fundamental problem of video super-resolution at scale: **how to process videos of arbitrary length without running out of GPU memory**. It achieves this through:

1. **Streaming decode**: Process and decode chunks immediately
2. **CPU offload**: Move decoded frames to system RAM
3. **Lazy GPU transfer**: Only load input frames to GPU when needed
4. **Constant memory footprint**: VRAM usage doesn't grow with video length

This makes FlashVSR practical for real-world use cases where video length is unpredictable or exceeds what can fit in VRAM.

---

## Related Files

- **Tiny Pipeline**: `diffsynth/pipelines/flashvsr_tiny.py:346-432`
- **Tiny Long Pipeline**: `diffsynth/pipelines/flashvsr_tiny_long.py:349-433`
- **Tiny Inference**: `examples/WanVSR/infer_flashvsr_v1.1_tiny.py`
- **Tiny Long Inference**: `examples/WanVSR/infer_flashvsr_v1.1_tiny_long_video.py`
