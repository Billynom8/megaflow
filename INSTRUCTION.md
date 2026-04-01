**Context:**  
I
 am building a custom stereoscopic 3D video processing pipeline in 
Python. My pipeline currently handles depth estimation, forward warping,
 AI inpainting (SVD), and merging. I need to integrate **MegaFlow** ([https://github.com/cvg/megaflow](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2Fcvg%2Fmegaflow)) purely to generate Left/Right directional occlusion masks based on raw X-axis optical flow.

**The Objective:**  
I want you to analyze the MegaFlow repository and extract **only the minimal code required for inference.** I want to consolidate this into a clean, standalone Python module that I can easily drop into my existing project.

**Strict Exclusions (What to Remove):**  
Please aggressively strip out the following from the original MegaFlow code:

1. All training loops, optimizers, and loss functions.

2. All dataset loaders, data augmentation, and dataloader classes (e.g., things related to Sintel, KITTI, FlyingChairs).

3. All evaluation metrics (EPE, PCK, etc.) and validation scripts.

4. All visualization code (flow-to-color, flow visualizations, matplotlib plotting).

5. All logging (WandB, TensorBoard, etc.).

**Expected Output & Requirements:**

1. **File Structure:** Tell me exactly which core architecture files (e.g., the Transformer blocks, the core megaflow.py model file) I need to copy over to my project folder.

2. **The Wrapper Class:** Write a clean wrapper class called MegaFlowMasker. This class should:
   
   - Handle loading the pre-trained weights.
   
   - Contain a method like def get_flow(self, frame1, frame2) that takes two standard PyTorch image tensors ([B, C, H, W], RGB, normalized 0-1 or 0-255 as required by MegaFlow) and outputs the raw flow tensor ([B, 2, H, W]).
   
   - Run efficiently in inference_mode() and use bfloat16 or float16 to save VRAM.

3. **No Bloat:** Ensure the final code relies only on PyTorch and standard libraries (no
   heavy external dependencies that were only used for MegaFlow's 
   training/eval).

**Example Use Case for the Wrapper:**  
To help you design the wrapper, here is how I intend to use it in my pipeline. The output must be the raw mathematical tensor so I can slice the X-channel.

code Python

```
# Initialize
flow_model = MegaFlowMasker(weights_path="megaflow-weights.pth", device="cuda")

# Run inference
# frame1 and frame2 are[1, 3, H, W]
flow_tensor = flow_model.get_flow(frame1, frame2) 

# I will then handle the masking logic myself:
flow_x = flow_tensor[0, 0, :, :]
moving_right_mask = (flow_x > 0).float()
```

Please provide the consolidated inference code and the exact list of files I need to keep.
