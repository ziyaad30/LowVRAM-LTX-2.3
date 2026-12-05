# Third-party source notice

This package contains a modified, standalone port of the LTX-2 video VAE
implementation from **ComfyUI**, maintained by Comfy-Org and contributors.

Original source:
https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/lightricks/vae/causal_video_autoencoder.py

Additional source files:
- comfy/ldm/lightricks/vae/conv_nd_factory.py
- comfy/ldm/lightricks/vae/causal_conv3d.py
- comfy/ldm/lightricks/vae/dual_conv3d.py
- comfy/ldm/lightricks/vae/pixel_norm.py

Copyright remains with the respective ComfyUI contributors. The original
project is licensed under GNU GPL version 3. This modified package is also
distributed under GPL-3.0-or-later; see LICENSE.

Studio changes replace ComfyUI runtime services with standard PyTorch/CUDA
operations. The production app and its imports are not modified by this port.

The standalone runtime's VAE wrapper flow (input cropping, input/output
normalization, temporal image layout, chunked encoder/decoder calls, and OOM
tile settings) is adapted from ComfyUI's `comfy/sd.py`, class `VAE`:
https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/sd.py

The standalone runtime's weighted multidimensional overlap-tiling routine is
adapted from ComfyUI's `comfy/utils.py`, function
`tiled_scale_multidim`:
https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/utils.py

This routine is ported into Studio so video VAE encode/decode tiling no longer
requires importing ComfyUI's VAE implementation or tiling utility.
