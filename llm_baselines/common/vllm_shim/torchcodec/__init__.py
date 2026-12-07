# Shadows the vLLM image's torchcodec 0.17.0, which is linked against CUDA 13 (libnvrtc.so.13) while the image
# (vllm/vllm-openai:v0.31.0-cu129) ships CUDA 12.9. Loading it raises OSError, which vLLM's optional audio import
# does not catch; an ImportError is caught, and audio decoding is not needed for text-only serving.
raise ImportError("torchcodec disabled for the AFL baseline (CUDA 13 build in a CUDA 12.9 image)")
