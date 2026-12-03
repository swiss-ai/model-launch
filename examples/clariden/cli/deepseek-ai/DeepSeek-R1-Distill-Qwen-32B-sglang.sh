#!/bin/bash
sml advanced \
  --system clariden \
  --partition normal \
  --framework sglang \
  --environment src/swiss_ai_model_launch/assets/envs/sglang_nvidia_alps.toml \
  --framework-args "--model-path /capstor/store/cscs/swissai/infra01/hf_models/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B \
    --host 0.0.0.0 \
    --served-model-name deepseek-ai/DeepSeek-R1-Distill-Qwen-32B \
    --tp-size 4 \
    --reasoning-parser deepseek-r1"
