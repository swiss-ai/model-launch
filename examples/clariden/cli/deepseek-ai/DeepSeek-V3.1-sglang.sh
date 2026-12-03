#!/bin/bash
sml advanced \
  --system clariden \
  --partition normal \
  --nodes-per-replica 4 \
  --framework sglang \
  --environment src/swiss_ai_model_launch/assets/envs/sglang_nvidia_alps.toml \
  --framework-args "--model-path /capstor/store/cscs/swissai/infra01/hf_models/models/deepseek-ai/DeepSeek-V3.1 \
    --served-model-name deepseek-ai/DeepSeek-V3.1 \
    --tp-size 16 \
    --host 0.0.0.0 \
    --enable-metrics"
