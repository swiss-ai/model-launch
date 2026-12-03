#!/bin/bash
sml advanced \
  --system clariden \
  --partition normal \
  --framework vllm \
  --environment src/swiss_ai_model_launch/assets/envs/vllm_nvidia_alps.toml \
  --framework-args "--model /capstor/store/cscs/swissai/infra01/hf_models/models/google/gemma-4-31B-it \
    --served-model-name google/gemma-4-31B-it \
    --host 0.0.0.0 \
    --tensor-parallel-size 4"
