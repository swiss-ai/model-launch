#!/bin/bash
sml advanced \
  --system clariden \
  --partition normal \
  --nodes-per-replica 2 \
  --framework vllm \
  --environment src/swiss_ai_model_launch/assets/envs/vllm_nvidia_alps.toml \
  --framework-args "--model /capstor/store/cscs/swissai/infra01/hf_models/models/Qwen/Qwen3-235B-A22B-Instruct-2507 \
    --host 0.0.0.0 \
    --served-model-name Qwen/Qwen3-235B-A22B-Instruct-2507 \
    --tensor-parallel-size 8"
