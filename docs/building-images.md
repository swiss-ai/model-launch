# Container Images

Models run inside container images that are built, scanned and published by the private `swiss-ai/model-launch-images` repository — not by this one. To add or change an image, open a pull request there.

Each image is published as two artifacts:

| Artifact | Where | Used for |
| --- | --- | --- |
| OCI image | `ghcr.io/swiss-ai/<name>:<channel>` | Inspection, secret scanning, provenance |
| squashfs | `/capstor/store/cscs/swissai/infra01/container-images/ci/<name>-<arch>.sqsh` | What pyxis mounts at launch |

A pull request in the images repository publishes to its own `pr-<N>` channel (`.../ci/pr-<N>/<name>-<arch>.sqsh`); merging it republishes under `latest`, the flat path above.

## Using an image

Point an env toml under `src/swiss_ai_model_launch/assets/envs/` at the squashfs:

```toml
image = "/capstor/store/cscs/swissai/infra01/container-images/ci/my_image-{arch}.sqsh"
mounts = ["/capstor", "/iopsstor"]
workdir = "/workspace/"
```

`{arch}` is substituted on the batch host from `uname -m` — the launcher can't know the target arch. A pinned path (`-arm64.sqsh`) is passed through untouched.

The `*_nvidia_alps` images carry their own Slingshot network stack (libfabric with the CXI provider and the aws-ofi-nccl plugin) and its `FI_*` / `NCCL_*` defaults. Run them with the Container Engine's network hooks off and no host libraries mounted, as `vllm_nvidia_alps.toml` does; otherwise the host's libfabric and plugin are loaded instead of the image's:

```toml
[annotations]
com.hooks.aws_ofi_nccl.enabled = "false"
com.hooks.cxi.enabled = "false"
```

Then launch with it: `sml advanced --environment src/.../envs/my_image.toml ...`. See [Adding a new model recipe](development.md#adding-a-new-model-recipe).

To try an image from an open images-repository PR, point the env toml at its `pr-<N>` path, and revert before merging — those artifacts are deleted when that PR closes.

Images are updated in place (a vLLM upgrade is a change to `vllm_nvidia_alps`, not a new image), so every env toml that names one gets the new build when it merges, with no rollback.
