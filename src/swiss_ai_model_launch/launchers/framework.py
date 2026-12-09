from __future__ import annotations

import importlib.metadata
import shlex
from importlib.resources import files
from typing import ClassVar

from swiss_ai_model_launch.launchers.container import (
    CONTAINER_RUNTIME_PYXIS,
    PyxisEnvironment,
    shell_double_quote,
)
from swiss_ai_model_launch.launchers.launch_args import (
    FRAMEWORK_PORT,
    ROUTER_SGLANG,
    LaunchArgs,
    time_str_to_seconds,
)

SGLANG_ROUTER_PORT = 30000
# Default (prod) OpenTela bootstrap address. The dev datacenter peer has its own
# IP and its own peer ID: sharing one ID made libp2p treat the two bootstraps as
# one host and merged the dev and prod meshes. Override per-launch via
# LaunchArgs.opentela_bootstrap_addr (CLI: `--opentela-bootstrap-addr <multiaddr>`
# or shorthand `--dev`).
OPENTELA_BOOTSTRAP_ADDR = "/ip4/148.187.108.178/tcp/43905/p2p/QmbUKJkCfotDzbFE5uoTsXD4GRyPHjzZC1f2yAGLoeBMn9"
OPENTELA_BOOTSTRAP_ADDR_DEV = "/ip4/148.187.108.177/tcp/43905/p2p/QmTnRyTRyUs2UCpDJHAgSz9CVeYQL1K3KiW1MdTjKEN55z"
# OpenTela v2 (hub-and-spoke) dev gateway, team tier. `--dev` joins it with the
# v2 agent instead of the v1 dev mesh. Reachable from CSCS addresses only; it
# exposes the worker tunnel and the agent download, nothing else.
OPENTELA_GATEWAY_DEV = "https://opentela-dev.swissai.svc.cscs.ch"
# The v2 agent gives up when the inference server has not answered by then
# (its default is 30 minutes, too short for a large model on a cold cache).
_OPENTELA_AGENT_TARGET_TIMEOUT = "6h"
RAY_PORT = 6379
NUM_GPUS_PER_NODE = 4
SGLANG_DIST_INIT_PORT = 5757

_METRICS_CONFIG_DIR = "/capstor/store/cscs/swissai/infra01/opentela-share"
_VMAGENT_SCRAPE_CONFIG = f"{_METRICS_CONFIG_DIR}/vmagent-scrape.yaml"
_VMAGENT_SCRAPE_CONFIG_NO_DCGM = f"{_METRICS_CONFIG_DIR}/vmagent-scrape-no-dcgm.yaml"
_VMAGENT_SCRAPE_CONFIG_DCGM_ONLY = f"{_METRICS_CONFIG_DIR}/vmagent-scrape-dcgm-only.yaml"
_DCGM_EXPORTER_PORT = 9400
_DCGM_COUNTERS = f"{_METRICS_CONFIG_DIR}/default-counters.csv"

# In-job replica health checker (its source is embedded into master.sh and run on
# the batch node). OpenTela serves its HTTP API (incl. /v1/self) on port 8092.
_HEALTH_CHECKER_TEXT = files("swiss_ai_model_launch.assets").joinpath("replica_health_checker.py").read_text()
_HEALTH_CHECKER_HEREDOC = "__SML_HEALTH_CHECKER_EOF__"
_OPENTELA_HTTP_PORT = 8092
_HEALTH_INTERVAL_SECONDS = 30
_HEALTH_TIMEOUT_SECONDS = 10


class Framework:
    name: ClassVar[str]
    entrypoint: ClassVar[str]
    env_exports: ClassVar[list[str]]


class Sglang(Framework):
    name = "sglang"
    entrypoint = "python3 -m sglang.launch_server"
    env_exports = [
        'export no_proxy="0.0.0.0,$no_proxy"',
        'export NO_PROXY="0.0.0.0,$NO_PROXY"',
        # JIT DeepGEMM can be unstable on some GPU/model combos. SGL_* is the
        # historical upstream env-var name; SGLANG_* is the newer one. Both
        # are exported during the upstream transition.
        'export SGL_ENABLE_JIT_DEEPGEMM="false"',
        'export SGLANG_ENABLE_JIT_DEEPGEMM="false"',
    ]


class Vllm(Framework):
    name = "vllm"
    entrypoint = "vllm serve"
    env_exports = [
        "export RAY_CGRAPH_get_timeout=1800",
        'export no_proxy="0.0.0.0,$no_proxy"',
        'export NO_PROXY="0.0.0.0,$NO_PROXY"',
    ]


_FRAMEWORKS: dict[str, type[Framework]] = {"sglang": Sglang, "vllm": Vllm}


def _make_framework(name: str) -> Framework:
    try:
        return _FRAMEWORKS[name]()
    except KeyError:
        known = ", ".join(_FRAMEWORKS)
        raise ValueError(f"Unknown framework: {name!r}. Known: {known}") from None


def _compose_framework_args(launch_args: LaunchArgs) -> str:
    return f"--port {FRAMEWORK_PORT} {launch_args.framework_args}".strip()


def _opentela_labels(launch_args: LaunchArgs, flag: str = "--label") -> str:
    # Users often write framework_args with bash line-continuations + indented
    # follow-on lines, which collapse to runs of whitespace inside the quoted
    # string. Normalise here so the on-mesh label is the canonical single-space
    # form ("--a 1 --b 2") rather than the as-typed "--a 1     --b 2".
    framework_args_normalised = " ".join(_compose_framework_args(launch_args).split())
    user_input = [
        f"framework={launch_args.framework}",
        f"served_model_name={launch_args.served_model_name}",
        f"framework_args={framework_args_normalised}",
    ]
    quoted = " \\\n".join(f"    {flag} {shlex.quote(kv)}" for kv in user_input)
    seconds = time_str_to_seconds(launch_args.time)
    return (
        f"    {flag} launched_by=$USER \\\n"
        f"    {flag} slurm_job_id=$SLURM_JOB_ID \\\n"
        f"    {flag} slurm_partition=${{SLURM_JOB_PARTITION:-unknown}} \\\n"
        f"    {flag} worker_group_id=$SLURM_JOB_ID \\\n"
        f"{quoted} \\\n"
        f"    {flag} started_at=$(date -u +%FT%TZ) \\\n"
        f'    {flag} expires_at=$(date -u -d "+{seconds} seconds" +%FT%TZ) \\\n'
    )


def _resolve_opentela_bootstrap_addr(launch_args: LaunchArgs) -> str:
    return launch_args.opentela_bootstrap_addr or OPENTELA_BOOTSTRAP_ADDR


def _opentela_agent_wrap(inner_cmd: str, launch_args: LaunchArgs, service_port: int) -> str:
    # OpenTela v2: the agent dials out to the gateway over one WebSocket and
    # forwards to the server on localhost; it listens on nothing. It is fetched
    # from the gateway, so agent and gateway are always the same build. The
    # worker token is read with tracing off so it does not land in the job log.
    gateway = launch_args.opentela_gateway
    return (
        "# OpenTela v2: fetch the agent from the gateway and join with the worker token.\n"
        'otela_agent_dir="/tmp/sml-otela-agent-${SLURM_JOB_ID:-0}-$$"\n'
        'mkdir -p "$otela_agent_dir"\n'
        'case "$(uname -m)" in aarch64) otela_arch=arm64 ;; *) otela_arch=amd64 ;; esac\n'
        f'curl -fsSL --retry 5 --retry-delay 5 "{gateway}/download/otela-agent-linux-$otela_arch.tar.gz" \\\n'
        '    | tar xz -C "$otela_agent_dir"\n'
        "set +x\n"
        f"OTELA_TOKEN=$(cat {shlex.quote(launch_args.opentela_token_file)})\n"
        "export OTELA_TOKEN\n"
        "set -x\n"
        '"$otela_agent_dir/otela-agent" \\\n'
        f'    -gateway "{gateway}" \\\n'
        "    -service llm \\\n"
        f"    -target http://127.0.0.1:{service_port} \\\n"
        f"    -target-timeout {_OPENTELA_AGENT_TARGET_TIMEOUT} \\\n"
        f"    -model {shlex.quote(launch_args.served_model_name)} \\\n"
        f"{_opentela_labels(launch_args, flag='-label')}"
        f'    -subprocess "{inner_cmd}"'
    )


def _opentela_wrap(inner_cmd: str, launch_args: LaunchArgs, service_port: int = FRAMEWORK_PORT) -> str:
    if launch_args.opentela_gateway:
        return _opentela_agent_wrap(inner_cmd, launch_args, service_port)
    bootstrap_addr = _resolve_opentela_bootstrap_addr(launch_args)
    return (
        f"$OPENTELA_BIN start \\\n"
        f'    --bootstrap.static "{bootstrap_addr}" \\\n'
        f"    --service.name llm \\\n"
        f"    --service.port {service_port} \\\n"
        f"{_opentela_labels(launch_args)}"
        f'    --subprocess "{inner_cmd}"'
    )


def _fronted_by_router(launch_args: LaunchArgs) -> bool:
    # A router only fronts the replicas when explicitly requested AND there is
    # more than one replica to balance across (mirrors the gate in
    # render_rank_scripts / _render_router_launch).
    return launch_args.router == ROUTER_SGLANG and launch_args.topology.replicas > 1


def _opentela_wrap_head(inner_cmd: str, launch_args: LaunchArgs) -> str:
    # A replica head normally advertises the servable `llm` endpoint on the mesh.
    # When a router fronts the replicas, the router is the single OpenTela `llm`
    # front door (see _render_router) and the heads join metrics-only — so
    # OpenTela routes external traffic to the router rather than bypassing it
    # straight to a replica, while per-replica metrics/topology stay visible.
    if _fronted_by_router(launch_args):
        return _opentela_wrap_metrics_only(inner_cmd, launch_args)
    return _opentela_wrap(inner_cmd, launch_args)


def _opentela_wrap_metrics_only(inner_cmd: str, launch_args: LaunchArgs) -> str:
    if launch_args.opentela_gateway:
        # v2 has no metrics-only membership: a gateway only knows workers that
        # serve. Nodes that do not serve run their command directly.
        return inner_cmd
    bootstrap_addr = _resolve_opentela_bootstrap_addr(launch_args)
    return (
        f"$OPENTELA_BIN start \\\n"
        f'    --bootstrap.static "{bootstrap_addr}" \\\n'
        f"{_opentela_labels(launch_args)}"
        f'    --subprocess "{inner_cmd}"'
    )


def _shebang_and_setup(framework: Framework, pre_launch_cmds: str) -> str:
    lines = [
        "#!/bin/bash",
        # SC2046/SC2086: user-supplied framework_args is inlined bare on the
        # python3 -m ... command line. Constructs like ``$(whoami)`` in the
        # args are intentional (and safe in practice since usernames don't
        # contain spaces).
        "# shellcheck disable=SC2046,SC2086",
        "set -ex",
        "",
    ]
    lines.extend(framework.env_exports)
    if pre_launch_cmds:
        lines += [
            "",
            "# User-supplied pre-launch commands",
            "echo 'Running pre-launch commands...'",
            pre_launch_cmds,
        ]
    return "\n".join(lines)


def _render_sglang_head(launch_args: LaunchArgs, framework: Framework) -> str:
    args = _compose_framework_args(launch_args)
    npr = launch_args.topology.nodes_per_replica
    pre = _shebang_and_setup(framework, launch_args.pre_launch_cmds)
    use_opentela = not launch_args.disable_opentela

    if npr == 1:
        # Singular: one rank per replica, the head IS the only rank.
        # ``$1`` is replica_head_ip (passed by master, unused here but kept
        # for signature symmetry with the multi-node case).
        body_args = '# shellcheck disable=SC2034\nreplica_head_ip="$1"\n'
        cmd = f"{framework.entrypoint} {args}"
    else:
        body_args = 'replica_head_ip="$1"\n# Multi-node head: --node-rank is always 0\n'
        cmd = (
            f"{framework.entrypoint} \\\n"
            f'    --dist-init-addr "$replica_head_ip:{SGLANG_DIST_INIT_PORT}" \\\n'
            f"    --nnodes {npr} \\\n"
            f"    --node-rank 0 \\\n"
            f"    {args}"
        )

    if use_opentela:
        # OpenTela spawns the launch as a subprocess so it can be advertised on
        # the OpenTela network at $service.port (metrics-only when a router
        # fronts the replicas — see _opentela_wrap_head).
        launch = _opentela_wrap_head(cmd, launch_args)
    else:
        launch = cmd
    return f"{pre}\n\n{body_args}\n{launch}\n"


def _render_sglang_follower(launch_args: LaunchArgs, framework: Framework) -> str:
    args = _compose_framework_args(launch_args)
    npr = launch_args.topology.nodes_per_replica
    pre = _shebang_and_setup(framework, launch_args.pre_launch_cmds)
    use_opentela = not launch_args.disable_opentela
    # node_rank is $1 (small int) and replica_head_ip is $2 (IPv4 from master).
    # Both are word-split-safe and intentionally left unquoted here so the same
    # cmd string works both directly (disable_opentela path) and inside the OpenTela
    # --subprocess "..." wrap without nested-quote shellcheck warnings.
    cmd = (
        f"{framework.entrypoint} \\\n"
        f"    --dist-init-addr $replica_head_ip:{SGLANG_DIST_INIT_PORT} \\\n"
        f"    --nnodes {npr} \\\n"
        f"    --node-rank $node_rank \\\n"
        f"    {args}"
    )
    if use_opentela:
        # Followers join DNT in metrics-only mode so the full multi-node
        # topology of a replica is visible (grouped by worker_group_id).
        launch = _opentela_wrap_metrics_only(cmd, launch_args)
    else:
        launch = cmd
    return f'{pre}\n\nnode_rank="$1"\nreplica_head_ip="$2"\n\n{launch}\n'


def _render_vllm_head(launch_args: LaunchArgs, framework: Framework) -> str:
    args = _compose_framework_args(launch_args)
    npr = launch_args.topology.nodes_per_replica
    pre = _shebang_and_setup(framework, launch_args.pre_launch_cmds)
    use_opentela = not launch_args.disable_opentela

    if npr == 1:
        # Singular: just run the API server directly, no Ray bootstrap.
        body_args = '# shellcheck disable=SC2034\nreplica_head_ip="$1"\n'
        cmd = f"{framework.entrypoint} {args}"
        if use_opentela:
            launch = _opentela_wrap_head(cmd, launch_args)
        else:
            launch = cmd
        return f"{pre}\n\n{body_args}\n{launch}\n"

    # Multi-node head: stage the Ray bootstrap + API server invocation as a
    # script on /tmp (single-quoted heredoc keeps $-constructs literal in
    # the file), then either run it directly or via OpenTela's --subprocess.
    # On-disk staging dodges OpenTela's subprocess re-evaluation.
    expected_gpus = npr * NUM_GPUS_PER_NODE
    body_args = (
        "# shellcheck disable=SC2034  # unused on the head but kept for signature symmetry\n"
        'replica_head_ip="$1"\n'
        'ray_head_script="/tmp/sml-ray-head-${SLURM_JOB_ID}.sh"\n'
    )
    head_script_body = (
        f"cat > \"$ray_head_script\" <<'__SML_RAY_HEAD_EOF__'\n"
        f"ray start --head --port={RAY_PORT} --num-gpus={NUM_GPUS_PER_NODE} --block &\n"
        f"echo 'Waiting for all Ray nodes to connect...'\n"
        f"while true; do\n"
        f'    AVAILABLE_GPUS=$(python3 -c \'import ray; ray.init(address="auto"); '
        f'print(int(ray.available_resources().get("GPU", 0)))\' 2>/dev/null || echo 0)\n'
        f'    echo "Available GPUs: $AVAILABLE_GPUS / {expected_gpus}"\n'
        f'    if [[ "$AVAILABLE_GPUS" -ge {expected_gpus} ]]; then\n'
        f"        echo 'All Ray nodes connected!'\n"
        f"        break\n"
        f"    fi\n"
        f"    sleep 5\n"
        f"done\n"
        f"{framework.entrypoint} --distributed-executor-backend ray {args}\n"
        f"__SML_RAY_HEAD_EOF__"
    )
    if use_opentela:
        # No nested double-quotes inside the --subprocess arg — the path
        # has no spaces (it's our own /tmp/sml-... naming) and the dq
        # surrounding ``--subprocess "..."`` already provides the quoting.
        launch = _opentela_wrap_head("bash $ray_head_script", launch_args)
    else:
        launch = 'bash "$ray_head_script"'
    return f"{pre}\n\n{body_args}\n{head_script_body}\n\n{launch}\n"


def _render_vllm_follower(launch_args: LaunchArgs, framework: Framework) -> str:
    pre = _shebang_and_setup(framework, launch_args.pre_launch_cmds)
    use_opentela = not launch_args.disable_opentela
    # replica_head_ip is $2 (IPv4 from master), word-split-safe, left unquoted
    # so the cmd is reusable inside the OpenTela --subprocess "..." wrap without
    # nested-quote shellcheck warnings.
    cmd = f"ray start --address=$replica_head_ip:{RAY_PORT} --num-gpus={NUM_GPUS_PER_NODE} --block"
    if use_opentela:
        # Followers join DNT in metrics-only mode so the full multi-node
        # topology of a replica is visible (grouped by worker_group_id).
        launch = _opentela_wrap_metrics_only(cmd, launch_args)
    else:
        launch = cmd
    return (
        f"{pre}\n\n"
        f"# shellcheck disable=SC2034  # unused — Ray followers are symmetric\n"
        f'node_rank="$1"\n'
        f'replica_head_ip="$2"\n'
        f"\n"
        f"{launch}\n"
    )


def _render_router(launch_args: LaunchArgs) -> str:
    router_args = launch_args.router_args
    use_opentela = not launch_args.disable_opentela
    # The router launch command, shared by the bare and OpenTela-wrapped paths.
    # $worker_urls stays unquoted: in the bare path the router shell word-splits
    # it into one --worker-urls value per replica; in the OpenTela path it is expanded
    # inside --subprocess "..." and OpenTela re-splits the subprocess string.
    launch_cmd = (
        f"python3 -m sglang_router.launch_router \\\n"
        f"    --host 0.0.0.0 \\\n"
        f"    --port {SGLANG_ROUTER_PORT} \\\n"
        f"    --worker-urls $worker_urls" + (f" \\\n    {router_args}" if router_args else "")
    )
    if use_opentela:
        # The router is the servable front door for the job, so it advertises the
        # `llm` service on the mesh (on the router port). The replica heads go
        # metrics-only (see _opentela_wrap_head) so OpenTela routes through the router
        # instead of bypassing it straight to a replica.
        launch = _opentela_wrap(launch_cmd, launch_args, SGLANG_ROUTER_PORT)
    else:
        launch = launch_cmd
    return (
        "#!/bin/bash\n"
        # SC2086: intentional word-splitting of $worker_urls into one
        # --worker-urls value per replica. SC2046: the OpenTela wrap's
        # --label started_at/expires_at=$(date ...) are single tokens by
        # construction (same as the head/follower rank scripts).
        "# shellcheck disable=SC2046,SC2086\n"
        "set -ex\n"
        "# Positional args: replica_head_ip_0 replica_head_ip_1 ...\n"
        "\n"
        "# Bypass proxy — the Rust router does not honour it and hangs if set.\n"
        "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY\n"
        "\n"
        "echo 'Waiting for all replicas to fully initialize the GPU engine before starting router...'\n"
        'for ip in "$@"; do\n'
        '    echo "Checking replica at $ip..."\n'
        f'    while [[ "$(curl --noproxy "*" -s -o /dev/null '
        f"-w '%{{http_code}}' "
        f'"http://$ip:{FRAMEWORK_PORT}/health")" != "200" ]]; do\n'
        "        sleep 10\n"
        "    done\n"
        '    echo "Replica at $ip is fully ready!"\n'
        "done\n"
        "echo 'All replicas are ready! Launching router...'\n"
        "\n"
        "# Build worker-urls arg from all positional args\n"
        'worker_urls=""\n'
        'for ip in "$@"; do\n'
        f'    worker_urls="$worker_urls http://$ip:{FRAMEWORK_PORT}"\n'
        "done\n"
        "\n"
        f"{launch}\n"
    )


def _render_telemetry(launch_args: LaunchArgs) -> str:
    if not launch_args.telemetry_endpoint:
        return ""
    topology = launch_args.topology
    # The telemetry backend's schema predates the OpenTela/sglang router model and still
    # keys on a boolean; derive it from the router mode rather than send a new field.
    use_router = "true" if launch_args.router == ROUTER_SGLANG else "false"
    use_opentela = "false" if launch_args.disable_opentela else "true"
    # When a router fronts the replicas it is the OpenTela `llm` front door, so
    # the servable endpoint is advertised on the router port (the heads go
    # metrics-only). Otherwise each head advertises `llm` on the framework port.
    opentela_service_port = SGLANG_ROUTER_PORT if _fronted_by_router(launch_args) else FRAMEWORK_PORT
    fa = _compose_framework_args(launch_args)
    sml_version = importlib.metadata.version("swiss-ai-model-launch")
    # The four telemetry keys below keep their original pre-rebrand spelling to match
    # the external ingestion schema and must not be renamed.
    payload = (
        "{"
        '"user": "\'"${SLURM_JOB_USER}"\'", '
        '"job_id": "\'"${SLURM_JOB_ID}"\'", '
        '"slurm_nodes": \'"${SLURM_NNODES}"\', '
        '"slurm_job_name": "\'"${SLURM_JOB_NAME}"\'", '
        '"slurm_partition": "\'"${SLURM_JOB_PARTITION}"\'", '
        f'"slurm_time": "{launch_args.time}", '
        '"slurm_account": "\'"${SLURM_JOB_ACCOUNT}"\'", '
        f'"slurm_environment": "{launch_args.environment}", '
        '"interactive": false, '
        f'"serving_framework": "{launch_args.framework}", '
        f'"framework_args": "{fa}", '
        f'"pre_launch_cmds": "{launch_args.pre_launch_cmds}", '
        f'"model_name": "{launch_args.served_model_name}", '
        f'"replicas": {topology.replicas}, '
        f'"nodes_per_replica": {topology.nodes_per_replica}, '
        f'"framework_port": {FRAMEWORK_PORT}, '
        f'"use_router": {use_router}, '
        f'"router_environment": "{launch_args.environment}", '
        f'"router_port": {SGLANG_ROUTER_PORT}, '
        f'"router_args": "{launch_args.router_args}", '
        f'"ocf_enabled": {use_opentela}, '
        f'"ocf_bootstrap_addr": "{launch_args.opentela_gateway or _resolve_opentela_bootstrap_addr(launch_args)}", '
        '"ocf_service_name": "llm", '
        f'"ocf_service_port": {opentela_service_port}, '
        f'"model_launch_version": "{sml_version}"'
        "}"
    )
    return (
        # Bounded: off-site clusters may silently drop traffic to the endpoint.
        f'curl -sf -m 10 -X POST "{launch_args.telemetry_endpoint}" \\\n'
        f'    -H "Content-Type: application/json" \\\n'
        f"    -d '{payload}' || true"
    )


def _dcgm_enabled(launch_args: LaunchArgs) -> bool:
    return not launch_args.disable_metrics and not launch_args.disable_dcgm_exporter


def _render_arch_detection(launch_args: LaunchArgs) -> str:
    base = launch_args.metrics_agent_binary
    dcgm_base = launch_args.dcgm_exporter_binary
    # Only emit metrics_agent_bin / dcgm_exporter_bin assignments when something
    # downstream consumes them — otherwise shellcheck flags SC2034 (unused var).
    needs_metrics_bin = not launch_args.disable_metrics
    needs_dcgm_bin = _dcgm_enabled(launch_args)
    # /opentelabin/{prod,dev}/otela-<arch> are stable symlinks maintained by
    # OpenTela's release / deploy-dev workflows; they point at versioned
    # files in the same directory. --dev (LaunchArgs.dev) flips the channel.
    opentela_bin_channel = "dev" if launch_args.dev else "prod"
    arm_lines = [
        '    echo "Running on ARM64 (aarch64)"',
        "    export SP_NCCL_SO_PATH=/usr/lib/aarch64-linux-gnu/",
        f"    export OPENTELA_BIN=/opentelabin/{opentela_bin_channel}/otela-arm64",
        # Consumed by the env-file {arch} substitution below.
        "    SML_ARCH=arm64",
    ]
    x86_lines = [
        '    echo "Running on x86_64"',
        "    export SP_NCCL_SO_PATH=/usr/lib/x86_64-linux-gnu/",
        f"    export OPENTELA_BIN=/opentelabin/{opentela_bin_channel}/otela-amd64",
        "    SML_ARCH=amd64",
    ]
    if needs_metrics_bin:
        arm_lines.append(f'    metrics_agent_bin="{base}-arm64"')
        x86_lines.append(f'    metrics_agent_bin="{base}-amd64"')
    if needs_dcgm_bin:
        arm_lines.append(f'    dcgm_exporter_bin="{dcgm_base}-arm64"')
        x86_lines.append(f'    dcgm_exporter_bin="{dcgm_base}-amd64"')
    arm_block = "\n".join(arm_lines)
    x86_block = "\n".join(x86_lines)
    return (
        "unset SLURM_CPU_BIND SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_LIST SLURM_CPU_BIND_VERBOSE\n"
        "\n"
        "ARCH=$(uname -m)\n"
        f'if [[ "$ARCH" == "aarch64" ]]; then\n{arm_block}\n'
        f'elif [[ "$ARCH" == "x86_64" ]]; then\n{x86_block}\n'
        "else\n"
        '    echo "Unknown architecture: $ARCH" >&2\n'
        "    exit 1\n"
        "fi"
    )


def _render_env_file_resolution(launch_args: LaunchArgs) -> str:
    """Resolve an ``{arch}`` placeholder in the env toml's image path.

    CI builds each image natively per arch and writes ``<image>-arm64.sqsh`` /
    ``<image>-amd64.sqsh``. A single env toml has to serve both clusters, and
    the launcher never knows the target arch — it is only known on the node,
    from ``uname -m``. So substitute here, on the batch host, and hand srun the
    resolved copy.

    Env files with no placeholder are passed through untouched, so a pinned
    path (``...-arm64.sqsh``) keeps working.
    """
    env = launch_args.environment
    return (
        f'SML_ENV_FILE="{env}"\n'
        'if grep -q "{arch}" "$SML_ENV_FILE"; then\n'
        # Absolute, and in the job's working dir. Two constraints:
        #  - pyxis treats an --environment value with no "/" in it as an EDF
        #    *name*: it appends ".toml" and searches ~/.edf and the site EDF
        #    dir, never the working directory.
        #  - the source toml may be the read-only packaged asset (the local
        #    SLURM launcher passes it straight through), so don't write beside
        #    it. $PWD already holds the job's logs/ tree.
        '    SML_RESOLVED_ENV="${PWD}/env_resolved_${SLURM_JOB_ID}_${SML_ARCH}.toml"\n'
        '    sed "s|{arch}|${SML_ARCH}|g" "$SML_ENV_FILE" > "$SML_RESOLVED_ENV"\n'
        '    SML_ENV_FILE="$SML_RESOLVED_ENV"\n'
        '    echo "Resolved env file for ${SML_ARCH}: $SML_ENV_FILE"\n'
        "fi\n"
        "\n"
        "# A missing image is otherwise reported by pyxis as an opaque failure\n"
        "# deep inside srun; fail here with the path that was actually wanted.\n"
        'SML_IMAGE=$(sed -n \'s|^ *image *= *"\\(/[^"]*\\)".*|\\1|p\' "$SML_ENV_FILE" | head -1)\n'
        'if [[ -n "$SML_IMAGE" && ! -e "$SML_IMAGE" ]]; then\n'
        '    echo "Container image not found: $SML_IMAGE" >&2\n'
        '    echo "  (from env file $SML_ENV_FILE, arch ${SML_ARCH})" >&2\n'
        "    exit 1\n"
        "fi"
    )


def _render_pyxis_setup(env: PyxisEnvironment) -> str:
    # {arch} in the image path is resolved per node arch, like the EDF path.
    image = shell_double_quote(env.image).replace("{arch}", "${SML_ARCH}")
    lines = [
        "# Stock pyxis (no CSCS EDF plugin): the env toml is translated into",
        "# --container-* flags on each srun. Its [env] is exported here and",
        "# passed into the containers with --container-env.",
        f"SML_IMAGE={image}",
        'if [[ "$SML_IMAGE" == /* && ! -e "$SML_IMAGE" ]]; then',
        '    echo "Container image not found: $SML_IMAGE (arch ${SML_ARCH})" >&2',
        "    exit 1",
        "fi",
    ]
    lines += [f"export {key}={shell_double_quote(value)}" for key, value in env.env.items()]
    if env.mounts:
        lines.append(f"SML_CONTAINER_MOUNTS={shell_double_quote(','.join(env.container_mounts()))}")
    return "\n".join(lines)


def _render_container_flags(launch_args: LaunchArgs) -> str:
    """Container flags for an srun that runs a rank/router script.

    RANKS_DIR is bound into the container so the script (on the host's shared
    FS) is visible inside it. Attached per-srun rather than via the env toml's
    static mount list, which is being narrowed and read-only-ed.
    """
    if launch_args.container_runtime == CONTAINER_RUNTIME_PYXIS:
        env = PyxisEnvironment.from_toml(launch_args.environment)
        mounts = "$RANKS_DIR:$RANKS_DIR" + (",$SML_CONTAINER_MOUNTS" if env.mounts else "")
        flags = (
            '    --container-image="$SML_IMAGE" \\\n'
            "    --container-writable \\\n"
            f'    --container-mounts="{mounts}" \\\n'
        )
        if env.workdir:
            flags += f"    --container-workdir={shell_double_quote(env.workdir)} \\\n"
        if env.env:
            # Without this the image's own value wins for any variable it sets.
            flags += f"    --container-env={','.join(env.env)} \\\n"
        return flags
    return (
        "    --container-writable \\\n"
        '    --container-mounts="$RANKS_DIR:$RANKS_DIR" \\\n'
        '    --environment="${SML_ENV_FILE}" \\\n'
    )


def _render_node_mapping() -> str:
    return (
        'mapfile -t nodes < <(scontrol show hostnames "$SLURM_NODELIST")\n'
        "TOTAL_NODES=${#nodes[@]}\n"
        "\n"
        'echo "Total nodes allocated: $TOTAL_NODES"\n'
        'for i in "${!nodes[@]}"; do\n'
        '    echo "Node $i: ${nodes[$i]}"\n'
        "done"
    )


def _render_replica_head_ip_discovery(replicas: int, nodes_per_replica: int) -> str:
    blocks = []
    for r in range(replicas):
        start_node = r * nodes_per_replica
        blocks.append(
            f"# ── replica {r} head IP ─────────────────────────────────────────────\n"
            f"replica_{r}_head_node=${{nodes[{start_node}]}}\n"
            f'replica_{r}_head_ip=$(srun --nodes=1 --ntasks=1 -w "$replica_{r}_head_node" hostname -i)\n'
            f'if [[ -z "$replica_{r}_head_ip" ]]; then\n'
            f'    echo "Error: Could not retrieve IP for replica {r} host $replica_{r}_head_node" >&2\n'
            f"    exit 1\n"
            f"fi\n"
            f'echo "Replica {r} head IP: $replica_{r}_head_ip"'
        )
    summary_urls = " ".join(f"http://$replica_{r}_head_ip:{FRAMEWORK_PORT}" for r in range(replicas))
    blocks.append(f'echo "All replica URLs: {summary_urls}"  # NOSONAR')
    return "\n\n".join(blocks)


def _render_replica_launches(launch_args: LaunchArgs) -> str:
    topology = launch_args.topology
    npr = topology.nodes_per_replica
    container_flags = _render_container_flags(launch_args)

    def srun_call(node_index: int, script: str, args: str, comment: str, log_base: str) -> str:
        return (
            f"# {comment}\n"
            f'srun --nodes=1 --ntasks=1 --nodelist="${{nodes[{node_index}]}}" \\\n'
            f"{container_flags}"
            # Per-replica stdout/stderr (the batch script's own log.out/log.err
            # only carries the master's orchestration output).
            f'    --output="logs/${{SLURM_JOB_ID}}/{log_base}.out" \\\n'
            f'    --error="logs/${{SLURM_JOB_ID}}/{log_base}.err" \\\n'
            f'    bash "$RANKS_DIR/{script}" {args} &\n'
            # Track this srun's PID so the footer's `wait -n` exits as soon
            # as the first critical bg job dies (and the trap kills the rest).
            f"critical_pids+=($!)"
        )

    blocks = []
    for r in range(topology.replicas):
        blocks.append(
            srun_call(
                r * npr,
                "head.sh",
                f'"$replica_{r}_head_ip"',
                f"replica {r}, rank 0 (head)",
                f"replica_{r}",
            )
        )
        for k in range(1, npr):
            blocks.append(
                srun_call(
                    r * npr + k,
                    "follower.sh",
                    f'{k} "$replica_{r}_head_ip"',
                    f"replica {r}, rank {k} (follower)",
                    f"replica_{r}_node{k}",
                )
            )
    return "\n\n".join(blocks)


def _render_vmagent(launch_args: LaunchArgs) -> str:
    if launch_args.disable_metrics:
        return ""
    url = launch_args.metrics_remote_write_url
    served = launch_args.served_model_name
    fw = launch_args.framework
    dcgm_on = _dcgm_enabled(launch_args)
    batch_scrape_config = _VMAGENT_SCRAPE_CONFIG if dcgm_on else _VMAGENT_SCRAPE_CONFIG_NO_DCGM

    # Common vmagent remoteWrite labels — shared between the batch node (rank 0)
    # and per-worker invocations via `srun --overlap`.
    common_labels = (
        '        -remoteWrite.label="slurm_job_id=${SLURM_JOB_ID}" \\\n'
        f'        -remoteWrite.label="model={served}" \\\n'
        f'        -remoteWrite.label="framework={fw}" \\\n'
        '        -remoteWrite.label="user=${SLURM_JOB_USER}" \\\n'
    )

    batch_block = (
        "# vmagent runs on the batch node; pyxis containers share the host network\n"
        "# namespace so the framework API server is reachable at localhost:8080.\n"
        "# vmagent is non-critical: disowned so it's not in `wait -n`'s scope, and\n"
        "# the EXIT trap in the footer kills it when master.sh terminates so the\n"
        "# allocation can be released as soon as the framework process is gone.\n"
        'if [[ -x "$metrics_agent_bin" ]]; then\n'
    )
    if dcgm_on:
        batch_block += (
            '    if [[ -e /dev/nvidia0 && -x "$dcgm_exporter_bin" ]]; then\n'
            '        "$dcgm_exporter_bin" \\\n'
            f"            --address 0.0.0.0:{_DCGM_EXPORTER_PORT} \\\n"
            f"            -f {_DCGM_COUNTERS} \\\n"
            '            > "/tmp/dcgm-exporter-${SLURM_JOB_ID}.log" 2>&1 &\n'
            "        disown $!\n"
            "    else\n"
            '        echo "dcgm-exporter: no NVIDIA GPU or binary not found, skipping" >&2\n'
            "    fi\n"
        )
    batch_block += (
        '    "$metrics_agent_bin" \\\n'
        f"        -promscrape.config={batch_scrape_config} \\\n"
        f'        -remoteWrite.url="{url}" \\\n'
        f"{common_labels}"
        '        -remoteWrite.label="node=$(hostname)" \\\n'
        '        "-remoteWrite.tmpDataPath=/tmp/vmagent-data-${SLURM_JOB_ID}" \\\n'
        '        > "/tmp/vmagent-${SLURM_JOB_ID}.log" 2>&1 &\n'
        "    vmagent_pid=$!\n"
        '    disown "$vmagent_pid"\n'
        "else\n"
        '    echo "metrics: $metrics_agent_bin not found, skipping push" >&2\n'
        "fi"
    )

    if not dcgm_on or launch_args.total_nodes <= 1:
        return batch_block

    # Per-worker dcgm + vmagent. The batch node (index 0) already runs both
    # directly; remaining nodes need an `srun --overlap` so the exporter
    # publishes GPU telemetry from each compute node and vmagent ships it.
    # ${dcgm_exporter_bin} / ${metrics_agent_bin} are master-shell vars (set by
    # arch detection) so they're expanded here at submission time; SLURM_*
    # and $(hostname) are deferred to the worker via \$ / \"..\$..\".
    worker_block = (
        'for i in "${!nodes[@]}"; do\n'
        '    if [[ "$i" -eq 0 ]]; then continue; fi\n'
        '    node="${nodes[$i]}"\n'
        '    srun --nodes=1 --ntasks=1 --nodelist="$node" --overlap \\\n'
        f'        bash -c "\n'
        f'            if [[ -e /dev/nvidia0 && -x \\"${{dcgm_exporter_bin}}\\" ]]; then\n'
        f'                \\"${{dcgm_exporter_bin}}\\" \\\n'
        f"                    --address 0.0.0.0:{_DCGM_EXPORTER_PORT} \\\n"
        f"                    -f {_DCGM_COUNTERS} \\\n"
        f"                    > /tmp/dcgm-exporter-\\${{SLURM_JOB_ID}}.log 2>&1 &\n"
        f'                \\"${{metrics_agent_bin}}\\" \\\n'
        f"                    -promscrape.config={_VMAGENT_SCRAPE_CONFIG_DCGM_ONLY} \\\n"
        f'                    -remoteWrite.url=\\"{url}\\" \\\n'
        f'                    -remoteWrite.label=\\"slurm_job_id=\\${{SLURM_JOB_ID}}\\" \\\n'
        f'                    -remoteWrite.label=\\"model={served}\\" \\\n'
        f'                    -remoteWrite.label=\\"framework={fw}\\" \\\n'
        f'                    -remoteWrite.label=\\"user=\\${{SLURM_JOB_USER}}\\" \\\n'
        f'                    -remoteWrite.label=\\"node=\\$(hostname)\\" \\\n'
        f"                    -remoteWrite.tmpDataPath=/tmp/vmagent-data-\\${{SLURM_JOB_ID}} \\\n"
        f"                    > /tmp/vmagent-\\${{SLURM_JOB_ID}}.log 2>&1 &\n"
        f"                wait\n"
        f"            else\n"
        f'                echo \\"dcgm-exporter: no NVIDIA GPU or binary not found on \\$(hostname), skipping\\" >&2\n'
        f"            fi\n"
        f'        " &\n'
        f"    disown $!\n"
        f"done"
    )
    return f"{batch_block}\n\n{worker_block}"


def _render_health_checker(launch_args: LaunchArgs) -> str:
    topology = launch_args.topology
    npr = topology.nodes_per_replica
    # Parallel whitespace-separated lists of each replica's head IP (set by the
    # discovery step above) and head node name (for the per-node /v1/self query).
    replica_ips = " ".join(f"$replica_{r}_head_ip" for r in range(topology.replicas))
    replica_hosts = " ".join(f"${{nodes[{r * npr}]}}" for r in range(topology.replicas))
    log_dir = "logs/${SLURM_JOB_ID}"
    report_path = f"{log_dir}/replica_health.json"
    checker_path = "$RANKS_DIR/replica_health_checker.py"
    checker_log = f"{log_dir}/replica_health_checker.log"
    # In a consecutive chain, this job hands over from its predecessor: once all
    # replicas here are healthy, the checker cancels that predecessor so the old
    # allocation is released. Empty (the default) disables the handover cancel.
    previous_job_id = launch_args.previous_job_id if launch_args.previous_job_id is not None else ""
    return (
        "# ── replica health checker ───────────────────────────────────────────────\n"
        "# Background loop on the batch node (it shares the job's internal network),\n"
        "# probing each replica's framework /health directly and writing an atomic\n"
        "# JSON report the CLI reads. Non-critical: disowned (out of `wait -n`'s\n"
        "# scope) and killed by the EXIT trap when master.sh ends. mkdir + the\n"
        "# python3 guard make startup robust and leave a breadcrumb in the job log.\n"
        f'mkdir -p "{log_dir}"\n'
        f"cat > \"{checker_path}\" <<'{_HEALTH_CHECKER_HEREDOC}'\n"
        f"{_HEALTH_CHECKER_TEXT.rstrip()}\n"
        f"{_HEALTH_CHECKER_HEREDOC}\n"
        "if command -v python3 >/dev/null 2>&1; then\n"
        f'    SML_HEALTH_REPORT_PATH="{report_path}" \\\n'
        f"        SML_HEALTH_FRAMEWORK_PORT={FRAMEWORK_PORT} \\\n"
        f"        SML_HEALTH_OPENTELA_PORT={0 if launch_args.opentela_gateway else _OPENTELA_HTTP_PORT} \\\n"
        f"        SML_HEALTH_INTERVAL={_HEALTH_INTERVAL_SECONDS} \\\n"
        f"        SML_HEALTH_TIMEOUT={_HEALTH_TIMEOUT_SECONDS} \\\n"
        f"        SML_HEALTH_NODES_PER_REPLICA={npr} \\\n"
        f'        SML_HEALTH_REPLICA_IPS="{replica_ips}" \\\n'
        f'        SML_HEALTH_REPLICA_HOSTS="{replica_hosts}" \\\n'
        f'        SML_HEALTH_PREVIOUS_JOB_ID="{previous_job_id}" \\\n'
        f'        python3 "{checker_path}" > "{checker_log}" 2>&1 &\n'
        "    health_checker_pid=$!\n"
        '    disown "$health_checker_pid"\n'
        f'    echo "Replica health checker started (pid $health_checker_pid) -> {report_path}"\n'
        "else\n"
        '    echo "python3 not found on the batch node; replica health checker disabled." >&2\n'
        "fi"
    )


def _render_router_launch(launch_args: LaunchArgs) -> str:
    topology = launch_args.topology
    if not _fronted_by_router(launch_args):
        return ""
    # Pass all replica head IPs to router.sh as positional args.
    ip_args = " ".join(f'"$replica_{r}_head_ip"' for r in range(topology.replicas))
    return (
        "# ── router ─────────────────────────────────────────────────────────────\n"
        'router_host_node="${nodes[0]}"\n'
        'router_host_ip="$replica_0_head_ip"\n'
        'srun --nodes=1 --ntasks=1 --nodelist="$router_host_node" \\\n'
        f"{_render_container_flags(launch_args)}"
        "    --overlap \\\n"
        '    --output="logs/${SLURM_JOB_ID}/router.out" \\\n'
        '    --error="logs/${SLURM_JOB_ID}/router.err" \\\n'
        f'    bash "$RANKS_DIR/router.sh" {ip_args} &\n'
        "critical_pids+=($!)\n"
        "\n"
        "echo\n"
        f'echo "Router URL: http://$router_host_ip:{SGLANG_ROUTER_PORT}"  # NOSONAR'
    )


def _render_footer() -> str:
    return (
        "echo\n"
        'echo "To connect to the host node:"\n'
        'echo "srun --jobid $SLURM_JOB_ID -w ${nodes[0]} --overlap --pty bash"\n'
        "\n"
        "echo\n"
        'echo "Make sure to cancel the job at the end:"\n'
        'echo "scancel $SLURM_JOB_ID"\n'
        "\n"
        # Tear down as soon as the first critical bg job (head / follower /
        # router srun) exits. A healthy launch keeps those running until the
        # SLURM time limit; any exit means the inference server is gone, so
        # vmagent has nothing to scrape and SLURM should release the nodes.
        "cleanup() {\n"
        '    if [[ -n "$vmagent_pid" ]]; then\n'
        '        kill "$vmagent_pid" 2>/dev/null || true\n'
        "    fi\n"
        '    if [[ -n "$health_checker_pid" ]]; then\n'
        '        kill "$health_checker_pid" 2>/dev/null || true\n'
        "    fi\n"
        "    if (( ${#critical_pids[@]} > 0 )); then\n"
        '        kill "${critical_pids[@]}" 2>/dev/null || true\n'
        "    fi\n"
        "}\n"
        "trap cleanup EXIT\n"
        "trap 'exit 143' TERM\n"
        "trap 'exit 130' INT\n"
        "\n"
        "rc=0\n"
        "wait -n || rc=$?\n"
        'echo "Master finished at $(date) with code $rc"\n'
        'exit "$rc"'
    )


MASTER_FILENAME = "master.sh"


def _render_self_extracting_ranks(rank_scripts: dict[str, str]) -> str:
    blocks = [
        "# Self-extract rank scripts: this master.sh was submitted standalone\n"
        "# (no sibling files), so we materialise the rank scripts in the\n"
        "# launcher's working directory, which the job runs from (shared FS,\n"
        "# visible to all compute nodes), at job start time. The\n"
        "# single-quoted heredoc keeps each body literal.",
        'RANKS_DIR="$PWD/job-${SLURM_JOB_ID}"',
        'mkdir -p "$RANKS_DIR"',
    ]
    for filename, content in rank_scripts.items():
        delim = f"__SML_{filename.replace('.sh', '').upper()}_EOF__"
        blocks.append(f"cat > \"$RANKS_DIR/{filename}\" <<'{delim}'\n{content.rstrip()}\n{delim}")
        blocks.append(f'chmod +x "$RANKS_DIR/{filename}"')
    return "\n\n".join(blocks)


def render_master(launch_args: LaunchArgs) -> str:
    sections: list[str] = [
        "# shellcheck shell=bash",
        "set -euo pipefail",
        # Lifecycle tracking. critical_pids collects the head / follower /
        # router srun PIDs; the footer's `wait -n` exits as soon as the first
        # one dies. vmagent_pid (if metrics are enabled) is held separately
        # so it stays out of `wait -n`'s scope but is still killed by the
        # EXIT trap. Initialised here so `set -u` is happy even when no
        # vmagent is rendered, or if cleanup runs before launches start.
        'critical_pids=()\nvmagent_pid=""\nhealth_checker_pid=""',
        _render_self_extracting_ranks(render_rank_scripts(launch_args)),
    ]

    telemetry = _render_telemetry(launch_args)
    if telemetry:
        sections.append(telemetry)

    sections.append(_render_arch_detection(launch_args))
    if launch_args.container_runtime == CONTAINER_RUNTIME_PYXIS:
        sections.append(_render_pyxis_setup(PyxisEnvironment.from_toml(launch_args.environment)))
    else:
        sections.append(_render_env_file_resolution(launch_args))
    sections.append(_render_node_mapping())

    topology = launch_args.topology
    sections.append(_render_replica_head_ip_discovery(topology.replicas, topology.nodes_per_replica))

    sections.append(_render_replica_launches(launch_args))

    vmagent = _render_vmagent(launch_args)
    if vmagent:
        sections.append(vmagent)

    sections.append(_render_health_checker(launch_args))

    router_launch = _render_router_launch(launch_args)
    if router_launch:
        sections.append(router_launch)

    sections.append(_render_footer())
    return "\n\n".join(sections) + "\n"


def render_rank_scripts(launch_args: LaunchArgs) -> dict[str, str]:
    framework = _make_framework(launch_args.framework)
    npr = launch_args.topology.nodes_per_replica

    scripts: dict[str, str] = {}

    if framework.name == "sglang":
        scripts["head.sh"] = _render_sglang_head(launch_args, framework)
        if npr > 1:
            scripts["follower.sh"] = _render_sglang_follower(launch_args, framework)
    elif framework.name == "vllm":
        scripts["head.sh"] = _render_vllm_head(launch_args, framework)
        if npr > 1:
            scripts["follower.sh"] = _render_vllm_follower(launch_args, framework)

    if _fronted_by_router(launch_args):
        scripts["router.sh"] = _render_router(launch_args)

    return scripts


def render_all(launch_args: LaunchArgs) -> dict[str, str]:
    out = {MASTER_FILENAME: render_master(launch_args)}
    out.update(render_rank_scripts(launch_args))
    return out
