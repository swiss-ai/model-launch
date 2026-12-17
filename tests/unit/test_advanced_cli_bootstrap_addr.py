from swiss_ai_model_launch.cli.main import (
    _build_parser,
    build_launch_args_from_advanced,
)
from swiss_ai_model_launch.launchers import FirecRESTLauncher
from swiss_ai_model_launch.launchers.framework import OPENTELA_GATEWAY_DEV


def _minimal_advanced_args(*extra: str):
    parser = _build_parser()
    tokens = [
        "advanced",
        "--system",
        "clariden",
        "--partition",
        "normal",
        "--framework",
        "sglang",
        "--environment",
        "/path/to/env.toml",
        "--framework-args",
        "--served-model-name vendor/model-abc",
        *extra,
    ]
    return parser.parse_args(tokens)


def test_advanced_default_leaves_bootstrap_addr_unset():
    args = _minimal_advanced_args()
    la = build_launch_args_from_advanced(args, username="alice", account="proj01", partition="normal")
    assert la.opentela_bootstrap_addr is None


def test_advanced_default_leaves_gateway_unset():
    args = _minimal_advanced_args()
    la = build_launch_args_from_advanced(args, username="alice", account="proj01", partition="normal")
    assert la.opentela_gateway is None


def test_advanced_dev_flag_selects_the_v2_dev_gateway():
    args = _minimal_advanced_args("--dev")
    la = build_launch_args_from_advanced(args, username="alice", account="proj01", partition="normal")
    assert la.opentela_gateway == OPENTELA_GATEWAY_DEV
    assert la.opentela_bootstrap_addr is None


def test_advanced_router_defaults_to_opentela():
    # Default routing strategy is OpenTela (mesh load-balancing) -> no SGLang router.
    args = _minimal_advanced_args()
    assert args.router == "opentela"
    la = build_launch_args_from_advanced(args, username="alice", account="proj01", partition="normal")
    assert la.router == "opentela"


def test_advanced_router_sglang_enables_router():
    args = _minimal_advanced_args("--router", "sglang")
    la = build_launch_args_from_advanced(args, username="alice", account="proj01", partition="normal")
    assert la.router == "sglang"


def test_advanced_router_is_case_insensitive():
    args = _minimal_advanced_args("--router", "SgLaNg")
    la = build_launch_args_from_advanced(args, username="alice", account="proj01", partition="normal")
    assert la.router == "sglang"


def test_advanced_explicit_addr_overrides_dev():
    custom = "/ip4/10.0.0.42/tcp/43905/p2p/QmCustomPeerXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
    args = _minimal_advanced_args("--dev", "--opentela-bootstrap-addr", custom)
    la = build_launch_args_from_advanced(args, username="alice", account="proj01", partition="normal")
    assert la.opentela_bootstrap_addr == custom
    # An explicit v1 peer wins: the job joins that mesh, not the v2 gateway.
    assert la.opentela_gateway is None


def test_advanced_account_is_parsed():
    args = _minimal_advanced_args("--account", "proj99")
    assert args.account == "proj99"


def test_preconfigured_account_is_parsed():
    parser = _build_parser()
    args = parser.parse_args(
        [
            "preconfigured",
            "--system",
            "clariden",
            "--partition",
            "normal",
            "--account",
            "proj99",
            "--model",
            "vendor/model-abc",
            "--framework",
            "sglang",
            "--replicas",
            "1",
            "--router",
            "opentela",
            "--time",
            "02:00:00",
        ]
    )
    assert args.account == "proj99"


async def test_firecrest_from_client_uses_account():
    class FakeClient:
        async def userinfo(self, system_name):
            return {"user": {"name": "user"}, "group": {"name": "default"}}

    launcher = await FirecRESTLauncher.from_client(
        client=FakeClient(),
        system_name="clariden",
        partition="normal",
        account="proj99",
    )

    assert launcher.account == "proj99"
