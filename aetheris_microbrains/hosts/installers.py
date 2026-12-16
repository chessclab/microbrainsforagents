"""Dedicated installers dispatched after host alias resolution."""
from pathlib import Path


def antigravity(args, ws):
    from ..install_antigravity import install as ag_install, self_test as ag_self_test

    pd = Path(args.plugin_dir) if getattr(args, "plugin_dir", None) else None
    if args.self_test:
        return ag_self_test(workspace=ws, plugin_dir=pd)
    return ag_install(
        shadow=bool(args.shadow),
        auto_allow=bool(args.auto_allow),
        auto_approve_escalations=bool(args.auto_approve_escalations),
        use_rust_shim=bool(args.use_rust_shim),
        profile=args.profile,
        workspace=ws,
        plugin_dir=pd,
        dry_run=bool(args.dry_run),
    )


def openclaw(args, ws):
    from ..install_openclaw import install_config as oc_install, self_test as oc_self_test

    if args.self_test:
        return oc_self_test()
    return oc_install(
        profile=str(args.profile or "dev"),
        shadow=bool(args.shadow),
        auto_approve_escalations=bool(args.auto_approve_escalations),
        dry_run=bool(args.dry_run),
    )


def dsh(args, ws):
    from ..install_dsh import _print_setup, self_test as dsh_self_test

    if args.self_test:
        return dsh_self_test()
    return _print_setup()


def zcode(args, ws):
    from ..install_zcode import install as zcode_install, self_test as zcode_self_test

    if args.self_test:
        return zcode_self_test()
    return zcode_install(
        workspace=ws,
        profile=str(args.profile or "strict"),
        shadow=bool(args.shadow),
        use_rust_shim=bool(args.use_rust_shim),
        dry_run=bool(args.dry_run),
    )


def openhands(args, ws):
    from ..install_openhands import install as oh_install, self_test as oh_self_test

    if args.self_test:
        return oh_self_test()
    return oh_install(
        workspace=ws,
        profile=str(args.profile or "dev"),
        shadow=bool(args.shadow),
        use_rust_shim=bool(args.use_rust_shim),
        dry_run=bool(args.dry_run),
    )


INSTALLERS = {
    "antigravity": antigravity,
    "openclaw": openclaw,
    "dsh": dsh,
    "zcode": zcode,
    "openhands": openhands,
}
