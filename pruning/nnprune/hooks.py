from contextlib import contextmanager, ExitStack


@contextmanager
def capture_inputs(modules, consume):
    """Observe named modules' input tensors, removing every hook even when a forward fails."""
    with ExitStack() as hooks:
        for name, module in modules.items():
            handle = module.register_forward_pre_hook(lambda _module, args, key=name: consume(key, args[0]))
            hooks.callback(handle.remove)
        yield
