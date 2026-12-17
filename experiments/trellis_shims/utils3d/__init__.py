"""Import-time stub: TRELLIS imports `utils3d` at module level (and uses it in annotations), but the geometry-only probe never calls it.
Attribute access returns more stubs; calling one raises."""


class _Stub:
    def __init__(self, path):
        self._path = path

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return _Stub(f'{self._path}.{name}')

    def __call__(self, *args, **kwargs):
        raise ImportError(f'`{self._path}` is a stub in the geometry-only TRELLIS probe environment')


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    return _Stub(f'utils3d.{name}')
