import importlib.machinery
import importlib.util
from pathlib import Path
import sys


def _install():
    here = Path(__file__).resolve().parent
    source = here.parents[1] / "compiler/mesh_compiler/no_numpy_guard.py"
    spec = importlib.util.spec_from_file_location("_mesh_no_numpy_guard", source)
    guard = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = guard
    spec.loader.exec_module(guard)
    guard.install_no_numpy_guard()
    paths = [p for p in sys.path if Path(p).resolve() != here]
    chained = importlib.machinery.PathFinder.find_spec(__name__, paths)
    if chained and chained.loader:
        module = importlib.util.module_from_spec(chained)
        sys.modules[__name__] = module
        chained.loader.exec_module(module)


_install()
