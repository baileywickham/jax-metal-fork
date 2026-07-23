"""JAX plugin loader: Apple jax-metal behind a PJRT compatibility shim.

Registers ``pjrt_plugin_metal_shim.dylib`` (built from ``shim/`` in this
repo) as the METAL backend. The shim dlopens Apple's closed-source
``pjrt_plugin_metal_14.dylib`` and papers over the API drift between the
2024-era plugin and current jaxlib. See the repo README for details.

Apple's dylib is looked up in this order:
  1. ``$JAX_METAL_FORK_PLUGIN_PATH`` (explicit path to the dylib)
  2. an installed ``jax-metal`` pip package (not recommended — see README)
  3. ``~/.cache/jax-metal-fork/`` — downloaded once from PyPI (official
     ``jax_metal-0.1.1`` wheel) and cached
"""

import importlib.util
import io
import json
import os
import pathlib
import sys
import urllib.request
import warnings
import zipfile

_WHEEL_PROJECT = "jax-metal"
_WHEEL_VERSION = "0.1.1"
_DYLIB_MEMBER = "jax_plugins/metal_plugin/pjrt_plugin_metal_14.dylib"
_CACHE_DIR = pathlib.Path.home() / ".cache" / "jax-metal-fork"


def _download_apple_plugin() -> str:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = _CACHE_DIR / "pjrt_plugin_metal_14.dylib"
    if target.exists():
        return str(target)
    with urllib.request.urlopen(
            f"https://pypi.org/pypi/{_WHEEL_PROJECT}/json") as r:
        meta = json.load(r)
    url = next(f["url"] for f in meta["releases"][_WHEEL_VERSION]
               if f["filename"].endswith(".whl") and "arm64" in f["filename"])
    print(f"jax-metal-fork: downloading Apple Metal plugin from {url} "
          f"(~50 MB, once)", file=sys.stderr)
    with urllib.request.urlopen(url) as r:
        wheel_bytes = r.read()
    with zipfile.ZipFile(io.BytesIO(wheel_bytes)) as z:
        data = z.read(_DYLIB_MEMBER)
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.rename(target)
    return str(target)


def _find_apple_plugin() -> str:
    explicit = os.environ.get("JAX_METAL_FORK_PLUGIN_PATH")
    if explicit:
        return explicit
    spec = importlib.util.find_spec("jax_plugins.metal_plugin")
    if spec is not None and spec.origin is not None:
        warnings.warn(
            "jax-metal-fork: the original jax-metal package is installed and "
            "will also try to register the METAL backend, which fails on "
            "current JAX. `pip uninstall jax-metal` is recommended; reusing "
            "its dylib for now.")
        return str(pathlib.Path(spec.origin).parent /
                   "pjrt_plugin_metal_14.dylib")
    return _download_apple_plugin()


def initialize():
    if sys.platform != "darwin":
        return
    shim = pathlib.Path(__file__).resolve().parent / "pjrt_plugin_metal_shim.dylib"
    if not shim.exists():
        warnings.warn(f"jax-metal-fork: shim dylib missing at {shim}; "
                      "was the package built with clang available?")
        return
    os.environ["JAX_METAL_SHIM_REAL_PLUGIN"] = _find_apple_plugin()
    os.environ.setdefault("ENABLE_PJRT_COMPATIBILITY", "1")

    # The 2024-era plugin cannot parse modules that carry Shardy (`sdy`)
    # dialect attributes, which current JAX emits by default.
    from jax._src import config as jax_config
    jax_config.config.update("jax_use_shardy_partitioner", False)

    import jax._src.xla_bridge as xb
    xb.register_plugin("METAL", priority=500, library_path=str(shim))


def version() -> str:
    return "0.1.0"
