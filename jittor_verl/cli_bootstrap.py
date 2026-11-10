"""Finish owned patches after the official CLI has initialized the verl root.

When verl imports torch first, Jittor discovers this adapter while verl has no
__version__ yet. The official verl.plugins hook runs after that assignment.
Native PyTorch processes remain untouched and never import Jittor here.
"""
import sys


def activate():
    frontend = sys.modules.get('torch')
    if frontend is None or sys.modules.get('jittor') is None:
        return False
    from jittor.compat.torch import namespace_owner
    if namespace_owner(frontend) is None:
        return False
    from jittor.compat.module_patcher import install_module_patches
    install_module_patches(load_entry_points=True, entry_point_names=('jittor_verl',))
    return True


activate()
