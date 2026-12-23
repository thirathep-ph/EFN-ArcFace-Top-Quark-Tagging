"""
arcefn physics and plotting utilities.
"""
__all__ = [
    'compute_features', 'get_lund_coordinates', 'print_feature_stats',
    'plot_latent_space', 'plot_performance', 'plot_representative_jet',
    'plot_lund_plane', 'plot_training_results', 'plot_decision_boundary',
    'plot_feature_distributions', 'plot_physics_correlations',
]

_PHYSICS = {'compute_features', 'get_lund_coordinates', 'print_feature_stats'}


def __getattr__(name):
    # Lazy submodule imports: eager plotting imports pull fastjet/seaborn
    # into every `arcefn.utils.*` import (e.g. paths-only consumers).
    if name in _PHYSICS:
        from . import physics as _m
        return getattr(_m, name)
    if name in __all__:
        from . import plotting as _m
        return getattr(_m, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
