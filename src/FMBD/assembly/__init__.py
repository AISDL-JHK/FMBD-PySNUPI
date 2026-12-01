"""Optional aqueous self-assembly orchestration on the public FMBD API.

Importing this module requires only the base NumPy/Torch dependencies.
The preset CuPy/CUDA backend is initialized only when explicitly constructed.
"""
from .config import AssemblyOptions, BindingSite, DockingRule
from .potentials import PotentialInteraction, PotentialGeometry, MorsePairPotential
from .simulation import AssemblySimulation, AssemblyStepResult
from .state import RigidCluster, make_cluster

__all__ = ['AssemblyOptions','BindingSite','DockingRule','PotentialInteraction',
           'PotentialGeometry','MorsePairPotential','AssemblySimulation',
           'AssemblyStepResult','RigidCluster','make_cluster',
           'AcceleratedAssemblySimulation','CampaignAssemblySimulation','initialize_campaign_cuda','campaign_preset']


def __getattr__(name):
    if name in ('AcceleratedAssemblySimulation','CampaignAssemblySimulation','initialize_campaign_cuda','campaign_preset'):
        from . import campaign
        return getattr(campaign,name)
    raise AttributeError(name)
