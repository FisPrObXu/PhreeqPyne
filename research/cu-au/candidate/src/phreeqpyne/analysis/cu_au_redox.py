"""Element-based electron equivalents in the closed Stage 10 inventory.

Choose Na(+I), K(+I), Cl(-I), P(+V), Cu(+II), Fe(+III), S(+VI),
Au(+III), H(+I), O(-II), N(-III) and the acetate moiety (-I).
The choice fixes an accounting origin, not the valence of any simulated ion.
Positive differences from the net charge measure reducing equivalents.
"""
import math
from ..particle.verification import require
from .vessel_balance import SOURCE, complete_atoms

BASIS = dict(Na=1, Cl=-1, K=1, P=5, Cu=2, Fe=3, S=6, Au=3,
             H=1, O=-2, N=-3, Acetate=-1)
# C has reference oxidation state zero. One C2H5NS contributes 5-3+6 = 8.
TAA_EQ = 8
SOLID_EQ = dict(Hematite=0, Pyrite=15, Chalcopyrite_alpha=17, Bornite_alpha=37,
                Magnetite=1, Chalcocite_alpha=10, Au_element=3, Cu_element=2)


def equivalent(amounts, charge):
    """Moles of reducing equivalents. Charge is mol of net positive charge."""
    require(set(amounts)==set(BASIS) and math.isfinite(charge)
            and all(math.isfinite(x) for x in amounts.values()),"invalid redox components")
    return math.fsum([w*amounts[k] for k,w in BASIS.items()]+[-charge])


def physical_equivalent(amounts, remaining, charge):
    """Independent expansion of acetate and the entire unreacted TAA reservoir."""
    atoms=complete_atoms(amounts,remaining)
    return math.fsum([BASIS.get(k,0)*v for k,v in atoms.items()]+[-charge])


def source_equivalent():
    return equivalent({k:SOURCE.get(k,0) for k in BASIS},0)
