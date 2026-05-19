# fluxzilla

Lightweight atmospheric-neutrino flux interpolation utilities.

**Quick install**

Install from PyPI (when published):

```bash
pip install fluxzilla
```

To install from source for development:

```bash
git clone https://github.com/JKrishnamoorthi/fluxzilla.git
cd fluxzilla
python -m pip install -e .
```

**Dependencies**

- numpy
- scipy
- h5py

**Quick usage**

```python
from fluxzilla import get_flux, get_locations
import numpy as np

# Scalar example (use keyword args to avoid confusion)
phi = get_flux(
    energy=10.0,
    coszen=-0.4,
    flavor="numu",
    location="ino",
    shield=True,
    solar="solmin",
)

# Vectorized example: evaluate across energies
energies = np.logspace(0, 3, 50)  # GeV
coszen = -0.4
phi_vec = get_flux(
    energy=energies,
    coszen=coszen,
    flavor="numu",
    location="ino",
    shield=False,
    solar="solmax",
)

# List available locations
print(get_locations())
```

