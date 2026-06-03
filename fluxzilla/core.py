from importlib.resources import files
import numpy as np

from .manager import HondaFlux

_flux = None

def _get_flux():
    """Lazily create and return the HondaFlux singleton."""
    global _flux
    if _flux is None:
        data_path = str(files("fluxzilla.data").joinpath("HondaatmFlux.h5"))
        _flux = HondaFlux(data_path)
    return _flux

VALID_FLAVORS = ["numu", "numubar", "nue", "nuebar"]

VALID_LOCATIONS = ['kamioka', 'gransasso', 'sudbury', 'frejus',
                   'ino', 'spl', 'pythasalmi', 'homestake', 'juno']

def get_flux(energy, coszen, flavor, location, shield, solar, azimuth=None):
    
    '''
    User function to get the interpolated flux for the given info
    
    Parameters
    ----------
    - energy: Neutrino energy in GeV, (float)
    - coszen: Cosine zenith of neutrino, (float)
    - azimuth: Azimuth angle in degrees for 3D flux tables, (float or ndarray, optional)
    - flavor: Flavor of neutrino, (str)
    - location: Available neutrino facility site, (str)
    - shield: Natural shielding (Mountain), (bool)
    - solar: Solar min or Solar max
    
    Returns
    --------
    -  Interpolated atmospheric neutrino flux
    '''
    
    if np.any(np.asarray(energy) <= 0):

        raise ValueError(
            "Energy must be positive"
        )
    if np.any(np.abs(coszen) > 1):

        raise ValueError(
            "coszen must lie within [-1, 1]"
        )

    if azimuth is not None and np.any((np.asarray(azimuth) < 0) | (np.asarray(azimuth) > 360)):
        raise ValueError(
            "azimuth must lie within [0, 360]"
        )
        
    location = location.lower()
    if location not in VALID_LOCATIONS:

        raise ValueError(
            f"Unknown location '{location}'. "
            f"Allowed values are: {VALID_LOCATIONS}"    
        )
    
    shield_key = "mnt" if shield else "nomnt"
    
    solar = solar.lower()
    if solar not in ["solmin", "solmax"]:

        raise ValueError(
            f"Unknown solar condition '{solar}'. "
            "Allowed values are: ['solmin', 'solmax']"
        )
        
    # normalize flavor before validation
    if isinstance(flavor, str):
        flavor = flavor.lower()

    if flavor not in VALID_FLAVORS:
        raise ValueError(
            f"Unknown flavor '{flavor}'. "
            f"Allowed values are: {VALID_FLAVORS}"
        )

    return _get_flux().get_flux(
        energy=energy,
        coszen=coszen,
        flavor=flavor,
        location=location,
        shield_key=shield_key,
        solar=solar,
        azimuth=azimuth,
    )
    
def get_locations():
    
    '''
    Available locations
    '''
    
    return VALID_LOCATIONS


def set_sys(*args, **kwargs):

    '''
    Set one or more systematic parameters on the shared flux manager.
    '''

    _get_flux().set_sys(*args, **kwargs)


def reset_sys():

    '''
    Reset all systematic parameters to their nominal values.
    '''

    _get_flux().reset_sys()


def show_sys():

    '''
    Return the currently configured systematic parameters.
    '''

    return _get_flux().show_sys()

def set_flux_config(location=None, solar=None, shield_key=None):

    '''
    Set default flux configuration parameters on the shared flux manager.
    These parameters will be used for any get_flux calls where the corresponding
    arguments are not explicitly provided.
    '''

    _get_flux().set_flux_config(location=location, solar=solar, shield_key=shield_key)
 
