import numpy as np
import warnings
from scipy.interpolate import RectBivariateSpline

class FluxSpline:
    
    """
    Atmospheric flux interpolator
    
    Spline is constructed in:
        - log10(Energy)
        - log10(Flux)
        
    Parameters
    ----------
    spline: Precalculated spline on log10(energy) and coszenith
    
    Examples
    --------
    obj=FluxSpline
    
    Notes
    -----
    Input energy is assumed to be in GeV
    """
    
    def __init__(self, spline):
        self.spline = spline

    def __call__(self, energy, coszen):
        
        """
        Evaluate the flux for given energy and coszenith.
        
        Parameters
        ----------
        energy: float or ndarray
                Neutrino energy in GeV
                
        coszen: float or ndarray
                Cosine of zenith angle
                
        Returns
        -------
        float or ndarray Interpolated flux value
        """

        val = self.spline(
            np.log10(energy),
            coszen,
            grid=True
        )

        return np.squeeze(10**val)
    

def build_spline(energy, coszen, flux):
    
    """
    Constructing 2D spline for atm. neutrino flux interpolation
    
    Parameters
    ----------
    energy: ndarray, Neutrino energy in GeV
    coszen: ndarray, Neutrino cosine zenith
    flux: ndarray, Neutrino flux in (m^2 sec sr GeV)^-1
    
    Returns
    -------
    FluxSpline: Callable interpolator object.

    Notes
    -----
    Interpolation is performed in:
        - log10(energy)
        - log10(flux)

    Cubic spline interpolation is used
    in both dimensions.
        
    """

    coszen = coszen[::-1]
    
    flux = flux[:, ::-1] # reverse coszen axis in flux to match reversed coszen array

    # Guard against non-positive flux values before taking log10
    if np.any(flux <= 0):
        warnings.warn(
            "Non-positive flux values detected; replacing with tiny positive values.",
            RuntimeWarning,
        )
        tiny = np.finfo(float).tiny
        flux = np.where(flux <= 0, tiny, flux)

    loge = np.log10(energy)
    logflux = np.log10(flux)

    spline = RectBivariateSpline(
        loge,
        coszen,
        logflux,
        kx=3,
        ky=3
    )

    return FluxSpline(spline)

if __name__ == "__main__":
    import h5py as h5 # type: ignore

    with h5.File("HondaatmFlux.h5", "r") as f:
        energy = f["ino/min/mnt/energy"][:]
        coszen = f["ino/min/mnt/coszen"][:]
        flux = f["ino/min/mnt/numu"][:]

    interp = build_spline(energy, coszen, flux)
    
    energy = np.array([10.0, 20.0])
    cos_zenith = np.linspace(-1, 1, 100)

    phi = interp(energy, cos_zenith)

    print(phi)