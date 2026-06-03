import h5py as h5

from .flux_interpolater import build_spline

class HondaFlux:
    
    def __init__(self, filename):

        self.filename = filename

        self.cache = {}
        
        self.sys = {
            "spectral_index": 0.0,
            "zenith_tilt": 0.0,
            "nue_numu_ratio": 0.0,
            "nu_nubar_ratio": 0.0,
        }
        
        self.flux_config = {
            "location": "None",
            "solar": "solmin",
            "shield_key": False,
        }

        self.pivot_energy = 25.0  # GeV
        
    def _load_spline(self, location, solar, shield_key, flavor, azimuth=None):

        key = (location, solar, shield_key, flavor, azimuth is not None)
        
        if key in self.cache:

            return self.cache[key]
        
        with h5.File(self.filename, "r") as f:
            table = "3d" if azimuth is not None else "2d"
            base = f"{table}/{location}/{solar}/{shield_key}"

            try:
                energy = f[f"{base}/energy"][:]
                coszen = f[f"{base}/coszen"][:]
                flux = f[f"{base}/{flavor}"][:]
                azimuth_grid = f[f"{base}/azimuth"][:] if azimuth is not None else None
            except KeyError as exc:
                raise ValueError(
                    f"No {table} flux table available for location={location}, solar={solar}, shield_key={shield_key}"
                ) from exc

            spline = build_spline(energy, coszen, flux, azimuth=azimuth_grid)
            
            self.cache[key] = spline
            
        return spline
    
    def _get_nominal_flux(self, energy, coszen, flavor, location, shield_key, solar, azimuth=None):

        spline = self._load_spline(location, solar, shield_key, flavor, azimuth=azimuth)

        if azimuth is None:
            return spline(energy, coszen)

        return spline(energy, coszen, azimuth)
    
    def _compute_sys_weight(self, energy, coszen, flavor):

        weight = 1.0

        # Spectral index shift
        if self.sys["spectral_index"] != 0.0:
            weight *= (energy / self.pivot_energy) ** self.sys["spectral_index"]

        # Zenith tilt
        if self.sys["zenith_tilt"] != 0.0:
            weight *= 1 + self.sys["zenith_tilt"] * coszen

        # Flavor ratio shifts
        if flavor in ["nue", "nuebar"]:
            weight *= 1 + self.sys["nue_numu_ratio"]
        elif flavor in ["numu", "numubar"]:
            weight *= 1 - self.sys["nue_numu_ratio"]

        # Neutrino/antineutrino ratio shifts
        if flavor in ["nue", "numu"]:
            weight *= 1 + self.sys["nu_nubar_ratio"]
        elif flavor in ["nuebar", "numubar"]:
            weight *= 1 - self.sys["nu_nubar_ratio"]

        return weight
    
    def get_flux(self, energy, coszen, flavor, location=None, shield_key=None, solar=None, azimuth=None):
        
        if location is None:
            location = self.flux_config["location"]

        if solar is None:
            solar = self.flux_config["solar"]

        if shield_key is None:
            shield_key = self.flux_config["shield_key"]

        if None in [location, solar, shield_key]:
            raise ValueError(
                "Location, solar, and shield_key must be specified either in the flux_config or as arguments"
            )
        
        nominal_flux = self._get_nominal_flux(
            energy,
            coszen,
            flavor,
            location,
            shield_key,
            solar,
            azimuth=azimuth,
        )
        
        weight = self._compute_sys_weight(energy, coszen, flavor)

        return nominal_flux * weight
    
    def set_sys(self, *args, **kwargs):

        if len(args) % 2 != 0:
            raise TypeError(
                "Positional arguments must be provided as key/value pairs"
            )

        if args:
            for idx in range(0, len(args), 2):
                key = args[idx]
                value = args[idx + 1]
                kwargs[key] = value

        for key, value in kwargs.items():

            if key not in self.sys:
                raise ValueError(f"Unknown systematic: {key}")

            self.sys[key] = value

    def reset_sys(self):

        for key in self.sys:
            self.sys[key] = 0.0

    def show_sys(self):

        return self.sys.copy()
    
    def set_flux_config(self, location=None, solar=None, shield_key=None):
        
        if location is not None:
            self.flux_config["location"] = location

        if solar is not None:
            self.flux_config["solar"] = solar

        if shield_key is not None:
            self.flux_config["shield_key"] = shield_key
