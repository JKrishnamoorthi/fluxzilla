import h5py as h5
import numpy as np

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

    def _normalize_pair(self, in1, in2, ratio_scale):

        in1 = np.asarray(in1, dtype=float)
        in2 = np.asarray(in2, dtype=float)

        if np.all(in1 == 0.0) and np.all(in2 == 0.0):
            return np.zeros_like(in1), np.zeros_like(in2)

        orig_ratio = np.divide(
            in1,
            in2,
            out=np.ones_like(in1, dtype=float),
            where=in2 != 0,
        )
        orig_sum = in1 + in2
        new = orig_sum / (1.0 + ratio_scale * orig_ratio)
        out1 = ratio_scale * orig_ratio * new
        out2 = new

        return out1, out2
    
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
        
        if flavor in ["nue", "numu"] and self.sys["nue_numu_ratio"] != 0.0:
            nue_flux = self._get_nominal_flux(
                energy,
                coszen,
                "nue",
                location,
                shield_key,
                solar,
                azimuth=azimuth,
            ) * self._compute_sys_weight(energy, coszen, "nue")
            numu_flux = self._get_nominal_flux(
                energy,
                coszen,
                "numu",
                location,
                shield_key,
                solar,
                azimuth=azimuth,
            ) * self._compute_sys_weight(energy, coszen, "numu")
            out1, out2 = self._normalize_pair(
                nue_flux,
                numu_flux,
                1.0 + self.sys["nue_numu_ratio"],
            )
            return out1 if flavor == "nue" else out2

        if flavor in ["nuebar", "numubar"] and self.sys["nue_numu_ratio"] != 0.0:
            nuebar_flux = self._get_nominal_flux(
                energy,
                coszen,
                "nuebar",
                location,
                shield_key,
                solar,
                azimuth=azimuth,
            ) * self._compute_sys_weight(energy, coszen, "nuebar")
            numubar_flux = self._get_nominal_flux(
                energy,
                coszen,
                "numubar",
                location,
                shield_key,
                solar,
                azimuth=azimuth,
            ) * self._compute_sys_weight(energy, coszen, "numubar")
            out1, out2 = self._normalize_pair(
                nuebar_flux,
                numubar_flux,
                1.0 + self.sys["nue_numu_ratio"],
            )
            return out1 if flavor == "nuebar" else out2

        if flavor in ["nue", "nuebar"] and self.sys["nu_nubar_ratio"] != 0.0:
            nue_flux = self._get_nominal_flux(
                energy,
                coszen,
                "nue",
                location,
                shield_key,
                solar,
                azimuth=azimuth,
            ) * self._compute_sys_weight(energy, coszen, "nue")
            nuebar_flux = self._get_nominal_flux(
                energy,
                coszen,
                "nuebar",
                location,
                shield_key,
                solar,
                azimuth=azimuth,
            ) * self._compute_sys_weight(energy, coszen, "nuebar")
            out1, out2 = self._normalize_pair(
                nue_flux,
                nuebar_flux,
                1.0 + self.sys["nu_nubar_ratio"],
            )
            return out1 if flavor == "nue" else out2

        if flavor in ["numu", "numubar"] and self.sys["nu_nubar_ratio"] != 0.0:
            numu_flux = self._get_nominal_flux(
                energy,
                coszen,
                "numu",
                location,
                shield_key,
                solar,
                azimuth=azimuth,
            ) * self._compute_sys_weight(energy, coszen, "numu")
            numubar_flux = self._get_nominal_flux(
                energy,
                coszen,
                "numubar",
                location,
                shield_key,
                solar,
                azimuth=azimuth,
            ) * self._compute_sys_weight(energy, coszen, "numubar")
            out1, out2 = self._normalize_pair(
                numu_flux,
                numubar_flux,
                1.0 + self.sys["nu_nubar_ratio"],
            )
            return out1 if flavor == "numu" else out2

        nominal_flux = self._get_nominal_flux(
            energy,
            coszen,
            flavor,
            location,
            shield_key,
            solar,
            azimuth=azimuth,
        )

        return nominal_flux * self._compute_sys_weight(energy, coszen, flavor)
    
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
