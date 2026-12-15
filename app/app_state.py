from PyQt6.QtCore import QObject, pyqtSignal, QPointF
from typing import Literal
from dataclasses import dataclass, field, asdict

class _AppState(QObject):

    runSimulationRequested = pyqtSignal()

    detectorTypeChanged = pyqtSignal(str)
    sourceTypeChanged = pyqtSignal(str)
    spectrumTypeChanged = pyqtSignal(str)
    sampleTypeChanged = pyqtSignal(str)

    flatDetectorChanged = pyqtSignal(str, object)
    curvedDetectorChanged = pyqtSignal(str, object)
    sandSampleChanged = pyqtSignal(str, object)
    goinoChanged = pyqtSignal(str, object)
    
    gaussianBeamChanged = pyqtSignal(str, object)
    divergentSourceChanged = pyqtSignal(str, object)
    monochromaticSpectrumChanged = pyqtSignal(str, object)
    annodeSpectrumChanged = pyqtSignal(str, object)

    def __init__(self):
        super().__init__()

        self._detector_type = "flat"
        self._source_type = "gaussian"
        self._spectrum_type = "monochromatic"
        self._sample_type = "sand"

        self.gonioParameters = GoniometerParameters()
        self.flatDetectorParameters = FlatDetectorParameters()
        self.curvedDetectorParameters = CurvedDetectorParameters()
        self.sandSampleParameters = SandSampleParameters()
        self.gaussianBeamParameters = GaussianBeamParameters()
        self.divergentSourceParameters = DivergentSourceParameters()
        self.monochromaticSpectrumParameters = MonochromaticSpectrum()
        self.anodeSpectrumParameters = AnodeSpectrum()

        self.gonioParameters._bind_signal(self.goinoChanged)
        self.flatDetectorParameters._bind_signal(self.flatDetectorChanged)
        self.curvedDetectorParameters._bind_signal(self.curvedDetectorChanged)
        self.sandSampleParameters._bind_signal(self.sandSampleChanged)
        self.gaussianBeamParameters._bind_signal(self.gaussianBeamChanged)
        self.divergentSourceParameters._bind_signal(self.divergentSourceChanged)
        self.monochromaticSpectrumParameters._bind_signal(self.monochromaticSpectrumChanged)
        self.anodeSpectrumParameters._bind_signal(self.annodeSpectrumChanged)

    @property
    def detector_type(self) -> str:
        return self._detector_type

    @detector_type.setter
    def detector_type(self, value: str):
        if self._detector_type != value:
            self._detector_type = value
            self.detectorTypeChanged.emit(value)

    @property
    def source_type(self) -> str:
        return self._source_type

    @source_type.setter
    def source_type(self, value: str):
        if self._source_type != value:
            self._source_type = value
            self.sourceTypeChanged.emit(value)

    @property
    def spectrum_type(self) -> str:
        return self._spectrum_type

    @spectrum_type.setter
    def spectrum_type(self, value: str):
        if self._spectrum_type != value:
            self._spectrum_type = value
            self.spectrumTypeChanged.emit(value)

    @property
    def sample_type(self) -> str:
        return self._sample_type

    @sample_type.setter
    def sample_type(self, value: str):
        if self._sample_type != value:
            self._sample_type = value
            self.sampleTypeChanged.emit(value)


def state_to_config_dict(app_state: _AppState) -> dict:
    """Converts the PyQt6 _AppState into a pure-Python dict for XRDSimulator."""

    # 0. Goniometer
    gonio_params = asdict(app_state.gonioParameters)
    
    # 1. Detector
    if app_state.detector_type == "flat":
        det_params = asdict(app_state.flatDetectorParameters)
        # Convert QPointF to a plain (x, y) tuple so it's pure Python and thread-safe
        center = app_state.flatDetectorParameters.center
        det_params["center"] = (center.x(), center.y())
    elif app_state.detector_type == "curved":
        det_params = asdict(app_state.curvedDetectorParameters)
    else:
        raise ValueError(f"Unknown detector type: {app_state.detector_type}")

    # 2. Sample
    if app_state.sample_type == "sand":
        sample_params = asdict(app_state.sandSampleParameters)
    else:
        raise ValueError(f"Unknown sample type: {app_state.sample_type}")

    # 3. Source
    if app_state.source_type == "gaussian":
        source_params = asdict(app_state.gaussianBeamParameters)
    elif app_state.source_type == "divergent":
        source_params = asdict(app_state.divergentSourceParameters)
    else:
        raise ValueError(f"Unknown source type: {app_state.source_type}")

    # 4. Spectrum
    if app_state.spectrum_type == "monochromatic":
        spectrum_params = asdict(app_state.monochromaticSpectrumParameters)
    elif app_state.spectrum_type == "anode":
        spectrum_params = asdict(app_state.anodeSpectrumParameters)
    else:
        raise ValueError(f"Unknown spectrum type: {app_state.spectrum_type}")

    return {
        "gonimeter": gonio_params,
        "detector_type": app_state.detector_type,
        "detector": det_params,
        "sample_type": app_state.sample_type,
        "sample": sample_params,
        "source_type": app_state.source_type,
        "source": source_params,
        "spectrum_type": app_state.spectrum_type,
        "spectrum": spectrum_params,
    }

class ObservableGroup:
    """Base class that forwards field changes to a parent Qt signal."""
    def _bind_signal(self, signal):
        # Use object.__setattr__ to avoid triggering our custom __setattr__
        object.__setattr__(self, "_signal", signal)

    def __setattr__(self, name, value):
        # During @dataclass __init__, _signal isn't attached yet—just set the value
        if not hasattr(self, "_signal") or name == "_signal":
            object.__setattr__(self, name, value)
            return

        if getattr(self, name) != value:
            object.__setattr__(self, name, value)
            self._signal.emit(name, value)


#Goniometer
@dataclass
class GoniometerParameters(ObservableGroup):

    omega : float = 10.0
    rotation_during_measurement :float = 0.5

# Detectors
@dataclass
class FlatDetectorParameters(ObservableGroup):

    center : QPointF = field(default_factory=lambda: QPointF(450.0, 100.0))
    size : float = 200.0
    angle :float = 90.0


@dataclass
class CurvedDetectorParameters(ObservableGroup):

    twothetaStart : float = 30.0
    twothetaEnd : float = 70.0
    radius :float = 250.0

# Samples
@dataclass
class SandSampleParameters(ObservableGroup):

    height : float = 3.0
    radius : float = 1.5
    numberGrains : int = 1#5_000


# Sources
@dataclass
class GaussianBeamParameters(ObservableGroup):

    width : float = 2000.0
    heigth : float = 2000.0
    vertical_divergence : float = 0.01
    horizontal_divergence : float = 0.01

@dataclass
class DivergentSourceParameters(ObservableGroup):

    positionX : float = -300
    size : float = 10.0

# Spectra
@dataclass
class MonochromaticSpectrum(ObservableGroup):

    photonEnergy : float = 54.0
    relativeBandwidth : float = 0.02

@dataclass
class AnodeSpectrum(ObservableGroup):
    anode: Literal["Cu", "Mo"] = "Cu"


state = _AppState()