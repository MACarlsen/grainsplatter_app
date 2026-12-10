from PyQt6.QtWidgets import QGridLayout, QLabel, QComboBox, QLineEdit
from app.app_state import state


class AnodeSpectrumSettingsTab(QGridLayout):
    def __init__(self):
        super().__init__()

        self.addWidget(QLabel("Anode Material:"), 0, 0)
        self.anodeCombo = QComboBox()
        self.anodeCombo.addItems(["Cu", "Mo"])
        self.anodeCombo.setCurrentText(state.anodeSpectrumParameters.anode)
        self.addWidget(self.anodeCombo, 0, 1)

        # 1. Update global state when the user picks an option
        self.anodeCombo.currentTextChanged.connect(self.on_anode_selected)

        # 2. Update the dropdown if state changes externally (e.g., loading a file)
        state.annodeSpectrumChanged.connect(self.on_state_changed)

    def on_anode_selected(self, text: str):
        state.anodeSpectrumParameters.anode = text

    def on_state_changed(self, name: str, value):
        if name == "anode":
            self.anodeCombo.blockSignals(True)
            self.anodeCombo.setCurrentText(value)
            self.anodeCombo.blockSignals(False)


class MonochromaticSpectrumSettingsTab(QGridLayout):
    def __init__(self):
        super().__init__()

        self.addWidget(QLabel('Photon Energy (keV)='), 0, 0)
        self.photonEnergyInput = QLineEdit(f'{state.monochromaticSpectrumParameters.photonEnergy:.1f}')
        self.addWidget(self.photonEnergyInput, 0, 1)
        self.photonEnergyInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Relative Bandwidth (percent)='), 1, 0)
        self.relBandwidthInput = QLineEdit(f'{state.monochromaticSpectrumParameters.relativeBandwidth:.2f}')
        self.addWidget(self.relBandwidthInput, 1, 1)
        self.relBandwidthInput.editingFinished.connect(self.on_input_finished)

        # Keep text inputs synced if state changes externally
        state.monochromaticSpectrumChanged.connect(self.on_state_changed)

    def on_input_finished(self):
        sender = self.sender()
        params = state.monochromaticSpectrumParameters
        try:
            if sender is self.photonEnergyInput:
                val = float(self.photonEnergyInput.text().strip())
                if val <= 0:
                    raise ValueError("Photon energy must be positive.")
                params.photonEnergy = val
            elif sender is self.relBandwidthInput:
                val = float(self.relBandwidthInput.text().strip())
                if val < 0:
                    raise ValueError("Relative bandwidth cannot be negative.")
                params.relativeBandwidth = val
        except ValueError:
            # Revert invalid input back to current state values
            self.on_state_changed("photonEnergy", params.photonEnergy)
            self.on_state_changed("relativeBandwidth", params.relativeBandwidth)

    def on_state_changed(self, name: str, value):
        if name == "photonEnergy":
            self.photonEnergyInput.blockSignals(True)
            self.photonEnergyInput.setText(f'{value:.1f}')
            self.photonEnergyInput.blockSignals(False)
        elif name == "relativeBandwidth":
            self.relBandwidthInput.blockSignals(True)
            self.relBandwidthInput.setText(f'{value:.2f}')
            self.relBandwidthInput.blockSignals(False)