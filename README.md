# Multilayer Plasmonic & TMM Optical Solver

An interactive web application built with [Streamlit](https://streamlit.io/) for simulating wave propagation, spectral response, and 2D electromagnetic field distributions in stratified multilayer optical structures using the **Transfer Matrix Method (TMM)**.

Designed for nanophotonics and plasmonics workflows (such as Surface Plasmon Resonance sensors and antireflective coatings), this solver supports dispersive optical constants (n, k) and bridges analytical TMM modeling with machine learning-ready data extraction.

---

## Core Capabilities

* **Dispersive Multilayer TMM Engine:** Computes Reflectance (R), Transmittance (T), and Absorptance (A) across user-defined wavelength and incident angle sweeps for both **P-Polarization (TM)** and **S-Polarization (TE)**.
* **Custom Material Dispersion Support:** Accepts uploaded dispersive refractive index datasets (`.txt` / `.csv` formatted with wavelength and complex refractive index n + ik) alongside constant-index layers.
* **2D Electromagnetic Field Backpropagation:** Reconstructs and visualizes spatial electric (E) and magnetic (H) field intensity profiles across the layer stack depth (z) and lateral propagation axis (x) at any target wavelength and angle.
* **Dataset Export for ML Pipelines:** Exports calculated spectral sweeps and optical parameters directly to `.csv` format for downstream inverse-design training and external analysis.

---

## Project Structure

```text
Multilayer-Plasmonic-Solver---Machine-Learning-Integrated/
├── 3007app2.py          # Main Streamlit application (UI, TMM solver, and 2D field visualizer)
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
