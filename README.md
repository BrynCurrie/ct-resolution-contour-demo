# CT Spatial Resolution & Contouring Demo

Proof-of-principle educational GUI for post-graduate medical physics students.

## Purpose
Demonstrate:
- How scan protocol choices (pixel size, number of projections, reconstruction kernel, noise, contrast) change the image a student sees.
- Interactive contouring of a GTV on that image.
- The effect of literature-style isotropic expansions on the resulting PTV.
- Why CT-to-ED calibration must remain tied to a fixed protocol (HU relationship must not be broken).

Dose calculation is intentionally omitted.

## Geometries
- Analytic phantom: 15 mm diameter tumour (relative density 1.05) containing a 4 mm internal substructure (density 1.12) in a water background.
- Parallel-beam projections + filtered back-projection reconstruction (kept simple for clarity and interactivity).

## Requirements
```bash
pip install -r requirements.txt
```

## Run
```bash
streamlit run ct_contour_demo.py
```

## Usage
1. Adjust scan protocol parameters in the sidebar.
2. Observe the true high-resolution phantom versus the reconstructed CT.
3. Contour the GTV you see by adding points (X/Y controls) and closing the contour.
4. Select a PTV expansion margin and examine the area difference.
5. Note the explicit warning on CT-to-ED calibration stability.

## Notes
- Parallel-beam geometry and a simple FBP implementation are used so the influence of each parameter remains transparent.
- The tool is a teaching aid, not a clinical system.
- Extension points: fan-beam geometry, more realistic scatter/beam-hardening, export of minimal DICOM RTSTRUCT, or later linkage to an external dose engine (e.g. EGSnrc) once the imaging/contouring concepts are clear.
