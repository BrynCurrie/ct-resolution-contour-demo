"""
Proof-of-principle educational GUI: Spatial resolution limits, scan protocol effects
on contouring, and PTV variability for medical physics postgraduates.

Demonstrates:
- Analytic high-resolution phantom (truth geometry)
- Controllable mock CT acquisition + FBP reconstruction
- Interactive student contouring of GTV on the reconstructed image
- Literature-style isotropic expansions to PTV
- Explicit warning on CT-to-ED / HU calibration stability

No dose calculation is performed.

Run with: streamlit run ct_contour_demo.py
"""

import streamlit as st
import numpy as np
from scipy.ndimage import gaussian_filter
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="CT Resolution & Contouring Demo", layout="wide")

st.title("CT Spatial Resolution, Contouring & PTV Variability")
st.markdown("""
**Proof-of-principle educational tool** for post-graduate medical physics.  
Shows how scan protocol decisions affect the image the student sees, the GTV they contour,  
and the PTV that results after literature-based expansions.  
**Dose calculation is intentionally omitted.**
""")

# ---------------------------------------------------------------------------
# Session state for contour points (only active under streamlit run)
# ---------------------------------------------------------------------------
try:
    if "contour_points" not in st.session_state:
        st.session_state.contour_points = []
    if "contour_closed" not in st.session_state:
        st.session_state.contour_closed = False
except Exception:
    # Allows the module to be imported for testing outside streamlit
    pass

# ---------------------------------------------------------------------------
# Sidebar: Scan protocol controls
# ---------------------------------------------------------------------------
st.sidebar.header("Scan Protocol Parameters")
st.sidebar.markdown("These control what the student sees on the reconstructed image.")

pixel_size_mm = st.sidebar.slider("Reconstruction pixel size (mm)", 0.5, 2.0, 1.0, 0.1)
n_projections = st.sidebar.slider("Number of projections", 60, 360, 180, 30)
noise_level = st.sidebar.slider("Noise level (relative)", 0.0, 0.15, 0.03, 0.01)
filter_sharpness = st.sidebar.selectbox(
    "Reconstruction kernel",
    ["Ramp (sharp)", "Hanning (smoothed)", "Heavy smooth"],
    index=0,
)
contrast_factor = st.sidebar.slider("Effective contrast / kVp proxy", 0.6, 1.4, 1.0, 0.05)
st.sidebar.caption("Changing kVp, kernel or other acquisition parameters after CT-to-ED commissioning breaks the HU calibration.")

st.sidebar.markdown("---")
margin_mm = st.sidebar.selectbox(
    "PTV expansion margin (mm)",
    [0, 5, 8, 10, 15],
    index=2,
    help="Typical literature isotropic margins for illustration. Site-specific values differ.",
)
st.sidebar.caption("Examples: ~5 mm (some stereotactic), 8–10 mm (common fractionated), larger for motion or setup uncertainty.")

# ---------------------------------------------------------------------------
# Phantom definition (analytic, high-resolution truth)
# ---------------------------------------------------------------------------
def make_phantom(n=512, fov_mm=50.0):
    """Simple heterogeneous tumour in water. n x n fine grid."""
    x = np.linspace(-fov_mm / 2, fov_mm / 2, n)
    y = np.linspace(-fov_mm / 2, fov_mm / 2, n)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)

    # Water background (mu ~ 0.2 cm^-1 at diagnostic energies, relative)
    phantom = np.ones((n, n)) * 1.0

    # Tumour: 15 mm diameter circle, slightly higher density
    tumour_mask = R < 7.5
    phantom[tumour_mask] = 1.05

    # Internal substructure: offset 4 mm diameter region of different density
    # (illustrates features near the resolution limit)
    sub_mask = np.sqrt((X - 2.0)**2 + (Y - 1.5)**2) < 2.0
    phantom[sub_mask] = 1.12

    return phantom, x, y, fov_mm

@st.cache_data
def get_phantom():
    return make_phantom()

phantom, x_coords, y_coords, fov_mm = get_phantom()
true_tumour_area_mm2 = np.pi * (7.5 ** 2)  # reference

# ---------------------------------------------------------------------------
# Simple parallel-beam CT simulation + FBP
# ---------------------------------------------------------------------------
def radon_parallel(phantom, n_angles, pixel_size_truth):
    """Very simple parallel-beam projections (Siddon-like sampling along rows after rotation)."""
    angles = np.linspace(0, np.pi, n_angles, endpoint=False)
    sino = []
    for theta in angles:
        # Rotate phantom and sum columns (approximate parallel rays)
        from scipy.ndimage import rotate
        rotated = rotate(phantom, np.degrees(theta), reshape=False, order=1)
        proj = rotated.sum(axis=0) * pixel_size_truth
        sino.append(proj)
    return np.array(sino), angles

def filtered_backprojection(sino, angles, recon_size, pixel_size, filter_type="ramp"):
    """Basic FBP for parallel beam."""
    n_det = sino.shape[1]
    # Ramp filter in frequency domain
    freqs = np.fft.fftfreq(n_det)
    ramp = np.abs(freqs)
    if filter_type == "Hanning (smoothed)":
        ramp *= np.hanning(n_det)
    elif filter_type == "Heavy smooth":
        ramp *= np.hanning(n_det) ** 2

    filtered = np.zeros_like(sino)
    for i in range(sino.shape[0]):
        f = np.fft.fft(sino[i])
        filtered[i] = np.real(np.fft.ifft(f * ramp))

    # Back-project onto recon grid
    recon = np.zeros((recon_size, recon_size))
    xx = np.linspace(-fov_mm / 2, fov_mm / 2, recon_size)
    yy = np.linspace(-fov_mm / 2, fov_mm / 2, recon_size)
    XX, YY = np.meshgrid(xx, yy)

    for i, theta in enumerate(angles):
        # Project recon coordinates onto detector
        t = XX * np.cos(theta) + YY * np.sin(theta)
        # Interpolate filtered projection
        det_coords = np.linspace(-fov_mm / 2, fov_mm / 2, n_det)
        interp = np.interp(t.ravel(), det_coords, filtered[i], left=0, right=0)
        recon += interp.reshape(recon_size, recon_size)

    recon *= np.pi / len(angles)
    return recon, xx, yy

# Run simulation
with st.spinner("Simulating CT acquisition and reconstruction..."):
    n_truth = phantom.shape[0]
    pixel_size_truth = fov_mm / n_truth
    sino, angles = radon_parallel(phantom, n_projections, pixel_size_truth)

    # Add noise
    if noise_level > 0:
        sino += np.random.normal(0, noise_level * sino.mean(), sino.shape)

    # Scale for contrast proxy
    sino *= contrast_factor

    recon_size = int(fov_mm / pixel_size_mm)
    recon_size = max(32, min(recon_size, 256))  # keep reasonable
    recon, rx, ry = filtered_backprojection(
        sino, angles, recon_size, pixel_size_mm, filter_sharpness
    )

    # Convert to approximate HU (water = 0)
    # Relative mu=1.0 → 0 HU; scale roughly
    hu = (recon - recon.mean()) / (recon.std() + 1e-6) * 50  # scaled for visibility
    hu = np.clip(hu, -200, 200)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("True high-resolution phantom")
    fig_truth = go.Figure(data=go.Heatmap(z=phantom, x=x_coords, y=y_coords, colorscale="Gray", showscale=False))
    fig_truth.update_layout(height=450, margin=dict(l=0, r=0, t=30, b=0), title="Relative density (truth)")
    fig_truth.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig_truth, use_container_width=True)
    st.caption(f"True tumour diameter 15 mm, area ≈ {true_tumour_area_mm2:.1f} mm². Internal 4 mm substructure.")

with col2:
    st.subheader("Reconstructed CT (what the student sees)")
    fig_ct = go.Figure(data=go.Heatmap(
        z=hu, x=rx, y=ry, colorscale="Gray",
        colorbar=dict(title="approx HU")
    ))
    # Overlay current contour points if any
    if st.session_state.contour_points:
        pts = np.array(st.session_state.contour_points)
        fig_ct.add_trace(go.Scatter(
            x=pts[:, 0], y=pts[:, 1], mode="lines+markers",
            line=dict(color="red", width=2), marker=dict(size=6),
            name="GTV contour"
        ))
        if st.session_state.contour_closed and len(pts) > 2:
            # close the polygon visually
            fig_ct.add_trace(go.Scatter(
                x=[pts[-1, 0], pts[0, 0]], y=[pts[-1, 1], pts[0, 1]],
                mode="lines", line=dict(color="red", width=2), showlegend=False
            ))

    fig_ct.update_layout(height=450, margin=dict(l=0, r=0, t=30, b=0), title="Reconstructed image")
    fig_ct.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig_ct, use_container_width=True)

    # Interactive point addition via click
    st.markdown("**Contour the GTV you see**")
    st.caption("Click on the image above (Plotly) or use the controls below to add points. Close when finished.")

    # Fallback / explicit point entry (more reliable across Streamlit versions)
    c1, c2, c3 = st.columns(3)
    with c1:
        new_x = st.number_input("X (mm)", value=0.0, step=0.5, key="nx")
    with c2:
        new_y = st.number_input("Y (mm)", value=0.0, step=0.5, key="ny")
    with c3:
        if st.button("Add point"):
            st.session_state.contour_points.append([new_x, new_y])
            st.rerun()

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Close contour") and len(st.session_state.contour_points) >= 3:
            st.session_state.contour_closed = True
            st.rerun()
    with b2:
        if st.button("Clear contour"):
            st.session_state.contour_points = []
            st.session_state.contour_closed = False
            st.rerun()
    with b3:
        st.write(f"Points: {len(st.session_state.contour_points)}")

# ---------------------------------------------------------------------------
# Contour analysis and PTV expansion
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("GTV contour → PTV expansion")

if st.session_state.contour_closed and len(st.session_state.contour_points) >= 3:
    pts = np.array(st.session_state.contour_points)
    # Close polygon for area calculation (shoelace)
    pts_closed = np.vstack([pts, pts[0]])
    area = 0.5 * np.abs(np.sum(pts_closed[:-1, 0] * pts_closed[1:, 1] - pts_closed[1:, 0] * pts_closed[:-1, 1]))
    st.success(f"Contoured GTV area: **{area:.1f} mm²**  |  True geometry area: **{true_tumour_area_mm2:.1f} mm²**  |  Difference: **{area - true_tumour_area_mm2:+.1f} mm²**")

    # Simple isotropic expansion (approximate by offsetting each point radially from centroid)
    centroid = pts.mean(axis=0)
    vectors = pts - centroid
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    expanded = pts + (vectors / norms) * margin_mm

    # Expanded area
    exp_closed = np.vstack([expanded, expanded[0]])
    area_ptv = 0.5 * np.abs(np.sum(exp_closed[:-1, 0] * exp_closed[1:, 1] - exp_closed[1:, 0] * exp_closed[:-1, 1]))

    st.info(f"After {margin_mm} mm isotropic expansion → PTV area: **{area_ptv:.1f} mm²**")

    # Visualise expansion
    fig_exp = go.Figure()
    fig_exp.add_trace(go.Scatter(
        x=pts_closed[:, 0], y=pts_closed[:, 1], mode="lines",
        line=dict(color="red", width=3), name="GTV (student contour)"
    ))
    fig_exp.add_trace(go.Scatter(
        x=exp_closed[:, 0], y=exp_closed[:, 1], mode="lines",
        line=dict(color="orange", width=2, dash="dash"), name=f"PTV (+{margin_mm} mm)"
    ))
    # True circle for reference
    theta = np.linspace(0, 2 * np.pi, 100)
    fig_exp.add_trace(go.Scatter(
        x=7.5 * np.cos(theta), y=7.5 * np.sin(theta), mode="lines",
        line=dict(color="green", width=1, dash="dot"), name="True tumour boundary"
    ))
    fig_exp.update_layout(
        height=400, title="GTV contour and expanded PTV",
        xaxis_title="X (mm)", yaxis_title="Y (mm)",
        yaxis=dict(scaleanchor="x", scaleratio=1)
    )
    st.plotly_chart(fig_exp, use_container_width=True)

    st.markdown(f"""
    **Teaching point:**  
    The GTV the student contours is influenced by the scan protocol (pixel size {pixel_size_mm} mm,  
    {n_projections} projections, kernel = {filter_sharpness}, noise, contrast proxy).  
    Different protocols change the visible edge and internal contrast → different contoured areas  
    → different PTVs after the same literature margin is applied.
    """)
else:
    st.warning("Close a contour with at least 3 points to compute GTV area and PTV expansion.")

# ---------------------------------------------------------------------------
# Calibration warning
# ---------------------------------------------------------------------------
st.markdown("---")
st.error("""
**CT-to-ED calibration stability**

Once a CT-to-electron-density (or mass-density) curve has been commissioned for a given scanner and protocol  
(kVp, reconstruction kernel, FOV, etc.), **do not change those acquisition or reconstruction parameters**.  

Altering them changes the relationship between measured HU and physical density.  
Any subsequent dose calculation performed on images acquired under a different protocol will use an invalid calibration  
and produce incorrect doses.  

This demonstration intentionally stops at the imaging/contouring stage to keep that principle clear.
""")

st.caption("Proof-of-principle geometries only. Parallel-beam FBP for clarity. Not a clinical system.")
