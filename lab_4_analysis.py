# %% [markdown]
# # Lab 4: Hyperspectral Data & Water Quality Analysis
# 
# **Dependencies needed:**
# `pip install spectral numpy matplotlib pandas pystac-client planetary-computer scipy rasterio affine`

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import spectral.io.envi as envi
from spectral.algorithms import spectral_angles
from pystac_client import Client
import planetary_computer
from scipy.optimize import curve_fit
import rasterio
from rasterio.warp import reproject, Resampling
import affine
import sys
import os
import glob

# %% [markdown]
# ## 1. Load Airborne Data & Display False-Color Composite
# %%
# Load the image using the spectral library
if len(sys.argv) > 1 and sys.argv[1].endswith('.hdr'):
    hdr_path = sys.argv[1]
else:
    # Auto-detect the first .hdr file in the specified absolute path or common data folders
    possible_hdrs = (
        glob.glob(r'C:\Users\User\Desktop\WTK_remote sensing\mggp_naloty\Obrazy lotnicze\*.hdr') +
        glob.glob('mggp_naloty/*.hdr') + 
        glob.glob('mggp_naloty_2024/*.hdr') + 
        glob.glob('data/images/*.hdr')
    )
    if possible_hdrs:
        hdr_path = possible_hdrs[0]
        print(f"Auto-detected hyperspectral file: {hdr_path}")
    else:
        print("Error: Could not find any .hdr files in the specified paths.")
        print("Please ensure your data is downloaded and EXTRACTED.")
        sys.exit(1)

img = envi.open(hdr_path)

# Extract wavelengths to find the right bands
wavelengths = np.array([float(w) for w in img.metadata.get('wavelength', [])])

# For a False-Color Composite, we typically use Near-Infrared (NIR), Red, and Green.
# Example approximate wavelengths: NIR ~ 800nm, Red ~ 650nm, Green ~ 550nm
# Find the band indices closest to these wavelengths:
idx_nir = np.argmin(np.abs(wavelengths - 800))
idx_red = np.argmin(np.abs(wavelengths - 650))
idx_green = np.argmin(np.abs(wavelengths - 550))

print(f"Using bands: NIR({idx_nir}), Red({idx_red}), Green({idx_green})")

false_color = img.read_bands([idx_nir, idx_red, idx_green]).astype(np.float32)

# Normalize to 0-1 for display (applying a simple 2-98% stretch)
for c in range(3):
    p2, p98 = np.nanpercentile(false_color[:, :, c], [2, 98])
    false_color[:, :, c] = np.clip((false_color[:, :, c] - p2) / (p98 - p2), 0, 1)

plt.figure(figsize=(10, 8))
plt.imshow(false_color)
plt.title("False Color Composite (NIR-Red-Green)")
plt.axis('off')
plt.show()

# %% [markdown]
# ## 2. Calculate Water Quality Indices
# Make sure to use appropriate wavelengths based on literature.
# Example:
# - Chl-a: NDCI (Normalized Difference Chlorophyll Index) ~ 705nm and 665nm
# - Turbidity: NDTI (Normalized Difference Turbidity Index) ~ 665nm and 560nm
# - DOC/CDOM: Simple ratio proxy ~ 560nm / 665nm
# %%
idx_705 = np.argmin(np.abs(wavelengths - 705))
idx_665 = np.argmin(np.abs(wavelengths - 665))
idx_560 = np.argmin(np.abs(wavelengths - 560))

b_705 = img.read_band(idx_705).astype(np.float32)
b_665 = img.read_band(idx_665).astype(np.float32)
b_560 = img.read_band(idx_560).astype(np.float32)

# Chl-a (NDCI)
chl_a = (b_705 - b_665) / (b_705 + b_665 + 1e-6)

# Turbidity (NDTI)
turbidity = (b_665 - b_560) / (b_665 + b_560 + 1e-6)

# DOC proxy
doc_proxy = b_560 / (b_665 + 1e-6)

fig, axs = plt.subplots(1, 3, figsize=(18, 5))
axs[0].imshow(chl_a, cmap='viridis', vmin=-0.1, vmax=0.3)
axs[0].set_title('Chl-a (NDCI)')
axs[1].imshow(turbidity, cmap='YlOrBr', vmin=-0.1, vmax=0.2)
axs[1].set_title('Turbidity (NDTI)')
axs[2].imshow(doc_proxy, cmap='Blues')
axs[2].set_title('DOC Proxy (Green/Red)')
plt.show()

# %% [markdown]
# ## 3. Download / Search Sentinel-2 Data
# Using Microsoft Planetary Computer STAC API to find the closest S2 acquisition.
# %%
catalog = Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace
)


# --- IMPORTANT ---
# UPDATE THESE VALUES to match your airborne data's location and flight date.
# You can find the bounding box (bbox) by:
# 1. Opening the .hdr file in a GIS program (like QGIS).
# 2. Checking the 'map info' or coordinate fields in the header file text.
# The bbox format is [min_longitude, min_latitude, max_longitude, max_latitude] in WGS84 (EPSG:4326).
bbox_of_interest = [14.0, 53.0, 15.0, 54.0] # Example for Odra River mouth area. UPDATE THIS.
# The flight date should be known from the data acquisition campaign.
flight_date = "2022-08-15" # UPDATE THIS.
# We create a search window around the flight date.
time_range = "2022-08-01/2022-08-31" # UPDATE THIS to be a window around your flight_date.

print(f"Searching for Sentinel-2 data near bbox={bbox_of_interest} around {flight_date}...")
search = catalog.search(
    collections=["sentinel-2-l2a"],
    bbox=bbox_of_interest,
    datetime=time_range,
    query={"eo:cloud_cover": {"lt": 30}}  # Relaxed to 30% to increase chance of finding an image
)
items = list(search.items())
print(f"Found {len(items)} Sentinel-2 scenes.")
if len(items) > 0:
    best_item = items[0]
    print(f"Closest match ID: {best_item.id}")
    
    # S2 bands required for our indices: B03 (Green, ~560nm), B04 (Red, ~665nm), B05 (Red Edge, ~705nm)
    b3_href = best_item.assets["B03"].href
    b4_href = best_item.assets["B04"].href
    b5_href = best_item.assets["B05"].href
    
    print("Reading Sentinel-2 data...")
    
    with rasterio.open(b3_href) as src:
        # Calculate a 1/10th overview shape dynamically to preserve the aspect ratio
        target_shape = (src.height // 10, src.width // 10)
        s2_b3 = src.read(1, out_shape=target_shape).astype(np.float32) / 10000.0
    with rasterio.open(b4_href) as src:
        s2_b4 = src.read(1, out_shape=target_shape).astype(np.float32) / 10000.0
    with rasterio.open(b5_href) as src:
        s2_b5 = src.read(1, out_shape=target_shape).astype(np.float32) / 10000.0
        
    # 3.b Calculate Sentinel-2 Indices
    s2_chl_a = (s2_b5 - s2_b4) / (s2_b5 + s2_b4 + 1e-6)
    s2_turbidity = (s2_b4 - s2_b3) / (s2_b4 + s2_b3 + 1e-6)
    s2_doc_proxy = s2_b3 / (s2_b4 + 1e-6)
    
    # Display Sentinel-2 Water Quality Indices
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    
    # Note: Plotted indices might include land since they aren't masked. 
    # When comparing with airborne data, focus on the water bodies in the image.
    axs[0].imshow(s2_chl_a, cmap='viridis', vmin=-0.1, vmax=0.3)
    axs[0].set_title('Sentinel-2 Chl-a (NDCI)')
    axs[1].imshow(s2_turbidity, cmap='YlOrBr', vmin=-0.1, vmax=0.2)
    axs[1].set_title('Sentinel-2 Turbidity (NDTI)')
    axs[2].imshow(s2_doc_proxy, cmap='Blues', vmin=0, vmax=3)
    axs[2].set_title('Sentinel-2 DOC Proxy (Green/Red)')
    
    plt.suptitle("Sentinel-2 Estimated Water Quality")
    plt.show()

# %% [markdown]
# ## 4. Spectral Angle Mapper (SAM)
# Based on your extracted spectral library (Task 2).
# %%
# Load the water spectrum extracted from viewer.py
try:
    water_lib = pd.read_csv('water_spectrum.csv')
    water_spectrum = water_lib['value'].values
    
    # Handle potential NaN values from masked pixels which will crash spectral_angles
    if np.isnan(water_spectrum).any():
        print("Warning: NaN values found in water_spectrum. Filling with 0...")
        water_spectrum = np.nan_to_num(water_spectrum, nan=0.0)
        
    # To avoid loading the entire (potentially huge) data cube into RAM,
    # we pass the memory-mapped `img` object directly to the SAM algorithm.
    # The `spectral` library is smart enough to process it chunk by chunk.
    print("Calculating SAM... (this may take a moment for large files)")
    
    # Calculate Spectral Angle Mapper (SAM)
    # The first argument can be the `SpyFile` object directly.
    # The second argument (signatures) must be shape (N, bands).
    sam_angles = spectral_angles(img, water_spectrum[np.newaxis, :])
    
    print("SAM calculation complete.")
    plt.figure(figsize=(8, 6))
    # Small angles mean high similarity. Let's threshold it to highlight water
    plt.imshow(sam_angles[:, :, 0], cmap='gray_r', vmax=0.2) 
    plt.title("SAM: Similarity to Water Spectrum (Darker = Higher Similarity)")
    plt.colorbar()
    plt.show()
except FileNotFoundError:
    print("\nError: Could not find 'water_spectrum.csv'. Please run viewer.py and export a water spectrum first.")
except Exception as e:
    print(f"\nAn error occurred during SAM calculation: {e}")

# %% [markdown]
# ## 5. Sentinel-2 Calibration Concept
# To calibrate Sentinel-2 using the hyperspectral airborne data, we use 
# empirical line calibration. You identify overlapping regions, resample the 
# airborne spectra to match S2's spectral response, and fit a linear relationship.
# %%
def calibrate_s2_band(s2_pixels, airborne_pixels):
    """
    Fits a linear regression (S2_cal = a * S2_raw + b) 
    using co-located pixels from both sensors.
    """
    def linear_model(x, a, b):
        return a * x + b
        
    # Fit the model: independent variable = S2_raw, dependent = Airborne truth
    popt, _ = curve_fit(linear_model, s2_pixels, airborne_pixels)
    a, b = popt
    
    print(f"Calibration formula: Calibrated = {a:.4f} * S2_raw + {b:.4f}")
    return a, b

def apply_calibration(s2_image, slope, intercept):
    """
    Applies the derived calibration parameters across an entire Sentinel-2 band.
    """
    return (s2_image * slope) + intercept

# Example Usage (assuming you have extracted overlapping pixel arrays):
# s2_b4_raw = np.array([0.05, 0.08, 0.12, 0.20])
# air_b4_simulated = np.array([0.06, 0.07, 0.14, 0.19])
# slope, intercept = calibrate_s2_band(s2_b4_raw, air_b4_simulated)
#
# s2_b4_calibrated = apply_calibration(s2_b4_raw, slope, intercept) # Single pixels
# s2_b4_img_calibrated = apply_calibration(s2_b4, slope, intercept) # Full S2 band image

# %% [markdown]
# ## 6. Implement Empirical Line Calibration
# This section implements the calibration concept from section 5.
# It involves:
# 1. Simulating Sentinel-2 bands from the hyperspectral data.
# 2. Reprojecting the high-resolution airborne data to match the Sentinel-2 grid.
# 3. Identifying co-located, valid water pixels in both datasets using the SAM map.
# 4. Fitting a linear model to derive calibration coefficients.
# 5. Applying the calibration to the Sentinel-2 image.
# %%
# This part requires the Sentinel-2 data to be loaded from section 3.
if 's2_b4' in locals():
    try:
        # --- 1. Get Geo-referencing Info ---
        # Sentinel-2 (from the rasterio object opened in section 3)
        with rasterio.open(b4_href) as src:
            s2_crs = src.crs
            # Adjust transform for the downsampled overview
            s2_transform = src.transform * src.transform.scale(
                (src.width / s2_b4.shape[1]),
                (src.height / s2_b4.shape[0])
            )

        # Airborne data (from the spectral object)
        if not hasattr(img, 'transform'):
             raise AttributeError("Airborne data is not georeferenced. Cannot perform calibration.")
        air_crs = img.crs
        air_transform = img.transform

        # --- 2. Simulate S2 bands from Airborne data ---
        # We'll simulate S2 Band 4 (Red, ~665nm). S2 B4 spectral range is roughly 650-680 nm.
        s2_b4_range = (wavelengths > 650) & (wavelengths < 680)
        airborne_sim_b4 = np.mean(img.read_bands(np.where(s2_b4_range)[0]), axis=2).astype(np.float32)

        # --- 3. Reproject Airborne data to S2 grid ---
        airborne_reproj_b4 = np.zeros_like(s2_b4, dtype=np.float32)
        reproject(
            source=airborne_sim_b4,
            destination=airborne_reproj_b4,
            src_transform=air_transform,
            src_crs=air_crs,
            dst_transform=s2_transform,
            dst_crs=s2_crs,
            resampling=Resampling.bilinear
        )

        # --- 4. Create a common mask for water pixels ---
        # Resample the SAM map to the S2 grid to identify water areas
        sam_reproj = np.zeros_like(s2_b4, dtype=np.float32)
        reproject(
            source=sam_angles[:,:,0].astype(np.float32),
            destination=sam_reproj,
            src_transform=air_transform,
            src_crs=air_crs,
            dst_transform=s2_transform,
            dst_crs=s2_crs,
            resampling=Resampling.nearest
        )
        
        # Mask: non-zero reprojected data, and high similarity to water from SAM (low angle)
        valid_mask = (airborne_reproj_b4 > 0) & (sam_reproj < 0.15) & (sam_reproj > 0)

        # --- 5. Extract pixel pairs and calibrate ---
        if np.count_nonzero(valid_mask) < 20:
            print("\nCould not find enough overlapping water pixels for calibration. Skipping.")
        else:
            s2_pixels = s2_b4[valid_mask]
            airborne_pixels = airborne_reproj_b4[valid_mask]
            
            print(f"\nCalibrating S2 Band 4 using {np.count_nonzero(valid_mask)} pixel pairs...")
            slope, intercept = calibrate_s2_band(s2_pixels, airborne_pixels)

            # --- 6. Apply calibration and visualize ---
            s2_b4_calibrated = apply_calibration(s2_b4, slope, intercept)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
            ax1.scatter(s2_pixels, airborne_pixels, alpha=0.3, label='Pixel Pairs')
            x_fit = np.linspace(s2_pixels.min(), s2_pixels.max(), 100)
            ax1.plot(x_fit, slope * x_fit + intercept, color='red', lw=2, label='Fitted Line')
            ax1.set_xlabel("Original Sentinel-2 Reflectance")
            ax1.set_ylabel("Airborne Reflectance")
            ax1.set_title("Empirical Line Calibration Fit")
            ax1.legend(); ax1.grid(True)

            ax2.hist(s2_pixels, bins=50, alpha=0.7, label='Original S2')
            ax2.hist(s2_b4_calibrated[valid_mask], bins=50, alpha=0.7, label='Calibrated S2')
            ax2.hist(airborne_pixels, bins=50, histtype='step', lw=2, label='Airborne (Truth)')
            ax2.set_xlabel("Reflectance"); ax2.set_ylabel("Pixel Count")
            ax2.set_title("Reflectance Histograms of Water Pixels")
            ax2.legend()
            
            plt.tight_layout()
            plt.show()

    except Exception as e:
        print(f"\nAn error occurred during calibration implementation: {e}")
        print("Skipping calibration.")