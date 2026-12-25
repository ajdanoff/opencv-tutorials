# OpenCV C++ Tutorials & Image Utilities

* **[OpenCV C++17 Image Utilities](https://github.com/ajdanoff/opencv-tutorials)** — Modular `C++17` / `OpenCV` computer vision preprocessing library (`letterbox` with affine metadata, safe ROI/tile patching, `CLAHE`, K-Means segmentation) built with `CMake`, `GoogleTest`, and `GitHub Actions CI`.

## Project Structure

```text
├── .github/workflows/ci.yml  # Automated CI build and test pipeline
├── include/
│   └── image_utils.hpp       # Public function declarations & structs
├── src/
│   ├── image_utils.cpp       # OpenCV utility implementations
│   └── main.cpp              # Application entry point
└── tests/
    └── test_image_utils.cpp  # GoogleTest unit test suite
```

## Features

### I/O & Resizing
- **`load_image`**: Loads grayscale or color images with error handling for missing files.
- **`save_image`**: Saves images with optional compression parameters.
- **`resize_image`**: Resizes images via explicit target dimensions or scale factors.
- **`resize_to_fit`**: Scales images to fit within maximum bounds while preserving aspect ratio.
- **`letterbox`**: Scales and center-pads images to a fixed target resolution, returning both the padded `cv::Mat` and transformation metadata (`scale`, `pad_left`, `pad_top`).

### Cropping, Patching & ROI Utilities
- **`crop_image`**: Extracts independent image subregions using either half-open `[start, end)` row/column slices or a `cv::Rect` ROI.
- **`center_crop`**: Extracts a centered subregion of a specified `cv::Size`.
- **`divide_image_to_patches`**: Splits an image evenly into an `m × n` grid of independent `cv::Mat` patches in row-major order.
- **`clip_roi`**: Clamps a `cv::Rect` ROI to valid image boundaries, returning an empty `cv::Rect` if completely outside.
- **`safe_crop`**: Safely clips and crops a `cv::Rect` ROI without throwing out-of-bounds exceptions, returning an empty `cv::Mat` if there is no overlap.

### Geometric Transformations
- **`rot_tr_image`**: Applies combined rotation, scaling, and `(tx, ty)` translation around the image center with customizable border fill.
- **`rotate_bound`**: Rotates and scales an image while automatically expanding the canvas bounds so corners are never clipped.

### Drawing & Annotations
- **`draw_line`**, **`draw_circle`**, **`draw_rect`**, **`draw_ellipse`**: Non-mutating shape primitives supporting both outline and filled (`cv::FILLED`) rendering.
- **`draw_text`**: Renders text labels with an optional solid background badge for readability.
- **`draw_polylines`**: Draws open polylines, closed contours, or filled polygons.

### Color Spaces, Channel Operations & Segmentation
- **`convert_color`**, **`bgr_to_rgb`**, **`rgb_to_bgr`**, **`bgr_to_gray`**, **`gray_to_bgr`**, **`bgr_to_hsv`**, **`hsv_to_bgr`**, **`bgr_to_lab`**: Color space conversions with channel-count validation.
- **`split_channels`**, **`merge_channels`**, **`extract_channel`**: Splits, merges, and extracts individual image planes safely.
- **`create_color_mask`**, **`apply_mask`**: Creates binary HSV/color range masks (including red hue wrap-around support) and isolates foreground regions.
- **`adjust_brightness_contrast`**, **`adjust_hsv`**, **`equalize_lightness_clahe`**: Linear contrast/brightness scaling, HSV hue/saturation/value shifts, and LAB lightness CLAHE enhancement.
- **`segment_colors_kmeans`**: Performs K-Means color quantization and clustering (`KMeansColorResult`), returning the quantized image, 2D cluster labels, and dominant color centroids.

### Filtering, Smoothing & Thresholding
- **`apply_convolution`**: Convolves an image with a custom single-channel 2D kernel (`cv::filter2D`).
- **`apply_box_blur`**, **`apply_gaussian_blur`**, **`apply_median_blur`**, **`apply_bilateral_filter`**: Linear box/Gaussian smoothing, salt-and-pepper median denoising, and edge-preserving bilateral filtering.
- **`apply_threshold`**, **`apply_adaptive_threshold`**: Global binary/Otsu/Triangle thresholding and local Gaussian/Mean adaptive thresholding.


## Prerequisites (Ubuntu / Debian)

```bash
sudo apt update
sudo apt install build-essential cmake libopencv-dev libgtest-dev
```

## Build & Run Tests

```bash
# Configure and build
cmake -B build
cmake --build build

# Run unit tests
cd build && ctest --output-on-failure

# Run main executable
./build/app
```
