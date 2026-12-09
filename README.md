[![C++ CMake CI](github.com/ajdanoff)](https://github.com/ajdanoff)

# OpenCV C++ Tutorials & Image Utilities

A modular C++17 OpenCV learning project structured with CMake and tested with GoogleTest.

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
- **`load_image`**: Loads grayscale or color images with error handling for missing files.
- **`save_image`**: Saves images with optional compression parameters.
- **`resize_image`**: Resizes images via explicit target dimensions or scale factors.
- **`resize_to_fit`**: Scales images to fit within maximum bounds while preserving aspect ratio.
- **`letterbox`**: Scales and center-pads images to a fixed target resolution, returning both the padded `cv::Mat` and transformation metadata (`scale`, `pad_left`, `pad_top`).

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
