#include "image_utils.hpp"
#include <algorithm>
#include <stdexcept>

using namespace std;
using namespace cv;


Mat load_image(const string& path, ImreadModes flag) {
    Mat image = imread(path, flag);
    if (image.empty()) {
        throw runtime_error("Failed to load image at: " + path);
    }
    return image;
}

bool save_image(const string& path,  InputArray img, const vector<int> &params) {
    if (img.empty()) {
        return false;
    }
    return imwrite(path, img, params);
}

void resize_image(
    InputArray src,
    OutputArray dst,
    Size dsize,
    double fx,
    double fy,
    int interpolation) {
        if (src.empty()) {
            throw invalid_argument("Cannot resize an empty source image.");
        }
        resize(src, dst, dsize, fx, fy, interpolation);
}

Mat resize_to_fit(InputArray image, int max_width, int max_height, bool allow_upscale ) {
    if (image.empty()) {
        throw invalid_argument("Cannot resize an empty image.");
    }
    if (max_width <= 0 || max_height <= 0) {
        throw invalid_argument("max width and max height must be positive.");
    }

    Size orig = image.size();
    double width_ratio = static_cast<double>(max_width) / orig.width;
    double height_ratio = static_cast<double>(max_height) / orig.height;
    double scale = min(width_ratio, height_ratio);

    // if upscaling is disabled and the image already fits, return a copy unchanged
    if (!allow_upscale && scale >= 1.0) {
        return image.getMat().clone();
    }

    int new_width = max(1, static_cast<int>(round(orig.width * scale)));
    int new_height = max(1, static_cast<int>(round(orig.height * scale)));
    int interpolation = (scale < 1.0) ? INTER_AREA : INTER_LINEAR;

    Mat dst;
    resize(image, dst, Size(new_width, new_height), 0.0, 0.0, interpolation);
    return dst;

}

LetterBoxResult letterbox(InputArray image, Size target_size, const Scalar& pad_color) {
    if (image.empty()) {
        throw invalid_argument("Cannot letterbox an empty image.");
    }
    if (target_size.width <= 0 || target_size.height <= 0) {
        throw invalid_argument("target size dimensions must be positive.");
    }

    Size orig = image.size();

    // 1. Compute scale factor that fits inside target_size without distortion
    double scale = min(
        static_cast<double>(target_size.width) / orig.width,
        static_cast<double>(target_size.height) / orig.height
    );

    int unpadded_w = max(1, static_cast<int>(round(orig.width * scale)));
    int unpadded_h = max(1, static_cast<int>(round(orig.height * scale)));

    // 2. Resize image to unpadded dimensions
    Mat resized;
    int interpolation = (scale < 1.0) ? INTER_AREA : INTER_LINEAR;
    resize(image, resized, Size(unpadded_w, unpadded_h), 0.0, 0.0, interpolation);

    // 3. Calculate symmetric padding (handling odd pixel remainders cleanly)
    int pad_w = target_size.width - unpadded_w;
    int pad_h = target_size.height - unpadded_h;

    int top = pad_h / 2;
    int bottom = pad_h - top;
    int left = pad_w /2 ;
    int right = pad_w - left ;

    // 4. Pad borders to reach exact target size
    Mat dst;
    copyMakeBorder(resized, dst, top, bottom, left, right, BORDER_CONSTANT, pad_color);

    return LetterBoxResult{dst, scale, left, top};
    
}

Mat crop_image(
    const Mat& image,
    int start_row,
    int end_row,
    int start_col, int end_col) {
        if (image.empty()) {
            throw invalid_argument("Cannot crop an empty image.");
        }
        if (start_row < 0 || start_col < 0 ||
            end_row > image.rows || end_col > image.cols ||
            start_row >= end_row || start_col >= end_col) {
                throw out_of_range("Crop coordinates are out of image bounds or invalid.");

        }
        Mat roi = image(Range(start_row, end_row), Range(start_col, end_col));
        return roi.clone();
}

cv::Rect clip_roi(const cv::Rect& roi, cv::Size image_size) {
    if (image_size.width <= 0 || image_size.height <= 0) {
        throw invalid_argument("Image dimensions must be positive.");
    }

    cv::Rect bounds(0, 0, image_size.width, image_size.height);
    return roi & bounds;
}

cv::Rect clip_roi(const cv::Rect& roi, const cv::Mat& image) {
    if (image.empty()) {
        throw invalid_argument("Cannot clip ROI against an empty image.");
    }
    return clip_roi(roi, image.size());
}

Mat crop_image(const Mat& image, const Rect& roi) {
    if (roi.width <= 0 || roi.height <= 0) {
        throw out_of_range("ROI width and heigth must be positive.");
    }
    return crop_image(
        image,
        roi.y,
        roi.y + roi.height,
        roi.x,
        roi.x + roi.width);
}

Mat center_crop(const Mat& image, Size crop_size) {
    if (image.empty()) {
        throw invalid_argument("Cannot center crop an empty image.");
    }
    if (crop_size.width <= 0 || crop_size.height <= 0) {
        throw out_of_range("Crop dimensions must be positive.");
    }
    if (crop_size.width > image.cols || crop_size.height > image.rows) {
        throw out_of_range("Crop dimensions exceed image dimensions.");
    }

    int start_col = (image.cols - crop_size.width) / 2;
    int start_row = (image.rows - crop_size.height) / 2;

    return crop_image(
        image,
        start_row,
        start_row + crop_size.height,
        start_col,
        start_col + crop_size.width);
}

vector<Mat> divide_image_to_patches(const Mat& image, int m, int n){
    if (image.empty()) {
        throw invalid_argument("Cannot divide an empty image into patches.");
    }
    if (m <= 0 || n <= 0) {
        throw invalid_argument("Grid dimensions m and n must be positive.");
    }
    if (image.rows % m != 0 || image.cols % n != 0) {
        throw invalid_argument("Image dimensions must be evenly divisible by m and n.");
    }

    int patch_height = image.rows / m;
    int patch_width = image.cols / n;

    vector<Mat> patches;
    patches.reserve(static_cast<size_t>(m) * n);

    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            Rect roi(c * patch_width, r * patch_height, patch_width, patch_height);
            patches.push_back(image(roi).clone());
        }
    }

    return patches;
}

cv::Mat safe_crop(const cv::Mat& image, const cv::Rect& roi) {
    if (image.empty()) {
        throw invalid_argument("Cannot safe-crop an empty image.");
    }

    cv::Rect clipped = clip_roi(roi, image.size());
    if (clipped.empty()) {
        return cv::Mat();
    }

    return crop_image(image, clipped);
}
