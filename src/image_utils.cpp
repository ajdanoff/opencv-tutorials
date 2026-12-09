#include "image_utils.hpp"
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

