#include "image_utils.hpp"
#include <algorithm>
#include <stdexcept>
#include <cmath>

using namespace std;
using namespace cv;

Mat load_image(const string &path, ImreadModes flag)
{
    Mat image = imread(path, flag);
    if (image.empty())
    {
        throw runtime_error("Failed to load image at: " + path);
    }
    return image;
}

bool save_image(const string &path, InputArray img, const vector<int> &params)
{
    if (img.empty())
    {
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
    int interpolation)
{
    if (src.empty())
    {
        throw invalid_argument("Cannot resize an empty source image.");
    }
    resize(src, dst, dsize, fx, fy, interpolation);
}

Mat resize_to_fit(InputArray image, int max_width, int max_height, bool allow_upscale)
{
    if (image.empty())
    {
        throw invalid_argument("Cannot resize an empty image.");
    }
    if (max_width <= 0 || max_height <= 0)
    {
        throw invalid_argument("max width and max height must be positive.");
    }

    Size orig = image.size();
    double width_ratio = static_cast<double>(max_width) / orig.width;
    double height_ratio = static_cast<double>(max_height) / orig.height;
    double scale = min(width_ratio, height_ratio);

    // if upscaling is disabled and the image already fits, return a copy unchanged
    if (!allow_upscale && scale >= 1.0)
    {
        return image.getMat().clone();
    }

    int new_width = max(1, static_cast<int>(round(orig.width * scale)));
    int new_height = max(1, static_cast<int>(round(orig.height * scale)));
    int interpolation = (scale < 1.0) ? INTER_AREA : INTER_LINEAR;

    Mat dst;
    resize(image, dst, Size(new_width, new_height), 0.0, 0.0, interpolation);
    return dst;
}

LetterBoxResult letterbox(InputArray image, Size target_size, const Scalar &pad_color)
{
    if (image.empty())
    {
        throw invalid_argument("Cannot letterbox an empty image.");
    }
    if (target_size.width <= 0 || target_size.height <= 0)
    {
        throw invalid_argument("target size dimensions must be positive.");
    }

    Size orig = image.size();

    // 1. Compute scale factor that fits inside target_size without distortion
    double scale = min(
        static_cast<double>(target_size.width) / orig.width,
        static_cast<double>(target_size.height) / orig.height);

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
    int left = pad_w / 2;
    int right = pad_w - left;

    // 4. Pad borders to reach exact target size
    Mat dst;
    copyMakeBorder(resized, dst, top, bottom, left, right, BORDER_CONSTANT, pad_color);

    return LetterBoxResult{dst, scale, left, top};
}

Mat crop_image(
    const Mat &image,
    int start_row,
    int end_row,
    int start_col, int end_col)
{
    if (image.empty())
    {
        throw invalid_argument("Cannot crop an empty image.");
    }
    if (start_row < 0 || start_col < 0 ||
        end_row > image.rows || end_col > image.cols ||
        start_row >= end_row || start_col >= end_col)
    {
        throw out_of_range("Crop coordinates are out of image bounds or invalid.");
    }
    Mat roi = image(Range(start_row, end_row), Range(start_col, end_col));
    return roi.clone();
}

cv::Rect clip_roi(const cv::Rect &roi, cv::Size image_size)
{
    if (image_size.width <= 0 || image_size.height <= 0)
    {
        throw invalid_argument("Image dimensions must be positive.");
    }

    cv::Rect bounds(0, 0, image_size.width, image_size.height);
    return roi & bounds;
}

cv::Rect clip_roi(const cv::Rect &roi, const cv::Mat &image)
{
    if (image.empty())
    {
        throw invalid_argument("Cannot clip ROI against an empty image.");
    }
    return clip_roi(roi, image.size());
}

Mat crop_image(const Mat &image, const Rect &roi)
{
    if (roi.width <= 0 || roi.height <= 0)
    {
        throw out_of_range("ROI width and heigth must be positive.");
    }
    return crop_image(
        image,
        roi.y,
        roi.y + roi.height,
        roi.x,
        roi.x + roi.width);
}

Mat center_crop(const Mat &image, Size crop_size)
{
    if (image.empty())
    {
        throw invalid_argument("Cannot center crop an empty image.");
    }
    if (crop_size.width <= 0 || crop_size.height <= 0)
    {
        throw out_of_range("Crop dimensions must be positive.");
    }
    if (crop_size.width > image.cols || crop_size.height > image.rows)
    {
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

vector<Mat> divide_image_to_patches(const Mat &image, int m, int n)
{
    if (image.empty())
    {
        throw invalid_argument("Cannot divide an empty image into patches.");
    }
    if (m <= 0 || n <= 0)
    {
        throw invalid_argument("Grid dimensions m and n must be positive.");
    }
    if (image.rows % m != 0 || image.cols % n != 0)
    {
        throw invalid_argument("Image dimensions must be evenly divisible by m and n.");
    }

    int patch_height = image.rows / m;
    int patch_width = image.cols / n;

    vector<Mat> patches;
    patches.reserve(static_cast<size_t>(m) * n);

    for (int r = 0; r < m; ++r)
    {
        for (int c = 0; c < n; ++c)
        {
            Rect roi(c * patch_width, r * patch_height, patch_width, patch_height);
            patches.push_back(image(roi).clone());
        }
    }

    return patches;
}

cv::Mat safe_crop(const cv::Mat &image, const cv::Rect &roi)
{
    if (image.empty())
    {
        throw invalid_argument("Cannot safe-crop an empty image.");
    }

    cv::Rect clipped = clip_roi(roi, image.size());
    if (clipped.empty())
    {
        return cv::Mat();
    }

    return crop_image(image, clipped);
}

cv::Mat rot_tr_image(
    const cv::Mat &image,
    double angle,
    double scale,
    float tx,
    float ty,
    int interpolaton,
    const cv::Scalar &border_value)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot transform an empty image.");
    }
    if (scale <= 0.0)
    {
        throw std::invalid_argument("Scale factor must be positive.");
    }

    // Rotate and scale around the center of the image (positive angle = counter-clockwise)
    cv::Point2f center(
        static_cast<float>(image.cols) / 2.0f,
        static_cast<float>(image.rows) / 2.0f);

    cv::Mat affine_mat = cv::getRotationMatrix2D(center, angle, scale);

    // Add translation offsets (tx, ty)
    affine_mat.at<double>(0, 2) += static_cast<double>(tx);
    affine_mat.at<double>(1, 2) += static_cast<double>(ty);

    cv::Mat dst;
    cv::warpAffine(
        image,
        dst,
        affine_mat,
        image.size(),
        interpolaton,
        cv::BORDER_CONSTANT,
        border_value);
    return dst;
}

cv::Mat rotate_bound(
    const cv::Mat &image,
    double angle,
    double scale,
    int interpolaton,
    const cv::Scalar &border_value)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot transform an empty image.");
    }
    if (scale <= 0.0)
    {
        throw std::invalid_argument("Scale factor must be positive.");
    }

    // Rotate and scale around the center of the image (positive angle = counter-clockwise)
    cv::Point2f center(
        static_cast<float>(image.cols) / 2.0f,
        static_cast<float>(image.rows) / 2.0f);

    cv::Mat affine_mat = cv::getRotationMatrix2D(center, angle, scale);

    // Extract |scale * cos(theta)| and |scale * sin(theta)| directly from the matrix
    double abs_cos = std::abs(affine_mat.at<double>(0, 0));
    double abs_sin = std::abs(affine_mat.at<double>(0, 1));

    // Compute expanded bounding box dimensions
    int bound_w = static_cast<int>(std::round(image.rows * abs_sin + image.cols * abs_cos));
    int bound_h = static_cast<int>(std::round(image.rows * abs_cos + image.cols * abs_sin));

    // Re-center the rotated image inside the new bounding box
    affine_mat.at<double>(0, 2) += (bound_w / 2.0) - center.x;
    affine_mat.at<double>(1, 2) += (bound_h / 2.0) - center.y;

    cv::Mat dst;
    cv::warpAffine(
        image,
        dst,
        affine_mat,
        cv::Size(bound_w, bound_h),
        interpolaton,
        cv::BORDER_CONSTANT,
        border_value);
    return dst;
}

cv::Mat draw_line(
    const cv::Mat &image,
    cv::Point point_a,
    cv::Point point_b,
    cv::Scalar color,
    int thickness,
    int line_type)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot draw line on an empty image.");
    }
    if (thickness <= 0)
    {
        throw std::invalid_argument("Line thickness must be positive.");
    }

    cv::Mat canvas = image.clone();
    cv::line(canvas, point_a, point_b, color, thickness, line_type);
    return canvas;
}

cv::Mat draw_circle(
    const cv::Mat &image,
    cv::Point center,
    int radius,
    cv::Scalar color,
    int thickness,
    int line_type)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot draw circle on an empty image.");
    }
    if (radius < 0)
    {
        throw std::invalid_argument("Circle radius cannot be negative.");
    }

    cv::Mat canvas = image.clone();
    // Note: thickness < 0 (e.g., cv::FILLED = -1) draws a filled circle
    cv::circle(canvas, center, radius, color, thickness, line_type);
    return canvas;
}

cv::Mat draw_rect(
    const cv::Mat &image,
    cv::Point start_point,
    cv::Point end_point,
    cv::Scalar color,
    int thickness,
    int line_type)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot draw rectange on an empty image.");
    }

    cv::Mat canvas = image.clone();
    // Note: thickness < 0 (e.g., cv::FILLED = -1) draws a filled rectangle
    cv::rectangle(canvas, start_point, end_point, color, thickness, line_type);
    return canvas;
}

cv::Mat draw_ellipse(
    const cv::Mat &image,
    cv::Point ellipse_center,
    cv::Point axis1,
    cv::Point axis2,
    int angle,
    int start_angle,
    int end_angle,
    cv::Scalar color,
    int thickness,
    int line_type)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot draw ellipse on an empty image.");
    }

    int major_len = static_cast<int>(std::round(cv::norm(axis1 - ellipse_center)));
    int minor_len = static_cast<int>(std::round(cv::norm(axis2 - ellipse_center)));

    cv::Mat canvas = image.clone();
    cv::ellipse(
        canvas,
        ellipse_center,
        cv::Size(major_len, minor_len),
        static_cast<double>(angle),
        static_cast<double>(start_angle),
        static_cast<double>(end_angle),
        color,
        thickness,
        line_type);
    return canvas;
}

cv::Mat draw_text(
    const cv::Mat &image,
    const std::string &text,
    cv::Point org,
    cv::Scalar text_color,
    double font_scale,
    int thickness,
    int font_face,
    const cv::Scalar &bg_color,
    int line_type)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot draw text on an empty image.");
    }
    if (font_scale <= 0.0 || thickness <= 0)
    {
        throw std::invalid_argument("font_scale and thickness must be positive.");
    }

    cv::Mat canvas = image.clone();
    if (text.empty())
    {
        return canvas;
    }

    // Draw optional background label box if bg_color is specified (bg_color[0] >= 0)
    if (bg_color[0] >= 0)
    {
        int baseline = 0;
        cv::Size text_size = cv::getTextSize(text, font_face, font_scale, thickness, &baseline);
        int pad = 4;

        cv::Point top_left(org.x - pad, org.y - text_size.height - pad);
        cv::Point bottom_right(org.x + text_size.width + pad, org.y + baseline + pad);

        cv::rectangle(canvas, top_left, bottom_right, bg_color, cv::FILLED, line_type);
    }

    cv::putText(canvas, text, org, font_face, font_scale, text_color, thickness, line_type);
    return canvas;
}

cv::Mat draw_polylines(
    const cv::Mat &image,
    const std::vector<std::vector<cv::Point>> &polygons,
    bool is_closed,
    cv::Scalar color,
    int thickness,
    int line_type)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot draw polylines on an empty image.");
    }
    if (thickness == 0)
    {
        throw std::invalid_argument("Thickness cannot be zero.");
    }

    cv::Mat canvas = image.clone();
    if (polygons.empty())
    {
        return canvas;
    }

    if (thickness < 0)
    {
        cv::fillPoly(canvas, polygons, color, line_type);
    }
    else
    {
        cv::polylines(canvas, polygons, is_closed, color, thickness, line_type);
    }

    return canvas;
}

cv::Mat convert_color(const cv::Mat &image, cv::ColorConversionCodes code)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot convert color of an empty image.");
    }
    cv::Mat dst;
    cv::cvtColor(image, dst, code);
    return dst;
}

cv::Mat bgr_to_rgb(const cv::Mat &image)
{
    if (image.channels() != 3)
    {
        throw std::invalid_argument("bgr_to_rgb requires a 3-channel image.");
    }
    return convert_color(image, cv::COLOR_BGR2RGB);
}

cv::Mat rgb_to_bgr(const cv::Mat &image)
{
    if (image.channels() != 3)
    {
        throw std::invalid_argument("rgb_to_bgr requires a 3-channel image.");
    }
    return convert_color(image, cv::COLOR_RGB2BGR);
}

cv::Mat bgr_to_gray(const cv::Mat &image)
{
    if (image.channels() != 3)
    {
        throw std::invalid_argument("bgr_to_gray requires a 3-channel image.");
    }
    return convert_color(image, cv::COLOR_BGR2GRAY);
}

cv::Mat gray_to_bgr(const cv::Mat &image)
{
    if (image.channels() != 1)
    {
        throw std::invalid_argument("gray_to_bgr requires a 1-channel image.");
    }
    return convert_color(image, cv::COLOR_GRAY2BGR);
}

cv::Mat bgr_to_hsv(const cv::Mat &image)
{
    if (image.channels() != 3)
    {
        throw std::invalid_argument("bgr_to_hsv requires a 3-channel image.");
    }
    return convert_color(image, cv::COLOR_BGR2HSV);
}

cv::Mat hsv_to_bgr(const cv::Mat &image)
{
    if (image.channels() != 3)
    {
        throw std::invalid_argument("hsv_to_bgr requires a 3-channel image.");
    }
    return convert_color(image, cv::COLOR_HSV2BGR);
}

cv::Mat bgr_to_lab(const cv::Mat &image)
{
    if (image.channels() != 3)
    {
        throw std::invalid_argument("bgr_to_lab requires a 3-channel image.");
    }
    return convert_color(image, cv::COLOR_BGR2Lab);
}

std::vector<cv::Mat> split_channels(const cv::Mat &image)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot split channels of en empty image.");
    }
    std::vector<cv::Mat> channels;
    cv::split(image, channels);
    return channels;
}

cv::Mat merge_channels(const std::vector<cv::Mat> &channels)
{
    if (channels.empty())
    {
        throw std::invalid_argument("Cannot merge an empty channel vector.");
    }

    cv::Size expected_size = channels[0].size();
    int expected_depth = channels[0].depth();

    for (const auto &ch : channels)
    {
        if (ch.empty() || ch.channels() != 1)
        {
            throw std::invalid_argument("Each element in channels must be a non-empty 1-channel matrix.");
        }
        if (ch.size() != expected_size || ch.depth() != expected_depth)
        {
            throw std::invalid_argument("All channels must have identical dimensions and bit depth.");
        }
    }

    cv::Mat dst;
    cv::merge(channels, dst);
    return dst;
}

cv::Mat extract_channel(const cv::Mat &image, int channel_idx)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot extract channel from an empty image.");
    }
    if (channel_idx < 0 || channel_idx >= image.channels())
    {
        throw std::out_of_range("Channel index is out of valid range.");
    }

    cv::Mat dst;
    cv::extractChannel(image, dst, channel_idx);
    return dst;
}

cv::Mat create_color_mask(
    const cv::Mat &image,
    const cv::Scalar &lower,
    const cv::Scalar &upper,
    bool convert_from_bgr)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot create color mask from an empty image.");
    }
    if (convert_from_bgr && image.channels() != 3)
    {
        throw std::invalid_argument("BGR-to-HSV conversion requires a 3-channel image.");
    }

    cv::Mat working = convert_from_bgr ? bgr_to_hsv(image) : image;
    cv::Mat mask;

    // Handle HSV hue wrap-around (e.g., red spanning [170, 179] and)
    if (convert_from_bgr && lower[0] > upper[0])
    {
        cv::Scalar lower_high(lower[0], lower[1], lower[2]);
        cv::Scalar upper_high(179.0, upper[1], upper[2]);

        cv::Scalar lower_low(0.0, lower[1], lower[2]);
        cv::Scalar upper_low(upper[0], upper[1], upper[2]);

        cv::Mat mask_high, mask_low;
        cv::inRange(working, lower_high, upper_high, mask_high);
        cv::inRange(working, lower_low, upper_low, mask_low);
        cv::bitwise_or(mask_high, mask_low, mask);
    }
    else
    {
        cv::inRange(working, lower, upper, mask);
    }

    return mask;
}

cv::Mat apply_mask(const cv::Mat &image, const cv::Mat &mask)
{
    if (image.empty() || mask.empty())
    {
        throw std::invalid_argument("Image and mask must not be empty.");
    }
    if (mask.type() != CV_8UC1)
    {
        throw std::invalid_argument("Mask must be a single-channel 8-bit matrix (CV_8UC1).");
    }
    if (image.size() != mask.size())
    {
        throw std::invalid_argument("Image and mask dimensions must match.");
    }

    cv::Mat dst;
    cv::bitwise_and(image, image, dst, mask);
    return dst;
}

cv::Mat adjust_brightness_contrast(
    const cv::Mat &image,
    double alpha,
    double beta)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot adjust brightness/contrast of an empty image.");
    }

    cv::Mat dst;
    cv::convertScaleAbs(image, dst, alpha, beta);
    return dst;
}

cv::Mat adjust_hsv(
    const cv::Mat &image,
    int hue_shift,
    double sat_scale,
    double val_scale)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot adjust HSV of an empty image.");
    }
    if (image.channels() != 3)
    {
        throw std::invalid_argument("adjust_hsv requires a 3-channel BGR image.");
    }
    if (sat_scale < 0.0 || val_scale < 0.0)
    {
        throw std::invalid_argument("Saturation and value scale factors must be non-negative.");
    }

    cv::Mat hsv = bgr_to_hsv(image);

    for (int r = 0; r < hsv.rows; ++r)
    {
        for (int c = 0; c < hsv.cols; ++c)
        {
            cv::Vec3b &pixel = hsv.at<cv::Vec3b>(r, c);

            // Wrap Hue cleanly within [0, 179] even for negative shifts
            int new_h = ((static_cast<int>(pixel[0]) + hue_shift) % 180 + 180) % 180;
            pixel[0] = static_cast<uchar>(new_h);
            pixel[1] = cv::saturate_cast<uchar>(pixel[1] * sat_scale);
            pixel[2] = cv::saturate_cast<uchar>(pixel[2] * val_scale);
        }
    }

    return hsv_to_bgr(hsv);
}

cv::Mat equalize_lightness_clahe(
    const cv::Mat &image,
    double clip_limit,
    cv::Size tile_grid_size)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot apply CLAHE to an empty image.");
    }
    if (image.channels() != 3)
    {
        throw std::invalid_argument("equalize_lightness_clahe requires a 3-channel BGR image.");
    }
    if (clip_limit <= 0.0 || tile_grid_size.width <= 0 || tile_grid_size.height <= 0)
    {
        throw std::invalid_argument("clip_limit and tile_grid_size must be positive.");
    }

    cv::Mat lab = bgr_to_lab(image);
    std::vector<cv::Mat> lab_planes;
    cv::split(lab, lab_planes);

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(clip_limit, tile_grid_size);
    clahe->apply(lab_planes[0], lab_planes[0]);

    cv::Mat merged_lab;
    cv::merge(lab_planes, merged_lab);

    return convert_color(merged_lab, cv::COLOR_Lab2BGR);
}

KMeansColorResult segment_colors_kmeans(
    const cv::Mat &image,
    int k,
    int max_iters,
    double epsilon,
    int attempts)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot segment an empty image.");
    }
    if (k <= 0)
    {
        throw std::invalid_argument("Number of clusters k must be positive.");
    }
    int total_pixels = image.rows * image.cols;
    if (k > total_pixels)
    {
        throw std::invalid_argument("Number of clusters k cannot exceed total pixel count.");
    }
    if (max_iters <= 0 || epsilon <= 0.0 || attempts <= 0)
    {
        throw std::invalid_argument("max_iters, epsilon, and attempts must be positive.");
    }

    // Ensure continuous memory before reshaping to (total_pixels x channels)
    cv::Mat continous_img = image.isContinuous() ? image : image.clone();
    cv::Mat samples = continous_img.reshape(1, total_pixels);
    samples.convertTo(samples, CV_32F);

    cv::Mat best_labels;
    cv::Mat centers_mat;
    cv::TermCriteria criteria(
        cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER,
        max_iters,
        epsilon);

    cv::kmeans(
        samples,
        k,
        best_labels,
        criteria,
        attempts,
        cv::KMEANS_PP_CENTERS,
        centers_mat);

    // Convert float centroids back to 8-bit color values
    cv::Mat centers_u8;
    centers_mat.convertTo(centers_u8, CV_8U);

    int channels = image.channels();
    std::vector<cv::Scalar> centers;
    centers.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i)
    {
        cv::Scalar color(0, 0, 0, 0);
        for (int c = 0; c < std::min(channels, 4); ++c)
        {
            color[c] = centers_u8.at<uchar>(i, c);
        }
        centers.push_back(color);
    }

    // Reconstruct quantized image by mapping each pixel label to its centroid
    cv::Mat quantized_flat(total_pixels, channels, CV_8U);
    for (int i = 0; i < total_pixels; ++i)
    {
        int cluster_idx = best_labels.at<int>(i, 0);
        for (int c = 0; c < channels; ++c)
        {
            quantized_flat.at<uchar>(i, c) = centers_u8.at<uchar>(cluster_idx, c);
        }
    }

    cv::Mat quantized_image = quantized_flat.reshape(channels, image.rows).clone();
    cv::Mat labels_2d = best_labels.reshape(1, image.rows).clone();

    return KMeansColorResult{quantized_image, labels_2d, centers};
}

cv::Mat apply_convolution(
    const cv::Mat &image,
    const cv::Mat &kernel,
    int ddepth,
    cv::BorderTypes border_type)
{
    if (image.empty() || kernel.empty())
    {
        throw std::invalid_argument("Image and kernel must not be empty.");
    }
    if (kernel.channels() != 1)
    {
        throw std::invalid_argument("Convolution kernel must be single-channel matrix.");
    }

    cv::Mat dst;
    cv::filter2D(image, dst, ddepth, kernel, cv::Point(-1, -1), 0.0, border_type);
    return dst;
}

cv::Mat apply_box_blur(
    const cv::Mat &image,
    cv::Size ksize,
    cv::BorderTypes border_type)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot blur an empty image.");
    }
    if (ksize.width <= 0 || ksize.height <= 0)
    {
        throw std::invalid_argument("Kernel dimensions must be positive.");
    }

    cv::Mat dst;
    cv::blur(image, dst, ksize, cv::Point(-1, -1), border_type);
    return dst;
}

cv::Mat apply_gaussian_blur(
    const cv::Mat &image,
    cv::Size ksize,
    double sigma_x,
    double sigma_y,
    cv::BorderTypes border_type)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot apply a Gaussian blur an empty image.");
    }
    if (ksize.width <= 0 || ksize.height <= 0 ||
        ksize.width % 2 == 0 || ksize.height % 2 == 0)
    {
        throw std::invalid_argument("Kernel dimensions must be positive odd integers.");
    }
    if (sigma_x < 0.0 || sigma_y < 0.0)
    {
        throw std::invalid_argument("Gaussian sigma values must be non-negative.");
    }

    cv::Mat dst;
    cv::GaussianBlur(image, dst, ksize, sigma_x, sigma_y, border_type);
    return dst;
}

cv::Mat apply_median_blur(
    const cv::Mat &image,
    int ksize)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot apply median blur to an empty image.");
    }
    if (ksize <= 1 || ksize % 2 == 0)
    {
        throw std::invalid_argument("Median blur ksize must be an odd integer greater than 1.");
    }
    if (ksize > 5 && image.depth() != CV_8U)
    {
        throw std::invalid_argument("Median blur with ksize > 5 only supports CV_8U images.");
    }

    cv::Mat dst;
    cv::medianBlur(image, dst, ksize);
    return dst;
}

cv::Mat apply_bilateral_filter(
    const cv::Mat &image,
    int diameter,
    double sigma_color,
    double sigma_space,
    cv::BorderTypes border_type)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot apply bilateral filter to an empty image.");
    }
    if (image.channels() != 1 && image.channels() != 3)
    {
        throw std::invalid_argument("Bilateral filter only supports 1-channel or 3-channel images.");
    }
    if (image.depth() != CV_8U && image.depth() != CV_32F)
    {
        throw std::invalid_argument("Bilateral filter only supports CV_8U or CV_32F images.");
    }

    cv::Mat dst;
    cv::bilateralFilter(image, dst, diameter, sigma_color, sigma_space, border_type);
    return dst;
}

cv::Mat apply_threshold(
    const cv::Mat &image,
    double thresh,
    double max_val,
    int type)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot threshold an empty image.");
    }

    // Otsu and trianle flags require 8-bit single-channel input
    bool uses_auto_thresh = (type & cv::THRESH_OTSU) || (type & cv::THRESH_TRIANGLE);
    cv::Mat working = image;
    if (uses_auto_thresh && image.channels() == 3)
    {
        working = bgr_to_gray(image);
    }
    else if (uses_auto_thresh && working.type() != CV_8UC1)
    {
        throw std::invalid_argument("Otsu and triangle thresholding require a CV_8UC1 or 3-channel BGR image.");
    }

    cv::Mat dst;
    cv::threshold(working, dst, thresh, max_val, type);
    return dst;
}

cv::Mat apply_adaptive_threshold(
    const cv::Mat &image,
    double max_val,
    int adaptive_method,
    int threshold_type,
    int block_size,
    double c)
{
    if (image.empty())
    {
        throw std::invalid_argument("Cannot apply adaptive threshold to an empty image.");
    }
    if (threshold_type != cv::THRESH_BINARY && threshold_type != cv::THRESH_BINARY_INV)
    {
        throw std::invalid_argument("Adaptive threshold only supports THRESH_BINARY or THRESH_BINARY_INV.");
    }
    if (block_size <= 1 || block_size % 2 == 0)
    {
        throw std::invalid_argument("Adaptive threshold block_size must be an odd integer greater than 1.");
    }

    // Automatically convert 3-channel BGR to grayscale if needed
    cv::Mat gray = (image.channels() == 3) ? bgr_to_gray(image) : image;
    if (gray.type() != CV_8UC1)
    {
        throw std::invalid_argument("Adaptive threshold requires a CV_8UC1 or 3-channel BGR image.");
    }

    cv::Mat dst;
    cv::adaptiveThreshold(gray, dst, max_val, adaptive_method, threshold_type, block_size, c);
    return dst;
}
