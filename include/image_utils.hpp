#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

struct LetterBoxResult
{
    cv::Mat image;
    double scale;
    int pad_left;
    int pad_top;
};

cv::Mat load_image(const std::string &path, cv::ImreadModes flag = cv::IMREAD_GRAYSCALE);
bool save_image(const std::string &path, cv::InputArray img, const std::vector<int> &params = std::vector<int>());
void resize_image(
    cv::InputArray src,
    cv::OutputArray dst,
    cv::Size dsize, double fx = (0.0), double fy = (0.0), int interpolation = cv::INTER_LINEAR);
cv::Mat resize_to_fit(cv::InputArray image, int max_width, int max_height, bool allow_upscale = false);
LetterBoxResult letterbox(
    cv::InputArray image,
    cv::Size target_size,
    const cv::Scalar &pad_color = cv::Scalar(114, 114, 114));
cv::Mat crop_image(
    const cv::Mat &image,
    int start_row,
    int end_row,
    int start_col, int end_col);
cv::Rect clip_roi(const cv::Rect &roi, cv::Size image_size);
cv::Rect clip_roi(const cv::Rect &roi, const cv::Mat &image);
cv::Mat crop_image(const cv::Mat &image, const cv::Rect &roi);
cv::Mat center_crop(const cv::Mat &image, cv::Size crop_size);
std::vector<cv::Mat> divide_image_to_patches(const cv::Mat &image, int m, int n);
cv::Mat safe_crop(const cv::Mat &image, const cv::Rect &roi);
cv::Mat rot_tr_image(
    const cv::Mat &image,
    double angle,
    double scale = 1.0,
    float tx = 0.0f,
    float ty = 0.0f,
    int interpolation = cv::INTER_LINEAR,
    const cv::Scalar &border_value = cv::Scalar());

cv::Mat rotate_bound(
    const cv::Mat &image,
    double angle,
    double scale = 1.0,
    int interpolation = cv::INTER_LINEAR,
    const cv::Scalar &border_value = cv::Scalar());

cv::Mat draw_line(
    const cv::Mat &image,
    cv::Point point_a,
    cv::Point point_b,
    cv::Scalar color,
    int thickness = 1,
    int line_type = cv::LINE_8);
cv::Mat draw_circle(
    const cv::Mat &image,
    cv::Point center,
    int radius,
    cv::Scalar color,
    int thickness = 1,
    int line_type = cv::LINE_8);
cv::Mat draw_rect(
    const cv::Mat &image,
    cv::Point start_point,
    cv::Point end_point,
    cv::Scalar color,
    int thickness = 1,
    int line_type = cv::LINE_8);
cv::Mat draw_ellipse(
    const cv::Mat &image,
    cv::Point ellipse_center,
    cv::Point axis1,
    cv::Point axis2,
    int angle,
    int start_angle,
    int end_angle,
    cv::Scalar color,
    int thickness = 1,
    int line_type = cv::LINE_8);
cv::Mat draw_text(
    const cv::Mat &image,
    const std::string &text,
    cv::Point org,
    cv::Scalar text_color = cv::Scalar(255, 255, 255),
    double font_scale = 0.6,
    int thickness = 1,
    int font_face = cv::FONT_HERSHEY_SIMPLEX,
    const cv::Scalar &bg_color = cv::Scalar(-1, -1, -1),
    int line_type = cv::LINE_AA);
cv::Mat draw_polylines(
    const cv::Mat &image,
    const std::vector<std::vector<cv::Point>> &polygons,
    bool is_closed,
    cv::Scalar color,
    int thickness = 1,
    int line_type = cv::LINE_8);

// color space conversions
cv::Mat convert_color(const cv::Mat &image, cv::ColorConversionCodes code);
cv::Mat bgr_to_rgb(const cv::Mat &image);
cv::Mat rgb_to_bgr(const cv::Mat &image);
cv::Mat bgr_to_gray(const cv::Mat &image);
cv::Mat gray_to_bgr(const cv::Mat &image);
cv::Mat bgr_to_hsv(const cv::Mat &image);
cv::Mat hsv_to_bgr(const cv::Mat &image);
cv::Mat bgr_to_lab(const cv::Mat &image);

// channel splitting, merging and extraction
std::vector<cv::Mat> split_channels(const cv::Mat &image);
cv::Mat merge_channels(const std::vector<cv::Mat> &channels);
cv::Mat extract_channel(const cv::Mat &image, int channel_idx);

// color masking & segmentation
cv::Mat create_color_mask(
    const cv::Mat &image,
    const cv::Scalar &lower,
    const cv::Scalar &upper,
    bool convert_from_bgr = true);

cv::Mat apply_mask(const cv::Mat &image, const cv::Mat &mask);

// photometric & illumination adjustments
cv::Mat adjust_brightness_contrast(
    const cv::Mat &image,
    double alpha = 1.0,
    double beta = 0.0);

cv::Mat adjust_hsv(
    const cv::Mat &image,
    int hue_shift = 0,
    double sat_scale = 1.0,
    double val_scale = 1.0);

cv::Mat equalize_lightness_clahe(
    const cv::Mat &image,
    double clip_limit = 2.0,
    cv::Size tile_grid_size = cv::Size(0, 0));

struct KMeansColorResult
{
    cv::Mat quantized_image;         // Image with each pixel replaced by its cluster centroid color (CV_8U)
    cv::Mat labels;                  // 2D matrix of cluster indices [0..k-1] matching input size (CV_32S)
    std::vector<cv::Scalar> centers; // Dominant colors (centroids) for each cluster
};

KMeansColorResult segment_colors_kmeans(
    const cv::Mat &image,
    int k,
    int max_iters = 20,
    double epsilon = 1.0,
    int attempts = 3);

// Convolutional filtering & smoothing
cv::Mat apply_convolution(
    const cv::Mat &image,
    const cv::Mat &kernel,
    int ddepth = -1,
    cv::BorderTypes border_type = cv::BORDER_DEFAULT);

cv::Mat apply_box_blur(
    const cv::Mat &image,
    cv::Size ksize = cv::Size(3, 3),
    cv::BorderTypes border_type = cv::BORDER_DEFAULT);

cv::Mat apply_gaussian_blur(
    const cv::Mat &image,
    cv::Size ksize = cv::Size(3, 3),
    double sigma_x = 0.0,
    double sigma_y = 0.0,
    cv::BorderTypes border_type = cv::BORDER_DEFAULT);

cv::Mat apply_median_blur(
    const cv::Mat &image,
    int ksize = 3);

cv::Mat apply_bilateral_filter(
    const cv::Mat &image,
    int diameter = 5,
    double sigma_color = 50.0,
    double sigma_space = 50.0,
    cv::BorderTypes border_type = cv::BORDER_DEFAULT);

cv::Mat apply_threshold(
    const cv::Mat &image,
    double thresh = 177.0,
    double max_val = 255.0,
    int type = cv::THRESH_BINARY);

cv::Mat apply_adaptive_threshold(
    const cv::Mat &image,
    double max_val = 255.0,
    int adaptive_method = cv::ADAPTIVE_THRESH_GAUSSIAN_C,
    int threshold_type = cv::THRESH_BINARY,
    int block_size = 11,
    double c = 2.0);
