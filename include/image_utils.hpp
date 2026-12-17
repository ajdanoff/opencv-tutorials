#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

struct LetterBoxResult {
    cv::Mat image;
    double scale;
    int pad_left;
    int pad_top;
};

cv::Mat load_image(const std::string& path, cv::ImreadModes flag = cv::IMREAD_GRAYSCALE);
bool save_image(const std::string& path, cv::InputArray img, const std::vector<int> &params = std::vector<int>());
void resize_image(
    cv::InputArray src,
    cv::OutputArray dst,
    cv::Size dsize, double fx = (0.0), double fy = (0.0), int interpolation = cv::INTER_LINEAR);
cv::Mat resize_to_fit(cv::InputArray image, int max_width, int max_height, bool allow_upscale = false);
LetterBoxResult letterbox(
    cv::InputArray image,
    cv::Size target_size,
    const cv::Scalar& pad_color = cv::Scalar(114, 114, 114));
cv::Mat crop_image(
    const cv::Mat& image,
    int start_row,
    int end_row,
    int start_col, int end_col);
cv::Rect clip_roi(const cv::Rect& roi, cv::Size image_size);
cv::Rect clip_roi(const cv::Rect& roi, const cv::Mat& image);
cv::Mat crop_image(const cv::Mat& image, const cv::Rect& roi);
cv::Mat center_crop(const cv::Mat& image, cv::Size crop_size);
std::vector<cv::Mat> divide_image_to_patches(const cv::Mat& image, int m, int n);
cv::Mat safe_crop(const cv::Mat& image, const cv::Rect& roi);
cv::Mat rot_tr_image(
    const cv::Mat& image,
    double angle,
    double scale = 1.0,
    float tx = 0.0f,
    float ty = 0.0f,
    int interpolation = cv::INTER_LINEAR,
    const cv::Scalar& border_value = cv::Scalar()
);

cv::Mat rotate_bound(
    const cv::Mat& image,
    double angle,
    double scale = 1.0,
    int interpolation = cv::INTER_LINEAR,
    const cv::Scalar& border_value = cv::Scalar()
);

cv::Mat draw_line(
    const cv::Mat& image,
    cv::Point point_a,
    cv::Point point_b,
    cv::Scalar color,
    int thickness = 1,
    int line_type = cv::LINE_8);
cv::Mat draw_circle(
    const cv::Mat& image,
    cv::Point center,
    int radius,
    cv::Scalar color,
    int thickness = 1,
    int line_type = cv::LINE_8);
cv::Mat draw_rect(
    const cv::Mat& image,
    cv::Point start_point,
    cv::Point end_point,
    cv::Scalar color,
    int thickness = 1,
    int line_type = cv::LINE_8);
cv::Mat draw_ellipse(
    const cv::Mat& image,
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
    const cv::Mat& image,
    const std::string& text,
    cv::Point org,
    cv::Scalar text_color = cv::Scalar(255, 255, 255),
    double font_scale = 0.6,
    int thickness = 1,
    int font_face = cv::FONT_HERSHEY_SIMPLEX,
    const cv::Scalar& bg_color = cv::Scalar(-1, -1, -1),
    int line_type = cv::LINE_AA);
cv::Mat draw_polylines(
    const cv::Mat& image,
    const std::vector<std::vector<cv::Point>>& polygons,
    bool is_closed,
    cv::Scalar color,
    int thickness = 1,
    int line_type = cv::LINE_8);