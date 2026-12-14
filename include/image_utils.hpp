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
