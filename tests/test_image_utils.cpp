#include <gtest/gtest.h>
#include "image_utils.hpp"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

class LoadImageTest : public ::testing::Test {
    protected:
    std::string temp_image_path = "temp_test_image.png";

    // Runs before each TEST_F
    void SetUp() override {
        // Create a 10x10 3-channel (BGR) blue image and save it
        cv::Mat dummy(10, 10, CV_8UC3, cv::Scalar(255, 0, 0));
        cv::imwrite(temp_image_path, dummy);
    }

    // Runs after each TEST_F
    void TearDown() override {
        if (fs::exists(temp_image_path)) {
            fs::remove(temp_image_path);
        }
    }

};

// 1. Test default grayscale behaviour
TEST_F(LoadImageTest, LoadsGrayscaleByDefault) {
    cv::Mat img = load_image(temp_image_path);

    EXPECT_FALSE(img.empty());
    EXPECT_EQ(img.rows, 10);
    EXPECT_EQ(img.cols, 10);
    EXPECT_EQ(img.channels(), 1); // grayscale has one channel
}

// 2. Test explicit color flag
TEST_F(LoadImageTest, LoadsColorWhenSpecified) {
    cv::Mat img = load_image(temp_image_path, cv::IMREAD_COLOR);

    EXPECT_FALSE(img.empty());
    EXPECT_EQ(img.channels(), 3); // BGR has 3 channels
}

// 3. Test error handling on missing file
TEST_F(LoadImageTest, ThrowsExceptionWhenFileDoesNotExist) {
    EXPECT_THROW(load_image("non_existent_file.png"), std::runtime_error);
}

class SaveImageTest: public ::testing::Test {
    protected:
    std::string output_path = "temp_saved_image.jpg";

    void TearDown() override {
        if (fs::exists(output_path)) {
            fs::remove(output_path);
        }
    }
};

// 1. Test standard save
TEST_F(SaveImageTest, SavesValidImageSuccessfully) {
    cv::Mat img(20, 20, CV_8UC3, cv::Scalar(0, 255, 0));

    EXPECT_TRUE(save_image(output_path, img));
    EXPECT_TRUE(fs::exists(output_path));

}

// 2. Test empty image handling
TEST_F(SaveImageTest, SavesWithCompressionParams) {
    cv::Mat img(50, 50, CV_8UC3, cv::Scalar(100, 150, 200));
    std::vector<int> jpeg_params = {cv::IMWRITE_JPEG_QUALITY, 50};

    EXPECT_TRUE(save_image(output_path, img, jpeg_params));
    EXPECT_TRUE(fs::exists(output_path));

}

// 3. Test empty image handling
TEST_F(SaveImageTest, ReturnsFalseForEmptyImage) {
    cv::Mat empty_img;

    EXPECT_FALSE(save_image(output_path, empty_img));
    EXPECT_FALSE(fs::exists(output_path));
}

// 4. Test round-trip preserves pixel data loss
TEST_F(SaveImageTest, RoundTripPreservesPixelDataLossLessly) {
    std::string png_path = "temp_roundtrip.png";
    
    // 1. create a 2x2 BGR image with distinct pixel values
    cv::Mat original(2, 2, CV_8UC3);
    original.at<cv::Vec3b>(0, 0) = cv::Vec3b(10, 20, 30);
    original.at<cv::Vec3b>(0, 1) = cv::Vec3b(40, 50, 60);
    original.at<cv::Vec3b>(1, 0) = cv::Vec3b(70, 80, 90);
    original.at<cv::Vec3b>(1, 1) = cv::Vec3b(100, 110, 120);

    // 2. save and reload the image
    ASSERT_TRUE(save_image(png_path, original));
    cv::Mat reloaded = load_image(png_path, cv::IMREAD_COLOR);

    // 3. verify dimensions and type match
    ASSERT_EQ(original.size(), reloaded.size());
    ASSERT_EQ(original.type(), reloaded.type());

    // 4. compre pixel-by-pixel accross all 3 channels
    cv::Mat diff;
    cv::absdiff(original, reloaded, diff);

    // reshape multi-channel diff to 1 channel so countNonZero checks all
    int non_zero_pixels = cv::countNonZero(diff.reshape(1));
    EXPECT_EQ(non_zero_pixels, 0);

    // clean up temporary file
    if (fs::exists(png_path)) {
        fs::remove(png_path);
    }

}

class ResizeImageTest : public ::testing::Test {
    protected:
    cv::Mat src;
    cv::Mat dst;

    void SetUp() override {
        src = cv::Mat(100, 200, CV_8UC3, cv::Scalar(100, 150, 200));
    }
};


// 1. test resizing to explicit width and height
TEST_F(ResizeImageTest, ResizesToExplicitDimensions) {

    resize_image(src, dst, cv::Size(50, 25));

    EXPECT_FALSE(dst.empty());
    EXPECT_EQ(dst.cols, 50);
    EXPECT_EQ(dst.rows, 25);
    EXPECT_EQ(dst.type(), src.type());
}

// 2. test resizing using scale factors (dsize must be 0x0)
TEST_F(ResizeImageTest, ResizesUsingScaleFactors) {
    resize_image(src, dst, cv::Size(0, 0), 0.5, 2.0, cv::INTER_NEAREST);

    EXPECT_EQ(dst.cols, 100); // 100 * 0.5
    EXPECT_EQ(dst.rows, 200); // 100 * 2.0
}

// 3. test empty input validation
TEST_F(ResizeImageTest, ThrowsOnEmptySrcImage) {
    cv::Mat empty_src;

    EXPECT_THROW(resize_image(empty_src, dst, cv::Size(10, 10)), std::invalid_argument);
}

// 1. Nearest-neighbor preserves exact original pixel values (no blending)
TEST_F(ResizeImageTest, NearestInterpolationPreservesExactValues) {
    // 2x2 grayscale checkerboard: [0, 255, 255, 0]
    cv::Mat checkerboard = (cv::Mat_<uchar>(2, 2) << 0, 255, 255, 0);

    resize_image(checkerboard, dst, cv::Size(4, 4), 0.0, 0.0, cv::INTER_NEAREST);

    ASSERT_EQ(dst.size(), cv::Size(4, 4));

    // Every pixel in dst must sctrictly remain either 0 or 255
    for (int r = 0; r < dst.rows; ++r) {
        for (int c = 0; c < dst.cols; ++c) {
            uchar val = dst.at<uchar>(r, c);
            EXPECT_TRUE(val == 0 || val == 255) << "Unexpected blended value at (" << r << "," << c << "): " << int(val);

        }
    } 
}

// 2. Bilinear interpolation blends neighboring pixels into intermediate values
TEST_F(ResizeImageTest, LinearInterpolationBlendsTransitions) {
    // 2x2 horizontal gradient: left column 0, right column 200
    cv::Mat step = (cv::Mat_<uchar>(2, 2) << 0, 200, 0, 200);

    resize_image(step, dst, cv::Size(4, 4), 0.0, 0.0, cv::INTER_LINEAR);

    ASSERT_EQ(dst.size(), cv::Size(4, 4));
    // inner columns (col 1 and col 2) sit between 0 and 200, so they must be blended (50 and 150)
    EXPECT_EQ(dst.at<uchar>(0, 0), 0);
    EXPECT_EQ(dst.at<uchar>(0, 1), 50);
    EXPECT_EQ(dst.at<uchar>(0, 2), 150);
    EXPECT_EQ(dst.at<uchar>(0, 3), 200); 
}

TEST(ResizeToFitTest, DownscalesPreservingAspectRatioWidthConstrained) {
    // 400x200 (2:1 aspect ratio) into 100x100 box -> should become 100x50
    cv::Mat src(200, 400, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat dst = resize_to_fit(src, 100, 100);

    EXPECT_EQ(dst.cols, 100);
    EXPECT_EQ(dst.rows, 50);
}

TEST(ResizeToFitTest, DownscalesPreservingAspectRatioHeightConstrained) {
    // 200x400 (1:2 aspect ratio) into 100x100 box -> should become 50x100
    cv::Mat src(400, 200, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat dst = resize_to_fit(src, 100, 100);

    EXPECT_EQ(dst.cols, 50);
    EXPECT_EQ(dst.rows, 100);
}

TEST(ResizeToFitTest, DoesNotUpscaleByDefault) {
    // 50x40 already fits inside 200x200 -> remains 50x40
    cv::Mat src(40, 50, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat dst = resize_to_fit(src, 200, 200);

    EXPECT_EQ(dst.cols, 50);
    EXPECT_EQ(dst.rows, 40);
}

TEST(ResizeToFitTest, UpscalesWhenAllowed) {
    // 50x25 (2:1) into 200x200 with allow_upscale = true -> becomes 200x100
    cv::Mat src(25, 50, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat dst = resize_to_fit(src, 200, 200, true);

    EXPECT_EQ(dst.cols, 200);
    EXPECT_EQ(dst.rows, 100);
}

TEST(ResizeToFitTest, ThrowsOnInvalidArguments) {
    cv::Mat src(50, 50, CV_8UC1);
    EXPECT_THROW(resize_to_fit(cv::Mat(), 100, 100), std::invalid_argument);
    EXPECT_THROW(resize_to_fit(src, 0, 100), std::invalid_argument);
    EXPECT_THROW(resize_to_fit(src, 100, -5), std::invalid_argument);

}

TEST(LetterBoxTest, LandscapeInputReturnsCorrectImageAndMetadata) {
    // 200x100 white image into 100x100 target -> scales to 100x50, pads 25px top & 25px bottom
    cv::Mat src(100, 200, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::Scalar pad_color(10, 20, 30);

    LetterBoxResult res = letterbox(src, cv::Size(100, 100), pad_color);

    ASSERT_EQ(res.image.size(), cv::Size(100, 100));
    EXPECT_DOUBLE_EQ(res.scale, 0.5);
    EXPECT_EQ(res.pad_left, 0);
    EXPECT_EQ(res.pad_top, 25);

    // Top border pixel should be pad_color
    EXPECT_EQ(res.image.at<cv::Vec3b>(0, 50), cv::Vec3b(10, 20, 30));
    // Center pixel should be original white image
    EXPECT_EQ(res.image.at<cv::Vec3b>(50, 50), cv::Vec3b(255, 255, 255));
    // Bottom border pixel shoud be pad_color
    EXPECT_EQ(res.image.at<cv::Vec3b>(99, 50), cv::Vec3b(10, 20, 30));
}

TEST(LetterBoxTest, PortraitInputReturnsCorrectImageAndMetadata) {
    // 100x200 white image into 100x100 target -> scales to 50x100, pads 25px top & 25px bottom
    cv::Mat src(200, 100, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::Scalar pad_color(50, 60, 70);
    
    auto [dst, scale, pad_left, pad_top]= letterbox(src, cv::Size(100, 100), pad_color);

    ASSERT_EQ(dst.size(), cv::Size(100, 100));
    EXPECT_DOUBLE_EQ(scale, 0.5);
    EXPECT_EQ(pad_left, 25);
    EXPECT_EQ(pad_top, 0);

    // Top border pixel should be pad_color
    EXPECT_EQ(dst.at<cv::Vec3b>(50, 0), cv::Vec3b(50, 60, 70));
    // Center pixel should be original white image
    EXPECT_EQ(dst.at<cv::Vec3b>(50, 50), cv::Vec3b(255, 255, 255));
    // Bottom border pixel shoud be pad_color
    EXPECT_EQ(dst.at<cv::Vec3b>(50, 99), cv::Vec3b(50, 60, 70));
}

TEST(LetterBoxTest, HandlesGrayscaleImages) {
    cv::Mat gray_src(100, 200, CV_8UC1, cv::Scalar(200));
    auto [dst, scale, pad_left, pad_top] = letterbox(gray_src, cv::Size(100, 100), cv::Scalar(50));

    ASSERT_EQ(dst.size(), cv::Size(100, 100));
    EXPECT_EQ(dst.channels(), 1);
    EXPECT_EQ(dst.at<uchar>(0, 50), 50);
    EXPECT_EQ(dst.at<uchar>(50, 50), 200);
}

