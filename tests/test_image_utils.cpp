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

TEST(CropImageTest, ExtractsExpectedSubregion) {
    // 4x4 grayscale matrix with values 0..15
    cv::Mat src(4, 4, CV_8UC1);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            src.at<uchar>(r, c) = static_cast<uchar>(r * 4 + c);
        }
    }

    // Crop rows [1, 3) and cols [2, 4) -> 2x2 matrix
    // row 1: cols 2, 3 -> 6, 7
    // row 2: cols 2, 3 -> 10, 11
    cv::Mat cropped = crop_image(src, 1, 3, 2, 4);

    ASSERT_EQ(cropped.rows, 2);
    ASSERT_EQ(cropped.cols, 2);
    EXPECT_EQ(cropped.at<uchar>(0, 0), 6);
    EXPECT_EQ(cropped.at<uchar>(0, 1), 7);
    EXPECT_EQ(cropped.at<uchar>(1, 0), 10);
    EXPECT_EQ(cropped.at<uchar>(1, 1), 11);
}

TEST(CropImageTest, ReturnsIndependentCopy) {
    cv::Mat src(4, 4, CV_8UC1, cv::Scalar(100));
    cv::Mat cropped = crop_image(src, 0, 2, 0, 2);

    // Modifying cropped image must not alter src
    cropped.at<uchar>(0, 0) = 255;
    EXPECT_EQ(src.at<uchar>(0, 0), 100);
}

TEST(CropImageTest, ThrowsInvalidOrOutOfBoundsIndices) {
    cv::Mat src(10, 10, CV_8UC1);

    EXPECT_THROW(crop_image(cv::Mat(), 0, 5, 0, 5), std::invalid_argument);
    EXPECT_THROW(crop_image(src, -1, 5, 0, 5), std::out_of_range);
    EXPECT_THROW(crop_image(src, 0, 11, 0, 5), std::out_of_range);
    EXPECT_THROW(crop_image(src, 5, 5, 0, 5), std::out_of_range); // empty range
    EXPECT_THROW(crop_image(src, 0, 5, 6, 4), std::out_of_range); // start > end

}

TEST(CropImageTest, RectOverloadExtractsExpectedSubregion) {
    cv::Mat src(4, 4, CV_8UC1);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            src.at<uchar>(r, c) = static_cast<uchar>(r * 4 + c);
        }
    }

    // Rect(x=2, y=1, with=2, height=2) -> rows [1,3), cols [2,4)
    cv::Rect roi(2, 1, 2, 2);
    cv::Mat cropped = crop_image(src, roi);

    ASSERT_EQ(cropped.size(), cv::Size(2, 2));
    EXPECT_EQ(cropped.at<uchar>(0, 0), 6);
    EXPECT_EQ(cropped.at<uchar>(0, 1), 7);
    EXPECT_EQ(cropped.at<uchar>(1, 0), 10);
    EXPECT_EQ(cropped.at<uchar>(1, 1), 11);
}

TEST(CropImageTest, RectOverloadThrowsOnInvalidRect) {
    cv::Mat src(10, 10, CV_8UC1);

    EXPECT_THROW(crop_image(src, -1, 5, 0, 5), std::out_of_range);
    EXPECT_THROW(crop_image(src, 6, 0, 5, 5), std::out_of_range); // x + width > 10
    EXPECT_THROW(crop_image(src, 0, 0, 0, 5), std::out_of_range); // zero width
}

TEST(CropImageTest, ExtractsCenteredRegion) {
    // 4x4 matrix: center 2x2 is rows [1,3), cols [1,3) -> values 5, 6, 9, 10
    cv::Mat src(4, 4, CV_8UC1);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            src.at<uchar>(r, c) = static_cast<uchar>(r * 4 + c);
        }
    }

    cv::Mat cropped = center_crop(src, cv::Size(2, 2));

    ASSERT_EQ(cropped.size(), cv::Size(2, 2));
    EXPECT_EQ(cropped.at<uchar>(0, 0), 5);
    EXPECT_EQ(cropped.at<uchar>(0, 1), 6);
    EXPECT_EQ(cropped.at<uchar>(1, 0), 9);
    EXPECT_EQ(cropped.at<uchar>(1, 1), 10);
}

TEST(CropImageTest, ThrowsWhenCropExceedsImageSize) {
    cv::Mat src(10, 10, CV_8UC1);

    EXPECT_THROW(center_crop(cv::Mat(), cv::Size(5, 5)), std::invalid_argument);
    EXPECT_THROW(center_crop(src, cv::Size(12, 5)), std::out_of_range);
    EXPECT_THROW(center_crop(src, cv::Size(5, 12)), std::out_of_range);
    EXPECT_THROW(center_crop(src, cv::Size(0, 5)), std::out_of_range);
}

TEST(DivideImageToPatchesTest, DividesImageIntoExpectedGridInRowMajorOrder) {
    // 4x6 image divided into m=2 rows, n=3 cols -> 6 patches of size 2x2
    cv::Mat src(4, 6, CV_8UC1);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 6; ++c) {
            src.at<uchar>(r, c) = static_cast<uchar>(r * 6 + c);
        }
    }

    std::vector<cv::Mat> patches = divide_image_to_patches(src, 2, 3);

    ASSERT_EQ(patches.size(), 6);
    for (const auto& patch: patches) {
        EXPECT_EQ(patch.rows, 2);
        EXPECT_EQ(patch.cols, 2);
    }

    // Patch 0 (top-left): rows [0,2), cols [0,2) -> top-left pixel is 0
    EXPECT_EQ(patches[0].at<uchar>(0, 0), 0);
    // Patch 1 (top-middle): rows [0,2), cols [2,4) -> top-left pixel is 2
    EXPECT_EQ(patches[1].at<uchar>(0, 0), 2);
    // Patch 3 (bottom-left): rows [2,4), cols [0,2) -> top-left pixel is 12
    EXPECT_EQ(patches[3].at<uchar>(0, 0), 12);
    // Patch 5 (bottom-right): rows [2,4), cols [4,6) -> bottom-right pixel is 23
    EXPECT_EQ(patches[5].at<uchar>(1, 1), 23);
}

TEST(DivideImageToPatchesTest, PatchesAreIndependentCopies) {
    cv::Mat src(4, 4, CV_8UC1, cv::Scalar(50));
    auto patches = divide_image_to_patches(src, 2, 2);

    patches[0].at<uchar>(0, 0) = 255;
    EXPECT_EQ(src.at<uchar>(0, 0), 50);
}

TEST(DivideImageToPatchesTest, ThrowsOnInvalidInputsOrNonDivisibleDimensions) {
    cv::Mat src(10, 12, CV_8UC1);

    EXPECT_THROW(divide_image_to_patches(cv::Mat(), 2, 2), std::invalid_argument);
    EXPECT_THROW(divide_image_to_patches(src, 0, 2), std::invalid_argument);
    EXPECT_THROW(divide_image_to_patches(src, 2, -1), std::invalid_argument);
    EXPECT_THROW(divide_image_to_patches(src, 3, 2), std::invalid_argument);
    EXPECT_THROW(divide_image_to_patches(src, 2, 5), std::invalid_argument);
}

TEST(ClipRoiTest, KeepsInteriorRoiUnchanged) {
    cv::Size img_size(100, 100);
    cv::Rect roi(10, 20, 30, 40);

    cv::Rect clipped = clip_roi(roi, img_size);
    EXPECT_EQ(clipped, roi);
}

TEST(ClipRoiTest, ClipsNegativeTopLeftCoordinates) {
    cv::Size img_size(100, 100);
    // Starts at (-10, -20) with size 50x60 -> clipped to (0, 0) with size 40x40
    cv::Rect roi(-10, -20, 50, 60);

    cv::Rect clipped = clip_roi(roi, img_size);
    EXPECT_EQ(clipped, cv::Rect(0, 0, 40, 40));
}

TEST(ClipRoiTest, ClipsBottomRightOverflow) {
    cv::Size img_size(100, 80);
    // Starts at (70, 50) with size 50x50 -> clipped to (70, 50) with size 30x30
    cv::Rect roi(70, 50, 50, 50);

    cv::Rect clipped = clip_roi(roi, img_size);
    EXPECT_EQ(clipped, cv::Rect(70, 50, 30, 30));
}

TEST(ClipRoiTest, ReturnsEmptyRectWhenCompletelyOutside) {
    cv::Size img_size(100, 100);

    EXPECT_TRUE(clip_roi(cv::Rect(120, 120, 30, 30), img_size).empty());
    EXPECT_TRUE(clip_roi(cv::Rect(-50, -50, 20, 20), img_size).empty());
}

TEST(ClipRoiTest, MatOverflowAndInvalidIntputs) {
    cv::Mat img(80, 100, CV_8UC3);
    EXPECT_EQ(clip_roi(cv::Rect(80, 60, 40, 40), img), cv::Rect(80, 60, 20, 20));

    EXPECT_THROW(clip_roi(cv::Rect(0, 0, 10, 10), cv::Mat()), std::invalid_argument);
    EXPECT_THROW(clip_roi(cv::Rect(0, 0, 10, 10), cv::Size(0, 100)), std::invalid_argument);
}

TEST(SafeCropTest, CropsPartiallyOverhandingRoi) {
    // 4x4 matrix with values 0..15
    cv::Mat src(4, 4, CV_8UC1);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            src.at<uchar>(r, c) = static_cast<uchar>(r * 4 + c);
        }
    }

    // ROI starts at (-1, -1) with size 3x3 -> clips to Rect(0, 0, 2, 2) -> values 0, 1, 4, 5
    cv::Mat cropped = safe_crop(src, cv::Rect(-1, -1, 3, 3));

    ASSERT_EQ(cropped.size(), cv::Size(2, 2));
    EXPECT_EQ(cropped.at<uchar>(0, 0), 0);
    EXPECT_EQ(cropped.at<uchar>(0, 1), 1);
    EXPECT_EQ(cropped.at<uchar>(1, 0), 4);
    EXPECT_EQ(cropped.at<uchar>(1, 1), 5);
}

TEST(SafeCropTest, ReturnsEmptyWhenRoiIsCompletelyOutside) {
    cv::Mat src(10, 10, CV_8UC3, cv::Scalar(100, 150, 200));

    EXPECT_TRUE(safe_crop(src, cv::Rect(20, 20, 5, 5)).empty());
    EXPECT_TRUE(safe_crop(src, cv::Rect(-10, -10, 5, 5)).empty());
    EXPECT_TRUE(safe_crop(src, cv::Rect(2, 2, 0, 5)).empty());
}

TEST(SafeCropTest, ThrowsWhenSourceImageEmpty) {
    EXPECT_THROW(safe_crop(cv::Mat(), cv::Rect(0, 0, 5, 5)), std::invalid_argument);
}

TEST(RotTrImageTest, PureTranslationShiftsPixelsAccurately) {
    // 5x5 black image with a single white pixel at (row=1, col=1) -> (x=1, y=1)
    cv::Mat src = cv::Mat::zeros(5, 5, CV_8UC1);
    src.at<uchar>(1, 1) = 255;

    // Shift right by tx=2, down by ty=1 (no rotation, scale=1.0)
    cv::Mat dst = rot_tr_image(src, 0.0, 1.0, 2.0f, 1.0f, cv::INTER_NEAREST);

    ASSERT_EQ(dst.size(), src.size());
    EXPECT_EQ(dst.at<uchar>(1, 1), 0); // Original position is now black
    EXPECT_EQ(dst.at<uchar>(2, 3), 255); // Moved to (row=1+1=2, col=1+2=3)
}

TEST(RotTrImageTest, RotatesCounterClockwiseBy90Degrees) {
    // 4x4 image with a white pixel at top-right (row=0, col=3) -> (x=3, y=0)
    // Around center (2.0, 2.0), 90 deg CCW moves (3, 0) -> (0, 1) -> (row=1, col=0)
    cv::Mat src = cv::Mat::zeros(4, 4, CV_8UC1);
    src.at<uchar>(0, 3) = 255;

    cv::Mat dst = rot_tr_image(src, 90.0, 1.0, 0.0f, 0.0f, cv::INTER_NEAREST);

    ASSERT_EQ(dst.size(), src.size());
    EXPECT_EQ(dst.at<uchar>(1, 0), 255);
}

TEST(RotTrImageTest, IdentityTransformPreservesImage) {
    cv::Mat src(6, 8, CV_8UC3, cv::Scalar(40, 80, 120));
    cv::Mat dst = rot_tr_image(src, 0.0, 1.0, 0.0f, 0.0f, cv::INTER_NEAREST);

    ASSERT_EQ(dst.size(), src.size());
    ASSERT_EQ(dst.type(), src.type());

    cv::Mat diff;
    cv::absdiff(src, dst, diff);
    EXPECT_EQ(cv::countNonZero(diff.reshape(1)), 0);
}

TEST(RotTrImageTest, ThrowsOnInvalidInputs) {
    cv::Mat src(10, 10, CV_8UC1);

    EXPECT_THROW(rot_tr_image(cv::Mat(), 45.0, 1.0, 0.0f, 0.0f), std::invalid_argument);
    EXPECT_THROW(rot_tr_image(src, 45.0, 0.0, 0.0f, 0.0f), std::invalid_argument);
    EXPECT_THROW(rot_tr_image(src, 45.0, -1.5, 0.0f, 0.0f), std::invalid_argument);
}

TEST(RotTrImageTest, FillsExposedBorderWithCustomColor) {
    cv::Mat src(10, 10, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::Scalar custom_border(10, 20, 30);

    // Shift right by 4 pixels -> left 4 columns must be filled with custom_border
    cv::Mat dst = rot_tr_image(src, 0.0, 1.0, 4.0f, 0.0f, cv::INTER_NEAREST, custom_border);

    EXPECT_EQ(dst.at<cv::Vec3b>(5, 0), cv::Vec3b(10, 20, 30));
    EXPECT_EQ(dst.at<cv::Vec3b>(5, 3), cv::Vec3b(10, 20, 30));
    EXPECT_EQ(dst.at<cv::Vec3b>(5, 5), cv::Vec3b(255, 255, 255));
}

TEST(RotateBoundTest, SwapsDimensionsOn90DegreesRotation) {
    // 20x10 (width=20, height=10) rotated 90 degrees -> becomes 10x20 (width=10, height=20)
    cv::Mat src(10, 20, CV_8UC1, cv::Scalar(200));

    cv::Mat dst = rotate_bound(src, 90.0, 1.0, cv::INTER_NEAREST);

    EXPECT_EQ(dst.cols, 10);
    EXPECT_EQ(dst.rows, 20);

}

TEST(DrawFunctionsTest, DrawLineModifiesPixelsWithoutMutatingSource) {
    cv::Mat src = cv::Mat::zeros(10, 10, CV_8UC3);
    cv::Scalar green(0, 255, 0);

    cv::Mat out = draw_line(src, cv::Point(1, 5), cv::Point(8, 5), green, 1, cv::LINE_8);

    // Source remains untouched
    EXPECT_EQ(src.at<cv::Vec3b>(5, 4), cv::Vec3b(0, 0, 0));
    // Line pixels match green
    EXPECT_EQ(out.at<cv::Vec3b>(5, 1), cv::Vec3b(0, 255, 0));
    EXPECT_EQ(out.at<cv::Vec3b>(5, 4), cv::Vec3b(0, 255, 0));
    EXPECT_EQ(out.at<cv::Vec3b>(5, 8), cv::Vec3b(0, 255, 0));
}

TEST(DrasFunctionsTest, DrawCircleDrawsOutlinedAndFilled) {
    cv::Mat src = cv::Mat::zeros(20, 20, CV_8UC3);
    cv::Scalar red(0, 0, 255);

    // Outline circle at (10, 10) with radius 5 -> center (10, 10) stays black, edge (10, 15) is red
    cv::Mat outline = draw_circle(src, cv::Point(10, 10), 5, red, 1, cv::LINE_8);
    EXPECT_EQ(outline.at<cv::Vec3b>(10, 10), cv::Vec3b(0, 0, 0));
    EXPECT_EQ(outline.at<cv::Vec3b>(10, 15), cv::Vec3b(0, 0, 255));

    // Filled circle (thickness = -1) -> center (10, 10) is also red
    cv::Mat filled = draw_circle(src, cv::Point(10, 10), 5, red, cv::FILLED, cv::LINE_8);
    EXPECT_EQ(filled.at<cv::Vec3b>(10, 10), cv::Vec3b(0, 0, 255));
}

TEST(DrawFunctionsTest, DrawRectDrawsBoundingBox) {
    cv::Mat src = cv::Mat::zeros(20, 20, CV_8UC3);
    cv::Scalar blue(255, 0, 0);

    cv::Mat out = draw_rect(src,cv::Point(2, 3), cv::Point(12, 15), blue, 1, cv::LINE_8);

    // Corner and border pixels match blue; interior remains black
    EXPECT_EQ(out.at<cv::Vec3b>(3, 2), cv::Vec3b(255, 0, 0));
    EXPECT_EQ(out.at<cv::Vec3b>(15, 12), cv::Vec3b(255, 0, 0));
    EXPECT_EQ(out.at<cv::Vec3b>(8, 7), cv::Vec3b(0, 0, 0));
}

TEST(DrawFunctionsTest, DrawEllipseDrawsFullAndPartialArcs) {
    cv::Mat src = cv::Mat::zeros(40, 40, CV_8UC3);
    cv::Scalar yellow(0, 255, 255);

    // Center (20, 20), semi-major endpoint (30, 20) -> len 10, semi-minor endpoint (20, 25) -> len 5
    cv::Mat out = draw_ellipse(
        src,
        cv::Point(20, 20),
        cv::Point(30, 20),
        cv::Point(20, 25),
        0,
        0,
        360,
        yellow,
        cv::FILLED,
        cv::LINE_8
    );

    EXPECT_EQ(out.at<cv::Vec3b>(20, 20), cv::Vec3b(0, 255, 255));
    EXPECT_EQ(out.at<cv::Vec3b>(20, 29), cv::Vec3b(0, 255, 255));
    EXPECT_EQ(out.at<cv::Vec3b>(0, 0), cv::Vec3b(0, 0, 0));
}

TEST(DrawFucntionsTest, ThrowsOnInvalidInputs) {
    cv::Mat src(10, 10, CV_8UC3);
    cv::Scalar white(255, 255, 255);

    EXPECT_THROW(draw_line(cv::Mat(), {0, 0}, {5, 5}, white), std::invalid_argument);
    EXPECT_THROW(draw_line(src, {0, 0}, {5, 5}, white, 0), std::invalid_argument);
    EXPECT_THROW(draw_circle(cv::Mat(), {5, 5}, 3, white), std::invalid_argument);
    EXPECT_THROW(draw_circle(src, {5, 5}, -1, white), std::invalid_argument);
    EXPECT_THROW(draw_rect(cv::Mat(), {0, 0}, {5, 5}, white), std::invalid_argument);
    EXPECT_THROW(draw_ellipse(cv::Mat(), {5, 5}, {8, 5}, {5, 7}, 0, 0, 360, white), std::invalid_argument);
}

TEST(DrawFunctionsTest, DrawTextRendersTextAndOptionalBackground) {
    cv::Mat src = cv::Mat::zeros(60, 150, CV_8UC3);
    cv::Scalar white(255, 255, 255);
    cv::Scalar blue_bg(255, 0, 0);

    // 1. Plain text without background
    cv::Mat plain = draw_text(src, "TEST", cv::Point(10, 40), white, 1.0, 2);
    EXPECT_GT(cv::countNonZero(plain.reshape(1)), 0);
    EXPECT_EQ(src.at<cv::Vec3b>(40, 10), cv::Vec3b(0, 0, 0)); // Source untouched

    // 2. Text with solid blue background badge
    cv::Mat badged = draw_text(
        src,
        "OBJ",
        cv::Point(20, 40),
        white,
        0.8,
        1,
        cv::FONT_HERSHEY_SIMPLEX,
        blue_bg);
    
    // Top-left padding corner inside the badge should be blue
    EXPECT_EQ(badged.at<cv::Vec3b>(40 - 15, 18), cv::Vec3b(255, 0, 0));
}

TEST(DrawFunctionsTest, DrawPolylinesDrawsOutlineAndFilledPolygon) {
    cv::Mat src = cv::Mat::zeros(30, 30, CV_8UC3);
    cv::Scalar cyan(255, 255, 0);

    // Square polygon from (5,5) to (20,20)
    std::vector<std::vector<cv::Point>> polys = {
        {cv::Point(5, 5), cv::Point(20, 5), cv::Point(5, 20)}
    };

    // Outline polygon -> border is cyan, center (12, 12) stays black
    cv::Mat outline = draw_polylines(src, polys, true, cyan, 1, cv::LINE_8);
    EXPECT_EQ(outline.at<cv::Vec3b>(5, 10), cv::Vec3b(255, 255, 0));
    EXPECT_EQ(outline.at<cv::Vec3b>(12, 12), cv::Vec3b(0, 0, 0));

    // Filled polygon (thickness = cv::FILLED) -> center (12, 12) is cyan
    cv::Mat filled = draw_polylines(src, polys, true, cyan, cv::FILLED, cv::LINE_8);
    EXPECT_EQ(filled.at<cv::Vec3b>(12, 12), cv::Vec3b(255, 255, 0));
}

TEST(DrawFunctionsTest, DrawTextAndPolylinesValidateInputs) {
    cv::Mat src(20, 20, CV_8UC3);
    cv::Scalar white(255, 255, 255);
    std::vector<std::vector<cv::Point>> polys = {{{1, 1}, {10, 10}}};

    EXPECT_THROW(draw_text(cv::Mat(), "hi", {5, 15}, white), std::invalid_argument);
    EXPECT_THROW(draw_text(src, "hi", {5, 15}, white, 0.0), std::invalid_argument);
    EXPECT_THROW(draw_text(src, "hi", {5, 15}, white, 1.0, 0), std::invalid_argument);

    EXPECT_THROW(draw_polylines(cv::Mat(), polys, false, white), std::invalid_argument);
    EXPECT_THROW(draw_polylines(src, polys, false, white, 0), std::invalid_argument);
}

TEST(ColorConversionTest, BgrToRgbAndBackSwapsBlueAndRedChannels) {
    // Pure BGR blue: B=10, G=20, R=30
    cv::Mat bgr(2, 2, CV_8UC3, cv::Scalar(10, 20, 30));

    cv::Mat rgb = bgr_to_rgb(bgr);
    EXPECT_EQ(rgb.at<cv::Vec3b>(0, 0), cv::Vec3b(30, 20, 10));

    cv::Mat roundtrip = rgb_to_bgr(rgb);
    EXPECT_EQ(roundtrip.at<cv::Vec3b>(0, 0), cv::Vec3b(10, 20, 30));
}

TEST(ColorConversionTest, BgrToGrayAndBackPreservesDimensions) {
    // Pure white BGR -> 255 Gray -> [255, 255, 255] BGR
    cv::Mat white_bgr(4, 4, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::Mat gray = bgr_to_gray(white_bgr);

    ASSERT_EQ(gray.channels(), 1);
    EXPECT_EQ(gray.at<uchar>(0, 0), 255);

    cv::Mat back_to_bgr = gray_to_bgr(gray);
    ASSERT_EQ(back_to_bgr.channels(), 3);
    EXPECT_EQ(back_to_bgr.at<cv::Vec3b>(0, 0), cv::Vec3b(255, 255, 255));
}

TEST(ColorConversionTest, BgrToHsvAndBackConvertsPureColorsAccurately) {
    // Pure Blue in BGR (255, 0, 0) -> H=120, S=255, in OpenCV HSV
    cv::Mat blue_bgr(2, 2, CV_8UC3, cv::Scalar(255, 0, 0));
    cv::Mat hsv = bgr_to_hsv(blue_bgr);

    EXPECT_EQ(hsv.at<cv::Vec3b>(0, 0), cv::Vec3b(120, 255, 255));

    cv::Mat back_to_bgr = hsv_to_bgr(hsv);
    EXPECT_EQ(back_to_bgr.at<cv::Vec3b>(0, 0), cv::Vec3b(255, 0, 0));
}

TEST(ColorConversionTest, BgrToLabProducesThreeChannelsOutput) {
    cv::Mat bgr(4, 4, CV_8UC3, cv::Scalar(100, 150, 200));
    cv::Mat lab = bgr_to_lab(bgr);

    ASSERT_EQ(lab.size(), bgr.size());
    ASSERT_EQ(lab.channels(), 3);
}

TEST(ColorConversionTest, ThrowsOnMismatchedChannelCounts) {
    cv::Mat gray(4, 4, CV_8UC1, cv::Scalar(128));
    cv::Mat bgr(4, 4, CV_8UC3, cv::Scalar(10, 20, 30));

    EXPECT_THROW(bgr_to_rgb(cv::Mat()), std::invalid_argument);
    EXPECT_THROW(bgr_to_rgb(gray), std::invalid_argument);
    EXPECT_THROW(bgr_to_gray(gray), std::invalid_argument);
    EXPECT_THROW(bgr_to_hsv(gray), std::invalid_argument);
    EXPECT_THROW(gray_to_bgr(bgr), std::invalid_argument);
}

TEST(ChannelOperationsTest, SplitMergeAndExtractRoundTrip) {
    cv::Mat src(3, 3, CV_8UC3, cv::Scalar(11, 22, 33));

    std::vector<cv::Mat> planes = split_channels(src);
    ASSERT_EQ(planes.size(), 3);
    EXPECT_EQ(planes[0].at<uchar>(0, 0), 11);
    EXPECT_EQ(planes[1].at<uchar>(0, 0), 22);
    EXPECT_EQ(planes[2].at<uchar>(0, 0), 33);

    // extract single channel directly
    cv::Mat green_plane = extract_channel(src, 1);
    EXPECT_EQ(green_plane.at<uchar>(1, 1), 22);

    // merge back and verify exact quality
    cv::Mat merged = merge_channels(planes);
    ASSERT_EQ(merged.size(), src.size());
    ASSERT_EQ(merged.type(), src.type());
    EXPECT_EQ(merged.at<cv::Vec3b>(2, 2), cv::Vec3b(11, 22, 33));
}

TEST(ChannelOperationsTest, ValidatesChannelMergeAndExtractInputs) {
    cv::Mat c1(4, 4, CV_8UC1, cv::Scalar(10));
    cv::Mat c2_wrong_size(5, 5, CV_8UC1, cv::Scalar(20));
    cv::Mat bgr(4, 4, CV_8UC3);

    EXPECT_THROW(merge_channels({}), std::invalid_argument);
    EXPECT_THROW(merge_channels({c1, c2_wrong_size}), std::invalid_argument);
    EXPECT_THROW(merge_channels({bgr}), std::invalid_argument);

    EXPECT_THROW(extract_channel(bgr, -1), std::out_of_range);
    EXPECT_THROW(extract_channel(bgr, 3), std::out_of_range);
}

TEST(ColorMaskingTest, IsolatesTargetColorInHsvSpace) {
    // 1x2 image: left pixel pure Blue (255,0,0 -> H=120), right pixel pure Green (0,255,0 -> H=60)
    cv::Mat src(1, 2, CV_8UC3);
    src.at<cv::Vec3b>(0, 0) = cv::Vec3b(255, 0, 0); // Blue
    src.at<cv::Vec3b>(0, 1) = cv::Vec3b(0, 255, 0); // Green

    // Isolate Blue (Hue around 120)
    cv::Mat mask = create_color_mask(src, cv::Scalar(110, 100, 100), cv::Scalar(130, 255, 255));

    ASSERT_EQ(mask.type(), CV_8UC1);
    EXPECT_EQ(mask.at<uchar>(0, 0), 255); // Blue matched
    EXPECT_EQ(mask.at<uchar>(0, 1), 0); // Green excluded
}

TEST(ColorMaskingTest, HandlesWrappedRedHueRange) {
    // 1x3 image: near-180 red, near-0 red, and blue
    cv::Mat hsv(1, 3, CV_8UC3);
    hsv.at<cv::Vec3b>(0, 0) = cv::Vec3b(175, 255, 255); // High-end red
    hsv.at<cv::Vec3b>(0, 1) = cv::Vec3b(5, 255, 255); // Low-end red
    hsv.at<cv::Vec3b>(0, 2) = cv::Vec3b(120, 255, 255); // Blue

    cv::Mat bgr = hsv_to_bgr(hsv);

    // Wrapped red range: lower H=170 > upper H=10
    cv::Mat mask = create_color_mask(bgr, cv::Scalar(170, 100, 100), cv::Scalar(10, 255, 255));

    EXPECT_EQ(mask.at<uchar>(0, 0), 255);
    EXPECT_EQ(mask.at<uchar>(0, 1), 255);
    EXPECT_EQ(mask.at<uchar>(0, 2), 0);
}

TEST(ColorMaskingTest, ApplyMaskPreservesForegroundAndZeroesBackground) {
    cv::Mat src(2, 2, CV_8UC3, cv::Scalar(50, 100, 150));
    cv::Mat mask = (cv::Mat_<uchar>(2, 2) << 255, 0, 0, 255);

    cv::Mat masked = apply_mask(src, mask);

    EXPECT_EQ(masked.at<cv::Vec3b>(0, 0), cv::Vec3b(50, 100, 150));
    EXPECT_EQ(masked.at<cv::Vec3b>(0, 1), cv::Vec3b(0, 0, 0));
    EXPECT_EQ(masked.at<cv::Vec3b>(1, 0), cv::Vec3b(0, 0, 0));
    EXPECT_EQ(masked.at<cv::Vec3b>(1, 1), cv::Vec3b(50, 100, 150));
}

TEST(ColorMaskingTest, ValidatesMaskDimensionsAndTypes) {
    cv::Mat src(10, 10, CV_8UC3);
    cv::Mat wrong_size_mask(5, 5, CV_8UC1, cv::Scalar(255));
    cv::Mat wrong_type_mask(10, 10, CV_8UC3, cv::Scalar(255, 255, 255));

    EXPECT_THROW(create_color_mask(cv::Mat(), {0, 0, 0}, {10, 10, 10}), std::invalid_argument);
    EXPECT_THROW(apply_mask(src, wrong_size_mask), std::invalid_argument);
    EXPECT_THROW(apply_mask(src, wrong_type_mask), std::invalid_argument);
}

TEST(PhotometricTest, AdjustBrightnessContrastScalesAndClamps) {
    cv::Mat src(2, 2, CV_8UC1, cv::Scalar(100));

    // 100 * 1.5 + 30 = 180
    cv::Mat brightened = adjust_brightness_contrast(src, 1.5, 30.0);
    EXPECT_EQ(brightened.at<uchar>(0, 0), 180);

    // 100 * 2.0 + 100 = 300 -> clamped to 255
    cv::Mat clamped = adjust_brightness_contrast(src, 2.0, 100);
    EXPECT_EQ(clamped.at<uchar>(0, 0), 255);
}

TEST(PhotometricTest, AdjustHsvShiftsHueAndScalesSaturation) {
    // Pure Blue in BGR (255, 0, 0) -> HSV (120, 255, 255)
    cv::Mat blue_bgr(2, 2, CV_8UC3, cv::Scalar(255, 0, 0));

    // Shift Hue by -60 -> H=60 (Pure Green in BGR: 0, 255, 0)
    cv::Mat shifted_to_green = adjust_hsv(blue_bgr, -60, 1.0, 1.0);
    EXPECT_EQ(shifted_to_green.at<cv::Vec3b>(0, 0), cv::Vec3b(0, 255, 0));

    // Zero saturation -> produces neutral white (255, 255, 255)
    cv::Mat desaturated = adjust_hsv(blue_bgr, 0, 0.0, 1.0);
    EXPECT_EQ(desaturated.at<cv::Vec3b>(0, 0), cv::Vec3b(255, 255, 255));
}

TEST(PhotometricTest, EqualizedLightnessClaheIncreasesDynamicRange) {
    // Low-contrast gradient image (BGR values ranging only from 100 to 115)
    cv::Mat low_contrast(16, 16, CV_8UC3);
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            uchar val = static_cast<uchar>(100 + c);
            low_contrast.at<cv::Vec3b>(r, c) = cv::Vec3b(val, val, val);
        }
    }

    cv::Mat enhanced = equalize_lightness_clahe(low_contrast, 4.0, cv::Size(4, 4));

    ASSERT_EQ(enhanced.size(), low_contrast.size());
    ASSERT_EQ(enhanced.type(), low_contrast.type());

    double min_val = 0.0, max_val = 0.0;
    cv::minMaxLoc(bgr_to_gray(enhanced), &min_val, &max_val);
    // Contrast spread should be noticeably wider than original 15-unit span
    EXPECT_GT(max_val - min_val, 30.0);
}

TEST(PhotometricTest, ThrowsOnInvalidInputs) {
    cv::Mat gray(8, 8, CV_8UC1, cv::Scalar(128));
    cv::Mat bgr(8, 8, CV_8UC3, cv::Scalar(100, 100, 100));

    EXPECT_THROW(adjust_brightness_contrast(cv::Mat()), std::invalid_argument);

    EXPECT_THROW(adjust_hsv(cv::Mat(), 10), std::invalid_argument);
    EXPECT_THROW(adjust_hsv(gray, 10), std::invalid_argument);
    EXPECT_THROW(adjust_hsv(bgr, 0, -0.5, 1.0), std::invalid_argument);

    EXPECT_THROW(equalize_lightness_clahe(cv::Mat()), std::invalid_argument);
    EXPECT_THROW(equalize_lightness_clahe(gray), std::invalid_argument);
    EXPECT_THROW(equalize_lightness_clahe(bgr, 0.0), std::invalid_argument);
    EXPECT_THROW(equalize_lightness_clahe(bgr, 2.0, cv::Size(0, 8)), std::invalid_argument);
}

TEST(KMeansSegmentationTest, SeparatesDistinctColorRegionsAccurately) {
    // 4x4 BGR image with 2 clean color blocks:
    // Top 2 rows: Pure Blue (255, 0, 0), Bottom 2 rows: Pure Red (0, 0, 255)
    cv::Mat src(4, 4, CV_8UC3);
    src.rowRange(0, 2).setTo(cv::Scalar(255, 0, 0));
    src.rowRange(2, 4).setTo(cv::Scalar(0, 0, 255));

    KMeansColorResult res = segment_colors_kmeans(src, 2);

    ASSERT_EQ(res.quantized_image.size(), src.size());
    ASSERT_EQ(res.quantized_image.type(), src.type());
    ASSERT_EQ(res.labels.size(), src.size());
    ASSERT_EQ(res.centers.size(), 2);

    // Pixels in top block share one label; pixels in bottom block share the other
    int top_label = res.labels.at<int>(0, 0);
    int bottom_label = res.labels.at<int>(3, 3);
    EXPECT_NE(top_label, bottom_label);
    EXPECT_EQ(res.labels.at<int>(1, 2), top_label);
    EXPECT_EQ(res.labels.at<int>(2, 1), bottom_label);

    // Quantized image reproduces the exact original colors
    EXPECT_EQ(res.quantized_image.at<cv::Vec3b>(0, 0), cv::Vec3b(255, 0, 0));
    EXPECT_EQ(res.quantized_image.at<cv::Vec3b>(3, 3), cv::Vec3b(0, 0, 255));
}

TEST(KMeansSegmentationTest, SupportSingleChannelGrayscaleImages) {
    cv::Mat gray(4, 4, CV_8UC1);
    gray.colRange(0, 2).setTo(cv::Scalar(20));
    gray.colRange(2, 4).setTo(cv::Scalar(220));

    KMeansColorResult res = segment_colors_kmeans(gray, 2);

    ASSERT_EQ(res.quantized_image.channels(), 1);
    ASSERT_EQ(res.quantized_image.at<uchar>(0, 0), 20);
    ASSERT_EQ(res.quantized_image.at<uchar>(0, 3), 220);
}

TEST(KMeansSegmentationTest, ThrowsOnInvalidParameters) {
    cv::Mat small_img(2, 2, CV_8UC3, cv::Scalar(100, 100, 100)); // 4 pixels total

    EXPECT_THROW(segment_colors_kmeans(cv::Mat(), 2), std::invalid_argument);
    EXPECT_THROW(segment_colors_kmeans(small_img, 0), std::invalid_argument);
    EXPECT_THROW(segment_colors_kmeans(small_img, 5), std::invalid_argument);
    EXPECT_THROW(segment_colors_kmeans(small_img, 2, 0), std::invalid_argument);
}

TEST(FilteringTest, ConvolutionWithIdentityAndAveragingKernels) {
    // 1. Create a 3x3 test matrix with values 10..90
    cv::Mat src(3, 3, CV_8UC1);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            src.at<uchar>(r, c) = static_cast<uchar>((r * 3 + c + 1) * 10);
        }
    }

    // 2. Identity kernel (1 at center, 0 elsewhere) -> output must match src identically
    cv::Mat identity_kernel = cv::Mat::zeros(3, 3, CV_32F);
    identity_kernel.at<float>(1, 1) = 1.0f;

    cv::Mat id_out = apply_convolution(src, identity_kernel);
    ASSERT_EQ(id_out.size(), src.size());
    ASSERT_EQ(id_out.type(), src.type());
    cv::Mat diff;
    cv::absdiff(src, id_out, diff);
    EXPECT_EQ(cv::countNonZero(diff), 0);

    // 3. Uniform 3x3 averaging kernel -> center pixel (1, 1) becomes mean of 10..90 = 50
    cv::Mat avg_kernel = cv::Mat::ones(3, 3, CV_32F) / 9.0f;
    cv::Mat avg_out = apply_convolution(src, avg_kernel);

    EXPECT_EQ(avg_out.at<uchar>(1, 1), 50);
}

TEST(FilteringTest, BoxAndGaussianBlurSmoothImpulseSpike) {
    // 5x5 black image with a single 255 impulse at center (2, 2)
    cv::Mat src = cv::Mat::zeros(5, 5, CV_8UC1);
    src.at<uchar>(2, 2) = 255;

    // Box blur 3x3 averages the 9 center pixels -> 255 / 9 = 28
    cv::Mat box_out = apply_box_blur(src, cv::Size(3, 3));
    EXPECT_EQ(box_out.at<uchar>(2, 2), 28);
    EXPECT_EQ(box_out.at<uchar>(1, 1), 28);

    // Gaussian blur 3x3 concentrates more weigth at the center than neighbors
    cv::Mat gauss_out = apply_gaussian_blur(src, cv::Size(3, 3), 1.0);
    EXPECT_GT(gauss_out.at<uchar>(2, 2), gauss_out.at<uchar>(1, 1));
    EXPECT_GT(gauss_out.at<uchar>(1, 1), 0);
}

TEST(FilteringTest, MedianBlurRemovesSaltAndPepperOulier) {
    // 5x5 uniform gray image (100) with a single white "salt" outlier (255) at (2, 2)
    cv::Mat src(5, 5, CV_8UC1, cv::Scalar(100));
    src.at<uchar>(2, 2) = 255;

    cv::Mat median_out = apply_median_blur(src, 3);

    // Median of eight 100s and one 255 is strictly 100 (outlier completely removed)
    EXPECT_EQ(median_out.at<uchar>(2, 2), 100);
}

TEST(FilteringTest, BilateralFilterSmoothsFlatRegionsWhilePreservingSharpEdge) {
    // 6x6 step edge: left half (cols 0..2) = 20, right half (cols 3..5) = 220
    cv::Mat src(6, 6, CV_8UC1);
    src.colRange(0, 3).setTo(cv::Scalar(20));
    src.colRange(3, 6).setTo(cv::Scalar(220));

    // Small sigma color (25) prevents averaging across the 200-unit step edge
    cv::Mat bilateral_out = apply_bilateral_filter(src, 5, 25.0, 25.0);

    // Sharp jump across columns 2 and 3 remains intact
    EXPECT_EQ(bilateral_out.at<uchar>(3, 2), 20);
    EXPECT_EQ(bilateral_out.at<uchar>(3, 3), 220);
}

TEST(FilteringTest, ThrowsOnInvalidKernelAndImagesParameters) {
    cv::Mat src(8, 8, CV_8UC3, cv::Scalar(100, 100, 100));
    cv::Mat valid_kernel = cv::Mat::ones(3, 3, CV_32F) / 9.0f;

    EXPECT_THROW(apply_convolution(cv::Mat(), valid_kernel), std::invalid_argument);
    EXPECT_THROW(apply_convolution(src, cv::Mat()), std::invalid_argument);
    EXPECT_THROW(apply_convolution(src, src), std::invalid_argument); // 3 - channel kernel

    EXPECT_THROW(apply_box_blur(cv::Mat(), cv::Size(3, 3)), std::invalid_argument);
    EXPECT_THROW(apply_box_blur(src, cv::Size(0, 3)), std::invalid_argument);

    EXPECT_THROW(apply_gaussian_blur(src, cv::Size(4, 3)), std::invalid_argument);
    EXPECT_THROW(apply_gaussian_blur(src, cv::Size(3, 3), -1.0), std::invalid_argument);

    EXPECT_THROW(apply_median_blur(src, 1), std::invalid_argument); // ksize <= 1
    EXPECT_THROW(apply_median_blur(src, 4), std::invalid_argument); // even ksize

    cv::Mat four_channel(8, 8, CV_8UC4);
    EXPECT_THROW(apply_bilateral_filter(cv::Mat()), std::invalid_argument);
    EXPECT_THROW(apply_bilateral_filter(four_channel), std::invalid_argument);
}

TEST(ThresholdingTest, GlobalBinaryAndInverseThresholding) {
    // 1x4 ramp: [50, 100, 150, 200]
    cv::Mat src(1, 4, CV_8UC1);
    src.at<uchar>(0, 0) = 50;
    src.at<uchar>(0, 1) = 100;
    src.at<uchar>(0, 2) = 150;
    src.at<uchar>(0, 3) = 200;

    cv::Mat bin = apply_threshold(src, 120.0, 255.0, cv::THRESH_BINARY);
    EXPECT_EQ(bin.at<uchar>(0, 0), 0);
    EXPECT_EQ(bin.at<uchar>(0, 1), 0);
    EXPECT_EQ(bin.at<uchar>(0, 2), 255);
    EXPECT_EQ(bin.at<uchar>(0, 3), 255);

    cv::Mat inv = apply_threshold(src, 120.0, 255.0, cv::THRESH_BINARY_INV);
    EXPECT_EQ(inv.at<uchar>(0, 0), 255);
    EXPECT_EQ(inv.at<uchar>(0, 3), 0);
}

TEST(ThresholdingTest, OtsuAutomaticallySeparatesBimodalDistribution) {
    // 4x4 bimodal image: top half dark (30), bottom half bright (210)
    cv::Mat src(4, 4, CV_8UC1);
    src.rowRange(0, 2).setTo(cv::Scalar(30));
    src.rowRange(2, 4).setTo(cv::Scalar(210));

    // Otsu ignores thresh=0 and computes optimal split (~120) automatically
    cv::Mat otsu = apply_threshold(src, 0.0, 255.0, cv::THRESH_BINARY | cv::THRESH_OTSU);

    EXPECT_EQ(otsu.at<uchar>(0, 0), 0);
    EXPECT_EQ(otsu.at<uchar>(3, 3), 255);
}

TEST(ThresholdingTest, AdaptiveThresholdIsolatesLocalPeakUnderUnevenLighting) {
    // 7x7 dark background (40) with a brighter local feature (90) at center (3, 3)
    // Global thresh=127 would miss (3, 3), but adaptive thresholding detects it locally
    cv::Mat src(7, 7, CV_8UC1, cv::Scalar(40));
    src.at<uchar>(3, 3) = 90;

    cv::Mat adaptive = apply_adaptive_threshold(
        src,
        255.0,
        cv::ADAPTIVE_THRESH_MEAN_C,
        cv::THRESH_BINARY,
        5,
        -5.0);
    
    ASSERT_EQ(adaptive.type(), CV_8UC1);
    EXPECT_EQ(adaptive.at<uchar>(3, 3), 255);
    EXPECT_EQ(adaptive.at<uchar>(0, 0), 0);
}

TEST(ThresoldingTest, ThrowsOnInvalidInputs) {
    cv::Mat src(8, 8, CV_8UC1, cv::Scalar(100));

    EXPECT_THROW(apply_threshold(cv::Mat()), std::invalid_argument);
    EXPECT_THROW(apply_adaptive_threshold(cv::Mat()), std::invalid_argument);
    EXPECT_THROW(apply_adaptive_threshold(src, 255.0, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_TRUNC), std::invalid_argument);
    EXPECT_THROW(apply_adaptive_threshold(src, 255.0, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, 4), std::invalid_argument);
}
