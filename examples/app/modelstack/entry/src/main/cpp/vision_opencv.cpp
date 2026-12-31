#include "vision_input.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace modeldock {
namespace {
constexpr int kAlignment = 4 * kPatch;
constexpr int kResolution = 448;
constexpr int kMaxSlices = 9;

struct ImageGrid {
    int rows = 0;
    int cols = 0;
};

int AlignedImageSize(int size, int unit)
{
    return std::max(1, static_cast<int>(std::nearbyint(static_cast<double>(size) / unit))) * unit;
}

ImageGrid FitImageCrop(int width, int height)
{
    const double aspect = static_cast<double>(width) / height;
    const int fittedHeight = static_cast<int>(kResolution / std::sqrt(aspect));
    const int fittedWidth = static_cast<int>(fittedHeight * aspect);
    const int targetHeight = AlignedImageSize(fittedHeight, kAlignment);
    const int targetWidth = AlignedImageSize(fittedWidth, kAlignment);
    return {targetHeight, targetWidth};
}

ImageGrid PickImageSlices(const cv::Mat& raster)
{
    const size_t pixels = raster.total();
    constexpr int kArea = kResolution * kResolution;
    const int count = static_cast<int>(std::min<size_t>((pixels + kArea - 1) / kArea, kMaxSlices));
    if (count <= 1) {
        return {0, 0};
    }
    const double aspect = std::log(static_cast<double>(raster.cols) / raster.rows);
    double bestError = std::numeric_limits<double>::infinity();
    ImageGrid grid{0, 0};
    for (int n = std::max(2, count - 1); n <= std::min(kMaxSlices, count + 1); ++n) {
        for (int row = 1; row <= n; ++row) {
            if (n % row != 0) {
                continue;
            }
            const int col = n / row;
            const double error = std::abs(aspect - std::log(static_cast<double>(col) / row));
            if (error < bestError || (error == bestError && row > grid.rows)) {
                grid = {row, col};
                bestError = error;
            }
        }
    }
    return grid;
}

cv::Mat Decode(const std::string& path)
{
    // The system libc++ uses a different std::string ABI. Pass a Mat, not a
    // filename or std::vector, to the platform codec.
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size > std::numeric_limits<int>::max()) {
        throw std::runtime_error("empty, inaccessible or oversized image");
    }
    cv::Mat encoded(1, static_cast<int>(size), CV_8UC1);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(encoded.data), size)) {
        throw std::runtime_error("incomplete image read");
    }
    cv::Mat bgr = cv::imdecode(encoded, cv::IMREAD_COLOR);
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        throw std::runtime_error("unsupported or corrupt image");
    }
    return bgr;
}

cv::Mat Resize(const cv::Mat& src, int width, int height)
{
    cv::Mat dst;
    const int interpolation = width <= src.cols && height <= src.rows ? cv::INTER_AREA : cv::INTER_CUBIC;
    cv::resize(src, dst, cv::Size(width, height), 0, 0, interpolation);
    return dst;
}

void AppendCrop(const cv::Mat& bgr, PreparedImageSet& out)
{
    const int width = bgr.cols;
    const int height = bgr.rows;
    if (width % kAlignment || height % kAlignment || bgr.total() > kCapacity * kPatch * kPatch) {
        throw std::runtime_error("invalid vision crop geometry");
    }
    // mixChannels respects the stride of a non-contiguous tile ROI.
    cv::Mat rgb(height, width, CV_8UC3);
    constexpr int swapRB[] = {0, 2, 1, 1, 2, 0};
    cv::mixChannels(&bgr, 1, &rgb, 1, swapRB, 3);
    ImageRaster raster{width, height, {}};
    raster.rgb.resize(bgr.total() * kChannels);
    cv::Mat normalized(height, width, CV_16FC3, raster.rgb.data());
    rgb.convertTo(normalized, CV_16F, 2.0 / 255.0, -1.0);
    const auto rows = static_cast<uint32_t>((height / kAlignment) * (width / kAlignment));
    out.crops.push_back({std::move(raster), rows});
}

void Prepare(const cv::Mat& raster, PreparedImageSet& out)
{
    const ImageGrid slices = PickImageSlices(raster);
    const ImageGrid thumb = FitImageCrop(raster.cols, raster.rows);
    ImageGeometry geometry;
    geometry.thumbnailRows = thumb.rows / kAlignment;
    geometry.thumbnailCols = thumb.cols / kAlignment;
    geometry.sliceRows = slices.rows;
    geometry.sliceCols = slices.cols;
    AppendCrop(Resize(raster, thumb.cols, thumb.rows), out);
    if (slices.rows > 0) {
        const auto tile = FitImageCrop(AlignedImageSize(raster.cols, slices.cols) / slices.cols,
                                       AlignedImageSize(raster.rows, slices.rows) / slices.rows);
        geometry.tileRows = tile.rows / kAlignment;
        geometry.tileCols = tile.cols / kAlignment;
        const auto canvas = Resize(raster, tile.cols * slices.cols, tile.rows * slices.rows);
        for (int row = 0; row < slices.rows; ++row) {
            for (int col = 0; col < slices.cols; ++col) {
                AppendCrop(canvas(cv::Rect(col * tile.cols, row * tile.rows, tile.cols, tile.rows)), out);
            }
        }
    }
    out.geometries.push_back(geometry);
}
} // namespace

extern "C" __attribute__((visibility("default"))) bool DockPrepareImages(const std::vector<std::string>& paths,
                                                                         PreparedImageSet& out, std::string& error)
{
    out = {};
    try {
        for (const auto& path : paths) {
            Prepare(Decode(path), out);
        }
        if (!out.crops.empty()) {
            return true;
        }
        error = "no image crops prepared";
    } catch (const std::exception& e) {
        error = std::string("OpenCV image preprocessing failed: ") + e.what();
    } catch (...) {
        error = "OpenCV image preprocessing failed";
    }
    out = {};
    return false;
}
} // namespace modeldock
