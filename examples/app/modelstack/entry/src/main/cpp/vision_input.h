#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace modeldock {
constexpr int kPatch = 14;
constexpr int kCapacity = 1152;
constexpr int kChannels = 3;

// The vision adapter and bridge are built together with the app's libc++.
// No system OpenCV objects cross this boundary.
struct ImageRaster {
    int width;
    int height;
    std::vector<uint16_t> rgb;
};

struct PreparedCrop {
    ImageRaster raster;
    uint32_t featureRows = 0;
};

struct ImageGeometry {
    uint32_t thumbnailRows = 0;
    uint32_t thumbnailCols = 0;
    uint32_t sliceRows = 0;
    uint32_t sliceCols = 0;
    uint32_t tileRows = 0;
    uint32_t tileCols = 0;
};

struct PreparedImageSet {
    std::vector<ImageGeometry> geometries;
    std::vector<PreparedCrop> crops;
};

using PrepareImages = bool (*)(const std::vector<std::string>&, PreparedImageSet&, std::string&);
} // namespace modeldock
