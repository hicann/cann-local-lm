#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(EmoeQ4Full41TilingData)
TILING_DATA_FIELD_DEF(uint32_t, mode);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(EmoeQ4Full41, EmoeQ4Full41TilingData)
} // namespace optiling
