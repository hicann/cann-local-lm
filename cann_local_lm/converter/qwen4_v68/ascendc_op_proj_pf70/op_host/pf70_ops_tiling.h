#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Pf70EmptyTilingData)
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(Pf70HcAp, Pf70EmptyTilingData)
REGISTER_TILING_DATA_CLASS(Pf70GdnAo, Pf70EmptyTilingData)
REGISTER_TILING_DATA_CLASS(Pf70QsaAo, Pf70EmptyTilingData)
REGISTER_TILING_DATA_CLASS(Pf70FfnMoe, Pf70EmptyTilingData)
REGISTER_TILING_DATA_CLASS(Pf70Df2Ctx, Pf70EmptyTilingData)
REGISTER_TILING_DATA_CLASS(Pf70OuthcLm, Pf70EmptyTilingData)
} // namespace optiling
