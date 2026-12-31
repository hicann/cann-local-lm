#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(EmoeDf2FusedTilingData)
TILING_DATA_FIELD_DEF(uint32_t, mode);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(EmoeDf2Fused, EmoeDf2FusedTilingData)
} // namespace optiling
