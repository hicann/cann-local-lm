#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("EmoeDf2Fused")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("EmoeDf2Fused")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
} // namespace domi
