constexpr U GU=656*KiB, Act=912*KiB, RouteInput=528*KiB;
constexpr U Gate0L1=848*KiB, Gate1L1=928*KiB;     // Paired [848K..928K) & [928K..1008K) for extent<=160!
constexpr U ScL1=1012*KiB, ScHL1=1014*KiB;        // [1012K..1016K) <= 1016 KiB (1040384 B L1!)
constexpr U ScBatchUb=114*KiB, CacheSc=122*KiB;     // [114K..122K)=8K scales, [122K..126K)=4K (up to 2048 FP16 row scales!)
static_assert(CacheSc+4*KiB==Control);
constexpr U Gate=Meta+5248*KiB, Router=Meta+1152*KiB, Injection=Meta+1088*KiB;
constexpr U ResGu=Phase+80*MiB, ResAct=Phase+88*MiB, ResSc=Phase+90*MiB;
// Lossless t00574080 W3_G128_MTAIL layout (1,277,952 B/expert, -21.2% vs SymW4_B128):
constexpr U W3Chunk=102400, W3Half=25600, W3MTail=49152, W3Exp=12*W3Chunk+W3MTail;
constexpr U W3S4L1=0, W3RawL1=256*KiB, W3Raw1L1=456*KiB;
constexpr U W3MTailL1=456*KiB, W3GsumL1=504*KiB, W3OnesL1=996*KiB; // W3OnesL1=[996K..1012K)=16K K=1024 untouched by all W3 paths!
constexpr U R64W3_MTail=656*KiB, R64W3_Gsum=704*KiB, R64W3_RI=708*KiB, R64W3_G0=836*KiB, R64W3_G1=868*KiB, R64W3_Act=900*KiB;
constexpr U R160W3_RI=512*KiB, R160W3_Raw1=592*KiB, R160W3_G0=832*KiB, R160W3_G1=912*KiB;
constexpr U R224W3_RI=256*KiB, R224W3_GsumAct=368*KiB, R224W3_MDownBase=344*KiB; // MDownReloc=[376K..392K)
constexpr U R224W3_G0=704*KiB, R224W3_G1=816*KiB, R224W3_MTail=928*KiB, R224W3_Gsum=976*KiB, R224W3_SC=984*KiB;
constexpr U W3MDownUb=104*KiB, W3GsumActUb=106*KiB; // [104K..106K)=2K M_Down[4,256], [106K..108K)=2K gsumAct[64,16]
// 1-slot L1-resident SymW4 routedTile224 layout (extent <= 224, ZERO ResGu GM, ZERO 4x RI reload!):
constexpr U R224_RI=272*KiB, R224_G0=720*KiB, R224_G1=832*KiB, R224_SC=944*KiB;
// Front .f16 L1 layouts:
constexpr U DownAccL1=528*KiB, DownA8_0=784*KiB, DownA8_1=848*KiB; // 256K AccH + 2x64K A8 ping-pong!
constexpr Reg::CastTrait CastF2IRint{Reg::RegLayout::ZERO,Reg::SatMode::NO_SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr Reg::CastTrait CastI2FRint{Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr Reg::CastTrait PackF32ToF16Ffn{Reg::RegLayout::ZERO,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr U UpWL1=0, UpScL1=256*KiB, UpShgHL1=258*KiB, UpD8L1=266*KiB, UpMixL1=394*KiB;
constexpr U UpDsHL1=650*KiB, UpSxHL1=658*KiB;
static_assert(RouteInput==4*W4 && RouteInput+320*KiB==Gate0L1 && Gate0L1+80*KiB==Gate1L1 && Gate1L1+80*KiB<=ScL1);
static_assert(ScHL1+2*KiB<=1016*KiB && ScBatchUb+8*KiB<=Control && 2*W3Half+64*KiB==ScBatchUb);
static_assert(W3RawL1+2*W3Chunk==W3Raw1L1 && W3Raw1L1+2*W3Chunk==R64W3_MTail && R64W3_MTail+W3MTail==R64W3_Gsum);
static_assert(R64W3_Gsum+4*KiB==R64W3_RI && R64W3_RI+128*KiB==R64W3_G0 && R64W3_G0+32*KiB==R64W3_G1 && R64W3_G1+32*KiB==R64W3_Act && R64W3_Act+32*KiB<=W3OnesL1);
static_assert(W3MTailL1+W3MTail==W3GsumL1 && W3GsumL1+8*KiB==R160W3_RI && R160W3_RI+160*512==R160W3_Raw1 && R160W3_Raw1+2*W3Chunk<=R160W3_G0);
static_assert(R160W3_RI+320*KiB==R160W3_G0 && R160W3_G0+80*KiB==R160W3_G1 && R160W3_G1+80*KiB<=W3OnesL1);
static_assert(R224W3_RI+224*2048==R224W3_G0 && R224W3_G0+224*512==R224W3_G1 && R224W3_G1+224*512==R224W3_MTail);
static_assert(R224W3_MTail+W3MTail==R224W3_Gsum && R224W3_Gsum+8*KiB==R224W3_SC && R224W3_SC+2*KiB<=W3OnesL1);
static_assert(R224W3_RI+224*512==R224W3_GsumAct && R224W3_GsumAct+8*KiB==R224W3_MDownBase+32*KiB && R224W3_MDownBase+48*KiB<=W3Raw1L1);
static_assert(W3Raw1L1+2*W3Chunk<=R224W3_G0 && W3GsumL1+8*KiB<=R160W3_Raw1 && W3GsumL1+16*KiB<=RouteInput);
static_assert(W3OnesL1+16*KiB==ScL1 && W3GsumActUb+2*KiB<=ScBatchUb);
static_assert(2*W4<=R224_RI && R224_RI+224*2048==R224_G0 && R224_G0+224*512==R224_G1 && R224_G1+224*512==R224_SC && R224_SC+2*KiB<=1008*KiB);
static_assert(DownA8_1+64*KiB<=1008*KiB && UpSxHL1+8*KiB<=1008*KiB);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
// Fast 36-insn/iter raw W3->s4 unpack (CenterS4=false, for zero-mean post-RMSNorm Gate/Up)
// and 52-insn/iter 2-op zero-centered (q - 4) unpack (CenterS4=true, for positive-mean post-SwiGLU Down)!
template<bool CenterS4>
__simd_vf__ inline void VfUnpackW3_32K_2S(__ubuf__ uint8_t* dst32K, __ubuf__ uint8_t* src25K6, Halves dstS2) {
    U c128=128u;
    Reg::MaskReg m128=Reg::UpdateMask<int16_t>(c128);
    auto d16=reinterpret_cast<__ubuf__ int16_t*>(dst32K);
    auto s16=reinterpret_cast<__ubuf__ int16_t*>(src25K6);
    auto ds16=reinterpret_cast<__ubuf__ int16_t*>(dstS2);
    Reg::RegTensor<int16_t> m77,m44,m22,m11,m88,a0,a1,a2,b0,b1,b2,o0,o1,o2,t0,t1,t2;
    Reg::Duplicate(m77,static_cast<int16_t>(0x7777),m128);
    Reg::Duplicate(m44,static_cast<int16_t>(0x4444),m128);
    Reg::Duplicate(m22,static_cast<int16_t>(0x2222),m128);
    Reg::Duplicate(m11,static_cast<int16_t>(0x1111),m128);
    if constexpr (CenterS4) Reg::Duplicate(m88,static_cast<int16_t>(-30584),m128); // 0x8888
#pragma nounroll
    for (U p=0u;p<8u;++p) {
        U so=p*768u, vo=p*1024u;
        if constexpr (!CenterS4) {
            Reg::LoadAlign(a0,s16+so); Reg::LoadAlign(a1,s16+so+128u); Reg::LoadAlign(a2,s16+so+256u);
            Reg::And(o0,a0,m77,m128); Reg::LoadAlign(b0,s16+so+384u); Reg::StoreAlign(d16+vo,o0,m128);      Reg::ShiftRights(t0,a0,static_cast<int16_t>(1),m128); Reg::And(t0,t0,m44,m128);
            Reg::And(o1,a1,m77,m128); Reg::LoadAlign(b1,s16+so+512u); Reg::StoreAlign(d16+vo+128u,o1,m128); Reg::ShiftRights(t1,a1,static_cast<int16_t>(2),m128); Reg::And(t1,t1,m22,m128);
            Reg::And(o2,a2,m77,m128); Reg::LoadAlign(b2,s16+so+640u); Reg::StoreAlign(d16+vo+256u,o2,m128); Reg::ShiftRights(t2,a2,static_cast<int16_t>(3),m128); Reg::And(t2,t2,m11,m128);
            Reg::Or(t0,t0,t1,m128); Reg::Or(t0,t0,t2,m128); Reg::StoreAlign(d16+vo+384u,t0,m128);
            Reg::And(o0,b0,m77,m128); Reg::StoreAlign(d16+vo+512u,o0,m128); Reg::ShiftRights(t0,b0,static_cast<int16_t>(1),m128); Reg::And(t0,t0,m44,m128);
            Reg::And(o1,b1,m77,m128); Reg::StoreAlign(d16+vo+640u,o1,m128); Reg::ShiftRights(t1,b1,static_cast<int16_t>(2),m128); Reg::And(t1,t1,m22,m128);
            Reg::And(o2,b2,m77,m128); Reg::StoreAlign(d16+vo+768u,o2,m128); Reg::ShiftRights(t2,b2,static_cast<int16_t>(3),m128); Reg::And(t2,t2,m11,m128);
            Reg::Or(t0,t0,t1,m128); Reg::Or(t0,t0,t2,m128); Reg::StoreAlign(d16+vo+896u,t0,m128);
        } else {
            Reg::LoadAlign(a0,s16+so);      Reg::LoadAlign(a1,s16+so+128u); Reg::LoadAlign(a2,s16+so+256u);
            Reg::And(o0,a0,m77,m128);       Reg::And(o1,a1,m77,m128);       Reg::And(o2,a2,m77,m128);
            Reg::ShiftRights(t0,a0,static_cast<int16_t>(1),m128); Reg::ShiftRights(t1,a1,static_cast<int16_t>(2),m128); Reg::ShiftRights(t2,a2,static_cast<int16_t>(3),m128);
            Reg::Add(o0,o0,m44,m128);       Reg::Add(o1,o1,m44,m128);       Reg::Add(o2,o2,m44,m128);
            Reg::And(t0,t0,m44,m128);       Reg::And(t1,t1,m22,m128);       Reg::And(t2,t2,m11,m128);
            Reg::Xor(o0,o0,m88,m128);       Reg::Xor(o1,o1,m88,m128);       Reg::Xor(o2,o2,m88,m128);
            Reg::Or(t0,t0,t1,m128);         Reg::LoadAlign(b0,s16+so+384u); Reg::LoadAlign(b1,s16+so+512u);
            Reg::StoreAlign(d16+vo,o0,m128);Reg::StoreAlign(d16+vo+128u,o1,m128); Reg::StoreAlign(d16+vo+256u,o2,m128);
            Reg::Or(t0,t0,t2,m128);         Reg::LoadAlign(b2,s16+so+640u);
            Reg::And(o0,b0,m77,m128);       Reg::And(o1,b1,m77,m128);       Reg::And(o2,b2,m77,m128);
            Reg::Add(t0,t0,m44,m128);
            Reg::Add(o0,o0,m44,m128);       Reg::Add(o1,o1,m44,m128);       Reg::Add(o2,o2,m44,m128);
            Reg::Xor(t0,t0,m88,m128);
            Reg::Xor(o0,o0,m88,m128);       Reg::Xor(o1,o1,m88,m128);       Reg::Xor(o2,o2,m88,m128);
            Reg::StoreAlign(d16+vo+384u,t0,m128);
            Reg::ShiftRights(t0,b0,static_cast<int16_t>(1),m128); Reg::ShiftRights(t1,b1,static_cast<int16_t>(2),m128); Reg::ShiftRights(t2,b2,static_cast<int16_t>(3),m128);
            Reg::StoreAlign(d16+vo+512u,o0,m128); Reg::StoreAlign(d16+vo+640u,o1,m128); Reg::StoreAlign(d16+vo+768u,o2,m128);
            Reg::And(t0,t0,m44,m128);       Reg::And(t1,t1,m22,m128);       Reg::And(t2,t2,m11,m128);
            Reg::Or(t0,t0,t1,m128);
            Reg::Or(t0,t0,t2,m128);
            Reg::Add(t0,t0,m44,m128);
            Reg::Xor(t0,t0,m88,m128);
            Reg::StoreAlign(d16+vo+896u,t0,m128);
        }
    }
    Reg::LoadAlign(a0,s16+6144u); Reg::LoadAlign(a1,s16+6272u); Reg::StoreAlign(ds16,a0,m128); Reg::StoreAlign(ds16+128u,a1,m128);
#pragma nounroll
    for (U p=0u;p<8u;++p) {
        U so=6400u+p*768u, vo=8192u+p*1024u;
        if constexpr (!CenterS4) {
            Reg::LoadAlign(a0,s16+so); Reg::LoadAlign(a1,s16+so+128u); Reg::LoadAlign(a2,s16+so+256u);
            Reg::And(o0,a0,m77,m128); Reg::LoadAlign(b0,s16+so+384u); Reg::StoreAlign(d16+vo,o0,m128);      Reg::ShiftRights(t0,a0,static_cast<int16_t>(1),m128); Reg::And(t0,t0,m44,m128);
            Reg::And(o1,a1,m77,m128); Reg::LoadAlign(b1,s16+so+512u); Reg::StoreAlign(d16+vo+128u,o1,m128); Reg::ShiftRights(t1,a1,static_cast<int16_t>(2),m128); Reg::And(t1,t1,m22,m128);
            Reg::And(o2,a2,m77,m128); Reg::LoadAlign(b2,s16+so+640u); Reg::StoreAlign(d16+vo+256u,o2,m128); Reg::ShiftRights(t2,a2,static_cast<int16_t>(3),m128); Reg::And(t2,t2,m11,m128);
            Reg::Or(t0,t0,t1,m128); Reg::Or(t0,t0,t2,m128); Reg::StoreAlign(d16+vo+384u,t0,m128);
            Reg::And(o0,b0,m77,m128); Reg::StoreAlign(d16+vo+512u,o0,m128); Reg::ShiftRights(t0,b0,static_cast<int16_t>(1),m128); Reg::And(t0,t0,m44,m128);
            Reg::And(o1,b1,m77,m128); Reg::StoreAlign(d16+vo+640u,o1,m128); Reg::ShiftRights(t1,b1,static_cast<int16_t>(2),m128); Reg::And(t1,t1,m22,m128);
            Reg::And(o2,b2,m77,m128); Reg::StoreAlign(d16+vo+768u,o2,m128); Reg::ShiftRights(t2,b2,static_cast<int16_t>(3),m128); Reg::And(t2,t2,m11,m128);
            Reg::Or(t0,t0,t1,m128); Reg::Or(t0,t0,t2,m128); Reg::StoreAlign(d16+vo+896u,t0,m128);
        } else {
            Reg::LoadAlign(a0,s16+so);      Reg::LoadAlign(a1,s16+so+128u); Reg::LoadAlign(a2,s16+so+256u);
            Reg::And(o0,a0,m77,m128);       Reg::And(o1,a1,m77,m128);       Reg::And(o2,a2,m77,m128);
            Reg::ShiftRights(t0,a0,static_cast<int16_t>(1),m128); Reg::ShiftRights(t1,a1,static_cast<int16_t>(2),m128); Reg::ShiftRights(t2,a2,static_cast<int16_t>(3),m128);
            Reg::Add(o0,o0,m44,m128);       Reg::Add(o1,o1,m44,m128);       Reg::Add(o2,o2,m44,m128);
            Reg::And(t0,t0,m44,m128);       Reg::And(t1,t1,m22,m128);       Reg::And(t2,t2,m11,m128);
            Reg::Xor(o0,o0,m88,m128);       Reg::Xor(o1,o1,m88,m128);       Reg::Xor(o2,o2,m88,m128);
            Reg::Or(t0,t0,t1,m128);         Reg::LoadAlign(b0,s16+so+384u); Reg::LoadAlign(b1,s16+so+512u);
            Reg::StoreAlign(d16+vo,o0,m128);Reg::StoreAlign(d16+vo+128u,o1,m128); Reg::StoreAlign(d16+vo+256u,o2,m128);
            Reg::Or(t0,t0,t2,m128);         Reg::LoadAlign(b2,s16+so+640u);
            Reg::And(o0,b0,m77,m128);       Reg::And(o1,b1,m77,m128);       Reg::And(o2,b2,m77,m128);
            Reg::Add(t0,t0,m44,m128);
            Reg::Add(o0,o0,m44,m128);       Reg::Add(o1,o1,m44,m128);       Reg::Add(o2,o2,m44,m128);
            Reg::Xor(t0,t0,m88,m128);
            Reg::Xor(o0,o0,m88,m128);       Reg::Xor(o1,o1,m88,m128);       Reg::Xor(o2,o2,m88,m128);
            Reg::StoreAlign(d16+vo+384u,t0,m128);
            Reg::ShiftRights(t0,b0,static_cast<int16_t>(1),m128); Reg::ShiftRights(t1,b1,static_cast<int16_t>(2),m128); Reg::ShiftRights(t2,b2,static_cast<int16_t>(3),m128);
            Reg::StoreAlign(d16+vo+512u,o0,m128); Reg::StoreAlign(d16+vo+640u,o1,m128); Reg::StoreAlign(d16+vo+768u,o2,m128);
            Reg::And(t0,t0,m44,m128);       Reg::And(t1,t1,m22,m128);       Reg::And(t2,t2,m11,m128);
            Reg::Or(t0,t0,t1,m128);
            Reg::Or(t0,t0,t2,m128);
            Reg::Add(t0,t0,m44,m128);
            Reg::Xor(t0,t0,m88,m128);
            Reg::StoreAlign(d16+vo+896u,t0,m128);
        }
    }
    Reg::LoadAlign(a0,s16+12544u); Reg::LoadAlign(a1,s16+12672u); Reg::StoreAlign(ds16+256u,a0,m128); Reg::StoreAlign(ds16+384u,a1,m128);
}
#endif
