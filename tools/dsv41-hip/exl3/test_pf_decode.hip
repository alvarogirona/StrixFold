// hipcc -O2 -std=c++20 --offload-arch=gfx1151 -Izig/kernels/hip/dsv41 tools/dsv41-hip/exl3/test_pf_decode.hip -o /tmp/test_pf_decode
#include "exl3_pf.hip"
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define CHECK(expr) do { auto err = (expr); if (err != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(err)); return false; } } while (0)

template<int K2>
__global__ void decode_tiles(const uint32_t* input, uint16_t* output)
{
    using namespace pfmoe;
    const int lane = threadIdx.x;
    auto src = gp<const uint32_t>(reinterpret_cast<uint64_t>(input + blockIdx.x * 8 * K2));
    __shared__ uint32_t st[Raw2<K2>::ST_W];
    __shared__ BSlot tile;
    Raw2<K2> raw;
    raw.load(src, lane);
    raw.stage(st, lane);
    __syncthreads();
    LaneDec<K2> ld(lane);
    Words<K2> words;
    words.read(st, ld);
    words.decode_store(ld, tile, lane);
    __syncthreads();
    output += blockIdx.x * 1024;
    for (int i = lane; i < 512; i += 32) output[i] = reinterpret_cast<uint16_t*>(&tile)[i];
    if constexpr (K2 <= 10) {
        __syncthreads();
        LaneRaw<K2> lr(lane);
        RawReg<K2> reg;
        reg.load(src, lr);
        reg.decode_store(lr, tile);
        __syncthreads();
        for (int i = lane; i < 512; i += 32) output[512+i] = reinterpret_cast<uint16_t*>(&tile)[i];
    }
}

// Read the last 16 bits of the cyclic stream one bit at a time, independently of GPU word alignment.
static uint16_t reference(const uint32_t* data, int k2, int p)
{
    const int bits = 128 * k2;
    uint32_t state = 0;
    for (int i = 0; i < 16; ++i) {
        int pos = ((p + 1) * k2 / 2 + bits - 16 + i) % bits;
        state = (state << 1) | ((data[pos / 32] >> (31 - pos % 32)) & 1);
    }
    uint32_t hash = state * 0x83dcd12du;
    int sum = 0;
    for (int i = 0; i < 4; ++i) sum += (hash >> (8*i)) & 255;
    auto half_value = [](uint16_t bits) { return float(std::bit_cast<_Float16>(bits)); };
    return std::bit_cast<uint16_t>(_Float16(std::fma(float(1024 + sum), half_value(0x1eee), half_value(0xc931))));
}

template<int K2>
bool run()
{
    constexpr int blocks = 256;
    std::vector<uint32_t> input(blocks * 8 * K2);
    std::vector<uint16_t> result(blocks * 1024);
    std::mt19937 rng(1214);
    for (auto& v : input) v = rng();
    uint32_t* x;
    uint16_t* y;
    CHECK(hipMalloc(&x, input.size() * 4));
    CHECK(hipMalloc(&y, result.size() * 2));
    CHECK(hipMemcpy(x, input.data(), input.size() * 4, hipMemcpyHostToDevice));
    decode_tiles<K2><<<blocks, 32>>>(x, y);
    CHECK(hipGetLastError());
    CHECK(hipMemcpy(result.data(), y, result.size() * 2, hipMemcpyDeviceToHost));
    CHECK(hipFree(x));
    CHECK(hipFree(y));
    for (int t = 0; t < 2 * blocks; ++t) {
        for (int p = 0; p < 256; ++p) {
            int row = p / 8 % 4 * 2 + p % 2, col = p / 32 + (p / 4 % 2) * 8;
            int offset = (t / 2) * 1024 + (t % 2) * 256 + (p / 2 % 2) * 128 + col * 8 + row;
            auto want = reference(input.data() + t * 4 * K2, K2, p);
            if (result[offset] != want || (K2 <= 10 && result[offset + 512] != want)) {
                fprintf(stderr, "K2=%d tile=%d p=%d expected=%04x LDS=%04x raw=%04x\n",
                        K2, t, p, want, result[offset], result[offset + 512]);
                return false;
            }
        }
    }
    printf("K2=%d: %d tiles bit-exact\n", K2, 2 * blocks);
    return true;
}

int main()
{
    return !(run<5>() && run<4>() && run<6>() && run<8>() && run<10>() && run<12>());
}
