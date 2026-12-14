#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace alg {

struct Timer {
    std::chrono::steady_clock::time_point t0;
    Timer() : t0(std::chrono::steady_clock::now()) {}
    double ms() const {
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +              \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(err__)); \
        }                                                                                          \
    } while (0)
#define HD_INLINE __host__ __device__ __forceinline__
#else
#define HD_INLINE inline
#endif

// Exact invertible 64-bit hash (SplitMix64 finalizer) used identically on CPU & GPU
HD_INLINE uint64_t hash64_kmer(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

HD_INLINE uint8_t base_to_2bit(char c) {
    switch (c) {
        case 'A': case 'a': return 0u;
        case 'C': case 'c': return 1u;
        case 'G': case 'g': return 2u;
        case 'T': case 't': return 3u;
        default: return 4u;
    }
}

HD_INLINE uint8_t get_ref_base_2bit(const uint32_t* ref_2bit, uint32_t pos) {
    return static_cast<uint8_t>((ref_2bit[pos >> 4] >> ((pos & 15u) << 1)) & 3u);
}

struct CliArgs {
    std::string cmd;
    std::unordered_map<std::string, std::string> kv;

    static CliArgs parse(int argc, char** argv) {
        CliArgs a;
        if (argc >= 2) a.cmd = argv[1];
        for (int i = 2; i < argc; ++i) {
            std::string s = argv[i];
            if (s.rfind("--", 0) == 0) {
                std::string key = s.substr(2);
                if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                    a.kv[key] = argv[++i];
                } else {
                    a.kv[key] = "1";
                }
            }
        }
        return a;
    }

    bool has(const std::string& k) const { return kv.find(k) != kv.end(); }
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = kv.find(k);
        return (it == kv.end()) ? def : it->second;
    }
    int get_i(const std::string& k, int def = 0) const {
        auto it = kv.find(k);
        return (it == kv.end()) ? def : std::stoi(it->second);
    }
    double get_d(const std::string& k, double def = 0.0) const {
        auto it = kv.find(k);
        return (it == kv.end()) ? def : std::stod(it->second);
    }
};

} // namespace alg
