#ifndef NPY_HPP
#define NPY_HPP

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

// Minimal writer of NumPy .npy files (format version 1.0): a 2D array of little-endian doubles in C order, shape
// (rows, cols). writeHeader() writes the header only; the caller then appends rows * cols doubles with fwrite, so the
// data can be streamed (e.g. rank by rank). numpy.load reads the result directly.
namespace npy {

static_assert(std::endian::native == std::endian::little, "npy: '<f8' assumes a little-endian host");

// returns false if the write failed
inline bool writeHeader(std::FILE * f, std::size_t rows, std::size_t cols){
    std::string dict {"{'descr': '<f8', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", "
                      + std::to_string(cols) + "), }"};
    // magic (6) + version (2) + header length (2) + dict + padding + '\n', a multiple of 64 bytes
    const std::size_t unpadded {10 + dict.size() + 1};
    dict.append((64 - unpadded % 64) % 64, ' ');
    dict.push_back('\n');
    const auto len {static_cast<std::uint16_t>(dict.size())};
    const unsigned char preamble[10] {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                                      static_cast<unsigned char>(len & 0xff), static_cast<unsigned char>(len >> 8)};
    return std::fwrite(preamble, 1, 10, f) == 10 && std::fwrite(dict.data(), 1, dict.size(), f) == dict.size();
}

} // namespace npy

#endif // !NPY_HPP
