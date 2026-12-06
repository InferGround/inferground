// S1 W-D: minimal torch shim -- c10 array view utilities used by DeepGEMM.
// English-only code (gate: scripts/check-code-english.sh).
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace c10 {

class IntArrayRef {
    const int64_t* data_ = nullptr;
    std::size_t size_ = 0;

public:
    IntArrayRef() = default;
    IntArrayRef(const int64_t* data, std::size_t size) : data_(data), size_(size) {}
    IntArrayRef(std::initializer_list<int64_t> list) : data_(list.begin()), size_(list.size()) {}
    IntArrayRef(const std::vector<int64_t>& v) : data_(v.data()), size_(v.size()) {}

    std::size_t size() const { return size_; }
    const int64_t* begin() const { return data_; }
    const int64_t* end() const { return data_ + size_; }
    int64_t operator[](std::size_t i) const { return data_[i]; }

    IntArrayRef slice(std::size_t start) const {
        return start > size_ ? IntArrayRef(data_ + size_, 0) : IntArrayRef(data_ + start, size_ - start);
    }
};

inline bool operator==(const IntArrayRef& a, const IntArrayRef& b) {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i])
            return false;
    return true;
}

}  // namespace c10
