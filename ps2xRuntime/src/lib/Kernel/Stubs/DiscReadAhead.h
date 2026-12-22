#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

// Reads count bytes of a disc file at offset into dst. Past the end of the file dst is left as it was (the caller
// clears it first). False if the file cannot be opened.
bool ps2xDiscRead(const std::filesystem::path &path, uint64_t offset, uint8_t *dst, size_t count) noexcept;
