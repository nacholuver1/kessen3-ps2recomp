#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

// Reads count bytes of a disc file at offset into dst. Past the end of the file dst is left as it was (the caller
// clears it first). False if the file cannot be opened. got, when given, receives the bytes actually read, for a
// caller that must tell a failed or short read from a whole one.
bool ps2xDiscRead(const std::filesystem::path &path, uint64_t offset, uint8_t *dst, size_t count,
                  size_t *got = nullptr) noexcept;

// Testing only (PS2X_CD_STALL_MS): the same injected delay, for a reader that does not go through ps2xDiscRead.
void ps2xDiscInjectStall() noexcept;
