// Minimal test helpers. CHECK stays active in release builds, unlike assert.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <exception>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

template <typename F>
bool throws(F && f) {
    try { f(); } catch (const std::exception &) { return true; }
    return false;
}
