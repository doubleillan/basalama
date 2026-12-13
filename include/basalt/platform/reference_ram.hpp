#pragma once
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#endif
namespace basalt::platform {
inline bool reference_ram(const std::string& path) { return path.rfind("basalt-ram:",0)==0; }
inline uint64_t reference_ram_size(const std::string& path) {
    if (!reference_ram(path)) return 0;
    const auto split=path.find(':',11);
    if (split==std::string::npos) return 0;
    try { return std::stoull(path.substr(11,split-11)); } catch (...) { return 0; }
}
#if defined(_WIN32)
struct ReferenceRamViews {
    std::mutex mutex;
    std::map<std::string,const uint8_t*> entries;
    ~ReferenceRamViews() { for (const auto& item: entries) UnmapViewOfFile(item.second); }
};
inline ReferenceRamViews& reference_ram_views_singleton() { static ReferenceRamViews v; return v; }
#endif
inline void release_reference_ram() {
#if defined(_WIN32)
    auto& views = reference_ram_views_singleton();
    std::lock_guard lock(views.mutex);
    for (const auto& item: views.entries) UnmapViewOfFile(item.second);
    views.entries.clear();
#endif
}
inline const uint8_t* reference_ram_data(const std::string& path, uint64_t offset, uint64_t bytes) {
#if defined(_WIN32)
    const auto length=reference_ram_size(path);
    if (!length || offset>length || bytes>length-offset) return nullptr;
    auto& views = reference_ram_views_singleton();
    std::lock_guard lock(views.mutex);
    if (const auto found=views.entries.find(path); found!=views.entries.end()) return found->second+offset;
    const auto tag=path.substr(path.find(':',11)+1);
    const HANDLE mapping=OpenFileMappingA(FILE_MAP_READ,FALSE,tag.c_str());
    if (!mapping) return nullptr;
    const auto* view=static_cast<const uint8_t*>(MapViewOfFile(mapping,FILE_MAP_READ,0,0,(SIZE_T)length));
    CloseHandle(mapping);
    if (!view) return nullptr;
    views.entries.emplace(path,view);
    return view+offset;
#else
    return nullptr;
#endif
}
} // namespace basalt::platform
