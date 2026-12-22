#include "sx/io/exchange.hpp"

#include "sx/core/paths.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace sx::io {

namespace {

// Object versions that change the layout of the package summary, as numbered by Unreal's ObjectVersion.h.
constexpr int32_t kUe4OldestLoadable = 214;
constexpr int32_t kUe4GatherableText = 459;
constexpr int32_t kUe4LocalizationId = 516;
constexpr int32_t kUe5SoftObjectPathList = 1008;
constexpr int32_t kUe5SavedHash = 1016;
constexpr int32_t kUe5Newest = 1018; // Unreal 5.9

constexpr uint32_t kFilterEditorOnly = 0x80000000u; // Package flag

class HeaderReader {
public:
    explicit HeaderReader(std::ifstream& in) : in_(in) {}

    template <class T>
    T number() {
        T v{};
        in_.read(reinterpret_cast<char*>(&v), sizeof(v));
        if (!in_) throw std::runtime_error("Truncated Unreal package header");
        return v;
    }
    void skip(std::streamoff bytes) { in_.seekg(bytes, std::ios::cur); }
    // Length-prefixed string: positive = one byte per character, negative = UTF-16.
    std::string string() {
        const int32_t length = number<int32_t>();
        if (length < -4096 || length > 4096) throw std::runtime_error("Invalid string in Unreal package header");
        std::string out;
        if (length >= 0) {
            for (int32_t i = 0; i < length; ++i) append(out, static_cast<uint8_t>(number<char>()));
        } else {
            for (int32_t i = 0; i < -length; ++i) {
                uint32_t c = number<uint16_t>();
                if (c >= 0xD800 && c < 0xDC00 && i + 1 < -length) {
                    const uint32_t low = number<uint16_t>();
                    ++i;
                    c = low >= 0xDC00 && low < 0xE000 ? 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00) : 0xFFFD;
                } else if (c >= 0xD800 && c < 0xE000) {
                    c = 0xFFFD;
                }
                append(out, c);
            }
        }
        if (!out.empty() && out.back() == '\0') out.pop_back();
        return out;
    }

private:
    static void append(std::string& out, uint32_t c) {
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
        } else if (c < 0x800) {
            out.push_back(static_cast<char>(0xC0 | c >> 6));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else if (c < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | c >> 12));
            out.push_back(static_cast<char>(0x80 | (c >> 6 & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | c >> 18));
            out.push_back(static_cast<char>(0x80 | (c >> 12 & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (c >> 6 & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        }
    }

    std::ifstream& in_;
};

void read_custom_versions(HeaderReader& in, int32_t legacy_version) {
    const int32_t count = in.number<int32_t>();
    if (count < 0 || count > 65536) throw std::runtime_error("Invalid custom version table in Unreal package header");
    if (legacy_version == -2) {
        in.skip(std::streamoff{count} * 8); // Enumerated tag, version
    } else if (legacy_version >= -5) {
        for (int32_t i = 0; i < count; ++i) { // GUID, version, name
            in.skip(20);
            in.string();
        }
    } else {
        in.skip(std::streamoff{count} * 20); // GUID, version
    }
}

UAssetHeaderInfo read_summary(HeaderReader& in) {
    constexpr uint32_t kTag = 0x9E2A83C1u, kSwappedTag = 0xC1832A9Eu;
    const uint32_t tag = in.number<uint32_t>();
    if (tag == kSwappedTag) throw std::runtime_error("Big-endian Unreal packages (old consoles) are not supported");
    if (tag != kTag) throw std::runtime_error("Not a valid little-endian Unreal .uasset/.uobject package (bad magic)");

    UAssetHeaderInfo info;
    int32_t legacy = in.number<int32_t>();
    // Unreal 5.9 may store the position of a table in the upper bits: only the low byte is the version then.
    if (legacy < -256) legacy = static_cast<int32_t>(0xFFFFFF00u | (static_cast<uint32_t>(legacy) & 0xFFu));
    if (legacy > -2 || legacy < -9)
        throw std::runtime_error("Unsupported Unreal package format " + std::to_string(legacy) +
                                 " (supported: Unreal 4.0 to 5.9)");
    info.legacy_file_version = legacy;
    if (legacy != -4) in.number<int32_t>(); // Unreal 3 version
    info.file_version_ue4 = in.number<int32_t>();
    if (legacy <= -8) info.file_version_ue5 = in.number<int32_t>();
    const int32_t licensee = in.number<int32_t>();
    info.is_ue5 = info.file_version_ue5 > 0;

    // Everything below depends on these versions, so guessing would return wrong numbers.
    if (info.file_version_ue4 == 0 && info.file_version_ue5 == 0 && licensee == 0)
        throw std::runtime_error("Unversioned (cooked) Unreal package: its layout depends on the engine that cooked it. "
                                 "Use the uncooked asset from the project's Content folder");
    if (info.file_version_ue4 < kUe4OldestLoadable)
        throw std::runtime_error("Unreal package saved by an engine older than Unreal 4.0");
    if (info.file_version_ue5 > kUe5Newest)
        throw std::runtime_error("Unreal package version " + std::to_string(info.file_version_ue5) +
                                 " is newer than the supported ones (up to " + std::to_string(kUe5Newest) + ", Unreal 5.9)");

    const bool saved_hash = info.file_version_ue5 >= kUe5SavedHash;
    if (saved_hash) in.skip(20 + 4); // Hash, total header size
    read_custom_versions(in, legacy);
    if (!saved_hash) in.number<int32_t>(); // Total header size
    info.folder_name = in.string();
    const uint32_t flags = in.number<uint32_t>();
    info.name_count = in.number<uint32_t>();
    in.number<uint32_t>(); // Name table offset
    info.valid_ue_package = true;

    try {
        if (info.file_version_ue5 >= kUe5SoftObjectPathList) in.skip(8);
        if (!(flags & kFilterEditorOnly) && info.file_version_ue4 >= kUe4LocalizationId) in.string();
        if (info.file_version_ue4 >= kUe4GatherableText) in.skip(8);
        const uint32_t exports = in.number<uint32_t>();
        in.number<uint32_t>(); // Export table offset
        info.import_count = in.number<uint32_t>();
        info.export_count = exports;
    } catch (const std::runtime_error&) {
        // The object tables are optional information: the package is identified without them.
        info.import_count = info.export_count = 0;
    }
    return info;
}

// Object path of an asset file: /Game/ for a project, /Engine/ for the engine, /<Plugin>/ for a plugin. Without a
// recognizable owner the first Content folder is taken as the project's.
std::string soft_object_path(const std::filesystem::path& file) {
    const std::string full = path_to_utf8(file.lexically_normal().generic_u8string());
    const std::string stem = path_to_utf8(file.stem());
    constexpr std::string_view kContent = "/Content/";
    std::string root = "/Game/";
    std::size_t chosen = full.find(kContent);
    for (auto at = chosen; at != std::string::npos; at = full.find(kContent, at + 1)) {
        const auto owner = path_from_utf8(std::string_view(full).substr(0, at));
        const std::string name = path_to_utf8(owner.filename());
        std::error_code ec;
        const bool plugin = std::filesystem::exists(owner / path_from_utf8(name + ".uplugin"), ec);
        if (!plugin && name != "Engine" && !std::filesystem::exists(owner / path_from_utf8(name + ".uproject"), ec)) continue;
        chosen = at;
        if (plugin) root = "/" + name + "/";
        else if (name == "Engine") root = "/Engine/";
        break;
    }
    std::string package = stem;
    if (chosen != std::string::npos) {
        package = full.substr(chosen + kContent.size());
        package.resize(package.size() - path_to_utf8(file.extension()).size());
    }
    return root + package + "." + stem;
}

} // namespace

bool inspect_uasset_header(const std::string& path, UAssetHeaderInfo& out_info, std::string* error_out) {
    const std::filesystem::path file = path_from_utf8(path);
    std::ifstream in(file, std::ios::binary);
    if (!in) {
        if (error_out) *error_out = "Cannot open .uasset/.uobject file: " + path;
        return false;
    }
    UAssetHeaderInfo info;
    try {
        HeaderReader reader(in);
        info = read_summary(reader);
    } catch (const std::runtime_error& e) {
        if (error_out) *error_out = std::string(e.what()) + ": " + path;
        return false;
    }

    info.soft_object_path = soft_object_path(file);
    out_info = std::move(info);
    return true;
}

} // namespace sx::io
