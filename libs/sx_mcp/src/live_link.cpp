#include "sx/mcp/live_link.hpp"
#include "sx/mcp/session.hpp"

#include <nlohmann/json.hpp>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <cstring>

namespace sx::mcp {

namespace {

#ifdef _WIN32
using NativeSock = SOCKET;
constexpr NativeSock kInvalidSock = INVALID_SOCKET;
void close_native_sock(intptr_t s) {
    if (s != -1) closesocket(static_cast<SOCKET>(s));
}
bool set_nonblocking(NativeSock s) {
    u_long mode = 1;
    return ioctlsocket(s, FIONBIO, &mode) == 0;
}
bool is_would_block() {
    const int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS;
}
void ensure_wsa() {
    static bool initialized = []() {
        WSADATA wsa{};
        return WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
    }();
    (void)initialized;
}
#else
using NativeSock = int;
constexpr NativeSock kInvalidSock = -1;
void close_native_sock(intptr_t s) {
    if (s >= 0) close(static_cast<int>(s));
}
bool set_nonblocking(NativeSock s) {
    const int flags = fcntl(s, F_GETFL, 0);
    if (flags < 0) return false;
    return fcntl(s, F_SETFL, flags | O_NONBLOCK) == 0;
}
bool is_would_block() {
    return errno == EWOULDBLOCK || errno == EAGAIN || errno == EINPROGRESS;
}
void ensure_wsa() {}
#endif

// Messages quote paths, errors and requests that are not always valid UTF-8: nothing here may throw on them.
std::string to_line(const nlohmann::json& message) {
    return message.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
}

constexpr std::size_t kMaxPendingBytes = 4u * 1024u * 1024u;

} // namespace

LiveLinkServer::LiveLinkServer() = default;

LiveLinkServer::~LiveLinkServer() {
    stop();
}

bool LiveLinkServer::start(uint16_t port, std::string* error_out) {
    stop();
    ensure_wsa();

    const NativeSock s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == kInvalidSock) {
        if (error_out) *error_out = "Failed to create Live-Link TCP socket";
        return false;
    }

    const int opt = 1;
#ifdef _WIN32
    // On Windows SO_REUSEADDR would let a second program take over a port that is in use.
    constexpr int kBindOption = SO_EXCLUSIVEADDRUSE;
#else
    constexpr int kBindOption = SO_REUSEADDR;
#endif
    setsockopt(s, SOL_SOCKET, kBindOption, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);

    if (bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_native_sock(static_cast<intptr_t>(s));
        if (error_out) *error_out = "Cannot use Live-Link port " + std::to_string(port) + ": another program is probably using it";
        return false;
    }

    if (listen(s, 8) != 0) {
        close_native_sock(static_cast<intptr_t>(s));
        if (error_out) *error_out = "Failed to listen on Live-Link socket";
        return false;
    }

    sockaddr_in bound{};
#ifdef _WIN32
    int blen = sizeof(bound);
#else
    socklen_t blen = sizeof(bound);
#endif
    if (getsockname(s, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        port_ = ntohs(bound.sin_port);
    } else {
        port_ = port;
    }

    if (!set_nonblocking(s)) {
        close_native_sock(static_cast<intptr_t>(s));
        if (error_out) *error_out = "Cannot enable non-blocking Live Link connections";
        port_ = 0;
        return false;
    }
    listen_sock_ = static_cast<intptr_t>(s);
    running_ = true;
    return true;
}

void LiveLinkServer::stop() {
    for (auto& c : clients_) close_native_sock(c.sock);
    clients_.clear();
    if (listen_sock_ != -1) {
        close_native_sock(listen_sock_);
        listen_sock_ = -1;
    }
    running_ = false;
    port_ = 0;
}

bool LiveLinkServer::ClientConn::send(const std::string& data) {
    tx_buffer += data;
    if (tx_buffer.size() > kMaxPendingBytes) return false; // The client stopped reading
    return flush();
}

bool LiveLinkServer::ClientConn::flush() {
#ifdef MSG_NOSIGNAL
    constexpr int flags = MSG_NOSIGNAL;
#else
    constexpr int flags = 0;
#endif
    while (!tx_buffer.empty()) {
        const auto sent = ::send(static_cast<NativeSock>(sock), tx_buffer.data(), static_cast<int>(tx_buffer.size()), flags);
        if (sent <= 0) return sent < 0 && is_would_block(); // The rest leaves at the next poll
        tx_buffer.erase(0, static_cast<std::size_t>(sent));
    }
    return true;
}

void LiveLinkServer::poll(Session* session) {
    if (!running_ || listen_sock_ == -1) return;

    // 1. Accept any pending incoming UE5 / editor connections
    for (int i = 0; i < 8; ++i) {
        const NativeSock cs = accept(static_cast<NativeSock>(listen_sock_), nullptr, nullptr);
        if (cs == kInvalidSock) break;
        if (!set_nonblocking(cs)) { close_native_sock(static_cast<intptr_t>(cs)); continue; }
        ClientConn conn;
        conn.sock = static_cast<intptr_t>(cs);
        const bool alive = conn.send(to_line({
            {"event", "hello"},
            {"protocol", "seedxel.livelink.v1"},
            {"port", port_},
        }));
        if (alive) clients_.push_back(std::move(conn));
        else close_native_sock(conn.sock);
    }

    // 2. Read & handle incoming newline-delimited JSON commands
    char buf[2048];
    for (std::size_t i = 0; i < clients_.size();) {
        bool drop = !clients_[i].flush();
        while (!drop) {
            const auto n = recv(static_cast<NativeSock>(clients_[i].sock), buf, sizeof(buf), 0);
            if (n > 0) {
                clients_[i].rx_buffer.append(buf, static_cast<std::size_t>(n));
                if (clients_[i].rx_buffer.size() > 1024 * 1024) {
                    drop = true;
                    break;
                }
            } else if (n == 0) {
                drop = true;
                break;
            } else {
                if (!is_would_block()) drop = true;
                break;
            }
        }

        std::size_t nl_pos = std::string::npos;
        while (!drop && (nl_pos = clients_[i].rx_buffer.find('\n')) != std::string::npos) {
            std::string line = clients_[i].rx_buffer.substr(0, nl_pos);
            clients_[i].rx_buffer.erase(0, nl_pos + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;

            nlohmann::json reply{{"ok", false}};
            try {
                const auto req = nlohmann::json::parse(line);
                const std::string cmd = req.value("cmd", std::string{});
                if (cmd == "ping") {
                    reply = {{"ok", true}, {"event", "pong"}, {"protocol", "seedxel.livelink.v1"}};
                } else if (cmd == "status") {
                    reply = {
                        {"ok", true},
                        {"event", "status"},
                        {"clients", clients_.size()},
                        {"nodes", session ? session->graph().nodes().size() : 0u},
                    };
                } else if (cmd == "cook" && session) {
                    const auto rep = session->cook();
                    reply = {
                        {"ok", rep.ok},
                        {"event", "cooked"},
                        {"total_ms", rep.total_ms},
                        {"buildings", (rep.output.city ? standing_building_count(*rep.output.city) : 0u)},
                        {"error", rep.error},
                    };
                } else {
                    reply = {{"ok", false}, {"error", "Unknown Live-Link cmd: " + cmd}};
                }
            } catch (const std::exception& e) {
                reply = {{"ok", false}, {"error", std::string("Malformed JSON: ") + e.what()}};
            }

            if (!clients_[i].send(to_line(reply))) {
                drop = true;
            }
        }

        if (drop) {
            close_native_sock(clients_[i].sock);
            clients_.erase(clients_.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
}

std::size_t LiveLinkServer::broadcast_scene_update(const LiveLinkSceneUpdate& upd) {
    if (!running_ || clients_.empty()) return 0;
    const std::string msg = to_line({
        {"event", "scene_update"},
        {"protocol", "seedxel.livelink.v1"},
        {"revision", upd.revision},
        {"scene_name", upd.scene_name},
        {"glb_path", upd.glb_path},
        {"world_package_path", upd.world_package_path},
        {"buildings", upd.buildings},
        {"triangles", upd.triangles},
        {"instances", upd.instances},
    });

    std::size_t delivered = 0;
    for (std::size_t i = 0; i < clients_.size();) {
        if (clients_[i].send(msg)) {
            ++delivered;
            ++i;
        } else {
            close_native_sock(clients_[i].sock);
            clients_.erase(clients_.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }
    return delivered;
}

} // namespace sx::mcp
