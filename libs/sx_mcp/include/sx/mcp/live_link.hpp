#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sx::mcp {

class Session;

// Paths are absolute and UTF-8.
struct LiveLinkSceneUpdate {
    uint64_t revision = 0; // Increases with every update of a session
    std::string scene_name;
    std::string glb_path;
    std::string world_package_path;
    std::size_t buildings = 0;
    std::size_t triangles = 0;
    std::size_t instances = 0;
};

// Cross-platform non-blocking TCP/IPv4 JSON-line Live-Link server for real-time Unreal Engine 5.5+ sync.
// Protocol: newline-delimited UTF-8 JSON objects over 127.0.0.1:<port> (default 47821).
class LiveLinkServer {
public:
    LiveLinkServer();
    ~LiveLinkServer();

    LiveLinkServer(const LiveLinkServer&) = delete;
    LiveLinkServer& operator=(const LiveLinkServer&) = delete;

    // Bind & listen on 127.0.0.1:port (pass port=0 to auto-pick an ephemeral localhost port).
    bool start(uint16_t port = 47821, std::string* error_out = nullptr);
    void stop();

    bool is_running() const { return running_; }
    uint16_t bound_port() const { return port_; }
    std::size_t client_count() const { return clients_.size(); }

    // Non-blocking poll: accepts new clients and processes incoming JSON commands (ping, status, cook).
    void poll(Session* session = nullptr);

    // Broadcasts a live scene_update JSON notification to all connected UE5 / editor clients.
    std::size_t broadcast_scene_update(const LiveLinkSceneUpdate& upd);

private:
    struct ClientConn {
        intptr_t sock = -1;
        std::string rx_buffer;
        std::string tx_buffer; // Accepted by send() but not yet by the system, when the client reads slowly

        // Return false when the connection is lost.
        bool send(const std::string& data);
        bool flush();
    };

    bool running_ = false;
    uint16_t port_ = 0;
    intptr_t listen_sock_ = -1;
    std::vector<ClientConn> clients_;
};

} // namespace sx::mcp
