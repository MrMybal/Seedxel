#include "sx/ops/city_ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>

#ifdef SEEDXEL_HAS_CYVEKYR
#include <cyvekyr/domains/ZoneGraph.h>
#endif

namespace sx::ops {

void register_nav_operators(graph::OperatorRegistry& reg) {
    using namespace graph;

    // 3. nav.build_city_graph (Multi-Agent Vehicle + Pedestrian + Interior Navigation + Smart Objects + CyVekyr Hook)
    reg.register_op({
        "nav.build_city_graph",
        "Navigation",
        "Builds multi-agent traffic & pedestrian navigation graphs (lanes, sidewalks, crosswalks, building entrances, interior rooms/stairs, Smart Objects) and validates reachability (CyVekyr-ready).",
        1,
        1,
        {
            {"pedestrian_speed_kmh", "Pedestrian Speed (km/h)", "Nominal NPC walk speed", 5.0},
            {"validate_reachability", "Validate Reachability", "Run BFS connectivity validation across all streets, entrances, and interior rooms", true},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].curves || inputs[0].curves->empty()) {
                res.error = "nav.build_city_graph requires a CurveNetwork on input 0";
                return res;
            }

            const auto& net = *inputs[0].curves;
            const float ped_speed = static_cast<float>(param_f64(node, "pedestrian_speed_kmh", 5.0));
            const bool do_validate = param_bool(node, "validate_reachability", true);

            auto nav = std::make_shared<NavigationGraph>();
#ifdef SEEDXEL_HAS_CYVEKYR
            nav->used_cyvekyr = true;
#endif

            auto add_wp = [&](const Vec3f& pos, uint8_t mask, bool is_ent = false, bool is_int = false, uint32_t bid = 0, uint32_t rid = 0) -> uint32_t {
                NavWaypoint wp;
                wp.id = static_cast<uint32_t>(nav->waypoints.size());
                wp.position = pos;
                wp.agent_mask = mask;
                wp.is_building_entrance = is_ent;
                wp.is_interior = is_int;
                wp.building_id = bid;
                wp.room_id = rid;
                nav->waypoints.push_back(wp);
                return wp.id;
            };

            auto add_link = [&](uint32_t a, uint32_t b, uint8_t mask, float speed, float width, bool crosswalk = false, bool stair = false) {
                if (a == b) return;
                nav->links.push_back({a, b, mask, speed, width, crosswalk, stair, true});
            };

            // 1. Create intersection hub waypoints (Vehicle + Pedestrian) for every CurveNode.
            std::vector<uint32_t> node_veh_wp(net.nodes.size(), UINT32_MAX);
            std::vector<uint32_t> node_ped_wp(net.nodes.size(), UINT32_MAX);
            for (std::size_t i = 0; i < net.nodes.size(); ++i) {
                const auto& cn = net.nodes[i];
                node_veh_wp[i] = add_wp(cn.position, NavAgent_Vehicle | NavAgent_HeavyVehicle);
                node_ped_wp[i] = add_wp({cn.position.x + 2.5f, cn.position.y, cn.position.z + 2.5f}, NavAgent_Pedestrian);
            }

            std::vector<uint32_t> street_ped_waypoints;
            for (uint32_t id : node_ped_wp) street_ped_waypoints.push_back(id);

            // 2. Generate vehicle lanes + left/right pedestrian sidewalks along every road edge!
            for (const auto& edge : net.edges) {
                if (edge.samples.size() < 2 || edge.road_class == RoadClass::River || edge.road_class == RoadClass::Rail) continue;
                const uint8_t veh_mask = (edge.road_class == RoadClass::Highway || edge.road_class == RoadClass::Avenue)
                                             ? (NavAgent_Vehicle | NavAgent_HeavyVehicle)
                                             : NavAgent_Vehicle;

                uint32_t prev_veh = node_veh_wp[edge.start_node];
                uint32_t prev_ped_L = node_ped_wp[edge.start_node];
                uint32_t prev_ped_R = node_ped_wp[edge.start_node];

                const float sw_off = edge.width * 0.5f + edge.sidewalk_width * 0.5f;

                for (std::size_t s = 1; s + 1 < edge.samples.size(); ++s) {
                    const Vec3f& cur = edge.samples[s];
                    const Vec3f dir = edge.samples[s + 1] - edge.samples[s - 1];
                    const float len2d = std::sqrt(dir.x * dir.x + dir.z * dir.z);
                    const float rx = (len2d > 1e-4f) ? (-dir.z / len2d) : 1.0f;
                    const float rz = (len2d > 1e-4f) ? (dir.x / len2d) : 0.0f;

                    const uint32_t cur_veh = add_wp(cur, veh_mask);
                    add_link(prev_veh, cur_veh, veh_mask, edge.speed_limit_kmh, edge.width / std::max(1.0f, static_cast<float>(edge.lanes)));
                    prev_veh = cur_veh;

                    const uint32_t cur_ped_L = add_wp({cur.x - rx * sw_off, cur.y, cur.z - rz * sw_off}, NavAgent_Pedestrian);
                    const uint32_t cur_ped_R = add_wp({cur.x + rx * sw_off, cur.y, cur.z + rz * sw_off}, NavAgent_Pedestrian);
                    add_link(prev_ped_L, cur_ped_L, NavAgent_Pedestrian, ped_speed, edge.sidewalk_width);
                    add_link(prev_ped_R, cur_ped_R, NavAgent_Pedestrian, ped_speed, edge.sidewalk_width);
                    street_ped_waypoints.push_back(cur_ped_L);
                    street_ped_waypoints.push_back(cur_ped_R);
                    prev_ped_L = cur_ped_L;
                    prev_ped_R = cur_ped_R;
                }

                add_link(prev_veh, node_veh_wp[edge.end_node], veh_mask, edge.speed_limit_kmh, edge.width * 0.5f);
                add_link(prev_ped_L, node_ped_wp[edge.end_node], NavAgent_Pedestrian, ped_speed, edge.sidewalk_width);
                add_link(prev_ped_R, node_ped_wp[edge.end_node], NavAgent_Pedestrian, ped_speed, edge.sidewalk_width);

                // Crosswalk connecting both sidewalks near intersections
                if (prev_ped_L != prev_ped_R) {
                    add_link(prev_ped_L, prev_ped_R, NavAgent_Pedestrian, ped_speed * 0.9f, 3.0f, true, false);
                }
            }

            // Helper: connect any street-side world point to the closest pedestrian sidewalk waypoint.
            auto find_nearest_sidewalk = [&](const Vec3f& pos) -> uint32_t {
                uint32_t best = UINT32_MAX;
                float best_d2 = std::numeric_limits<float>::infinity();
                for (uint32_t wid : street_ped_waypoints) {
                    const Vec3f d = nav->waypoints[wid].position - pos;
                    const float d2 = d.x * d.x + d.z * d.z;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best = wid;
                    }
                }
                return best;
            };

            uint32_t next_so_id = 1;

            // 3. Connect every building's entrance + full multi-floor interior rooms & staircases!
            if (inputs[0].city && !inputs[0].city->empty()) {
                for (const auto& b : inputs[0].city->buildings) {
                    const uint32_t ent_wp = add_wp(b.entrance_world_pos, NavAgent_Pedestrian, true, false, b.id, 0);
                    ++nav->total_entrances;

                    const uint32_t sw_wp = find_nearest_sidewalk(b.entrance_world_pos);
                    if (sw_wp != UINT32_MAX) {
                        add_link(sw_wp, ent_wp, NavAgent_Pedestrian, ped_speed, 1.8f);
                    }

                    // Smart Object: door_enter (and shop_browse for commercial storefronts)
                    const Vec3f fwd{-std::sin(b.yaw_rad), 0.0f, std::cos(b.yaw_rad)};
                    nav->smart_objects.push_back({next_so_id++, "door_enter", b.entrance_world_pos, fwd, b.id});
                    if (b.zone == BuildingZone::Commercial || b.zone == BuildingZone::Downtown) {
                        nav->smart_objects.push_back({next_so_id++, "shop_browse", b.local_to_world({b.width_m * 0.2f, 0.0f, b.depth_m * 0.5f + 0.8f}), fwd, b.id});
                    }

                    // Map building room_id -> nav waypoint id
                    std::unordered_map<uint32_t, uint32_t> room_to_wp;
                    for (const auto& fp : b.floorplans) {
                        const float fy = static_cast<float>(fp.floor_index) * b.floor_height_m;
                        for (const auto& room : fp.rooms) {
                            const Vec3f rpos = b.local_to_world(room.local_center(fy));
                            const uint32_t rwp = add_wp(rpos, NavAgent_Pedestrian, false, true, b.id, room.id);
                            room_to_wp[room.id] = rwp;
                            ++nav->total_rooms;

                            // Connect ground-floor Lobby directly to the exterior entrance door!
                            if (fp.floor_index == 0 && room.type == RoomType::Lobby) {
                                add_link(ent_wp, rwp, NavAgent_Pedestrian, ped_speed * 0.8f, 1.4f);
                            }
                        }
                    }

                    // Connect room-to-room doorways and floor-to-floor stairs
                    for (const auto& fp : b.floorplans) {
                        for (const auto& room : fp.rooms) {
                            const uint32_t a = room_to_wp[room.id];
                            for (uint32_t other_id : room.connected_rooms) {
                                if (other_id <= room.id) continue;
                                const auto it = room_to_wp.find(other_id);
                                if (it == room_to_wp.end()) continue;
                                const bool is_stair = (room.type == RoomType::Stairwell &&
                                                       std::abs(nav->waypoints[a].position.y - nav->waypoints[it->second].position.y) > 1.0f);
                                add_link(a, it->second, NavAgent_Pedestrian,
                                         is_stair ? ped_speed * 0.55f : ped_speed * 0.85f,
                                         1.2f, false, is_stair);
                            }
                        }
                    }
                }

                // 4. Emit Smart Object slots for street furniture (benches, cover points, etc.)
                for (const auto& prop : inputs[0].city->street_props) {
                    const Vec3f fwd{-std::sin(prop.yaw_rad), 0.0f, std::cos(prop.yaw_rad)};
                    if (prop.kind == "bench") {
                        nav->smart_objects.push_back({next_so_id++, "bench_sit", prop.world_pos, fwd, 0});
                    } else if (prop.kind == "trash_bin") {
                        nav->smart_objects.push_back({next_so_id++, "cover_point", prop.world_pos, fwd, 0});
                    }
                }
            }

            // 5. BFS Reachability Validation from street pedestrian network!
            if (do_validate && !street_ped_waypoints.empty()) {
                std::vector<std::vector<uint32_t>> adj(nav->waypoints.size());
                for (const auto& l : nav->links) {
                    if (!(l.agent_mask & NavAgent_Pedestrian)) continue;
                    adj[l.from_id].push_back(l.to_id);
                    if (l.bidirectional) adj[l.to_id].push_back(l.from_id);
                }

                // Seed BFS from every connected component of street sidewalks (or node 0's street component).
                std::vector<uint8_t> visited(nav->waypoints.size(), 0u);
                std::queue<uint32_t> q;
                for (uint32_t sw : street_ped_waypoints) {
                    if (!visited[sw]) {
                        visited[sw] = 1u;
                        q.push(sw);
                    }
                }
                while (!q.empty()) {
                    const uint32_t u = q.front();
                    q.pop();
                    for (uint32_t v : adj[u]) {
                        if (!visited[v]) {
                            visited[v] = 1u;
                            q.push(v);
                        }
                    }
                }

                for (std::size_t i = 0; i < nav->waypoints.size(); ++i) {
                    if (!visited[i]) continue;
                    if (nav->waypoints[i].is_building_entrance) ++nav->reachable_entrances;
                    if (nav->waypoints[i].is_interior) ++nav->reachable_rooms;
                }
            }

            res.output = inputs[0];

#ifdef SEEDXEL_HAS_CYVEKYR
            {
                // Populate real CyVekyr ZoneGraph (left-handed Z-up cm) from Seedxel road network
                cyvekyr::ZoneGraph zg;
                for (const auto& edge : net.edges) {
                    if (edge.samples.size() < 2) continue;
                    cyvekyr::LaneDesc ld;
                    ld.width = edge.width * 100.0f;
                    ld.bidirectional = true;
                    ld.speedLimit = edge.speed_limit_kmh * (100000.0f / 3600.0f); // km/h -> cm/s
                    ld.tags = 1u;
                    ld.points.reserve(edge.samples.size());
                    for (const auto& p : edge.samples) {
                        ld.points.push_back({static_cast<double>(p.x) * 100.0,
                                             static_cast<double>(p.z) * 100.0,
                                             static_cast<double>(p.y) * 100.0});
                    }
                    zg.addLane(ld);
                }
                const auto connected = zg.autoConnect(450.0); // 4.5m intersection snapping
                double route_len_m = 0.0;
                if (net.nodes.size() >= 2) {
                    const auto& a = net.nodes.front().position;
                    const auto& b = net.nodes.back().position;
                    const auto loc_a = zg.nearest({a.x * 100.0, a.z * 100.0, a.y * 100.0});
                    const auto loc_b = zg.nearest({b.x * 100.0, b.z * 100.0, b.y * 100.0});
                    std::vector<cyvekyr::LaneId> route;
                    double len_cm = 0.0;
                    if (loc_a.valid() && loc_b.valid() && zg.findRoute(loc_a, loc_b, route, len_cm)) {
                        route_len_m = len_cm * 0.01;
                    }
                }
                nav->used_cyvekyr = true;
                res.output.metadata["cyvekyr_lanes"] = std::to_string(zg.laneCount());
                res.output.metadata["cyvekyr_connections"] = std::to_string(connected);
                res.output.metadata["cyvekyr_sample_route_m"] = std::to_string(route_len_m);
            }
#endif

            res.output.navigation = std::move(nav);
            res.ok = true;
            return res;
        },
        nullptr,
    });
}

} // namespace sx::ops
