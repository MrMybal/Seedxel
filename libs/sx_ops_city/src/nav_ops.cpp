#include "sx/ops/city_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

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
        "Builds multi-agent traffic & pedestrian navigation graphs (lanes, sidewalks, alleys, crosswalks, building entrances, doorways, rooms, stairs and lifts, Smart Objects) and validates reachability (CyVekyr-ready).",
        1,
        1,
        {
            {"pedestrian_speed_kmh", "Pedestrian Speed (km/h)", "Nominal NPC walk speed", 5.0},
            {"validate_reachability", "Validate Reachability", "Count the entrances and interior rooms that are connected to the main street sidewalk network (results in nav_* metadata)", true},
            {"max_entrance_snap_m", "Max Entrance Snap (m)", "A building entrance is linked to the nearest at-grade sidewalk waypoint within this horizontal distance", 200.0},
            {"max_entrance_height_gap_m", "Max Entrance Height Gap (m)", "Entrances are not linked to a sidewalk further above/below than this, unless the connecting slope is gentler than 50%", 8.0},
        },
        [](const NodeInstance& node, const std::vector<GeometryContainer>& inputs, const EvalContext&) -> OpResult {
            OpResult res;
            if (inputs.empty() || !inputs[0].curves || inputs[0].curves->empty()) {
                res.error = "nav.build_city_graph requires a CurveNetwork on input 0";
                return res;
            }

            const auto& net = *inputs[0].curves;
            const double ped_speed_in = param_f64(node, "pedestrian_speed_kmh", 5.0);
            const float ped_speed = std::isfinite(ped_speed_in) ? static_cast<float>(std::clamp(ped_speed_in, 0.5, 15.0)) : 5.0f;
            const bool do_validate = param_bool(node, "validate_reachability", true);
            const double snap_in = param_f64(node, "max_entrance_snap_m", 200.0);
            const float max_snap = std::isfinite(snap_in) ? static_cast<float>(std::clamp(snap_in, 1.0, 100000.0)) : 200.0f;
            const double gap_in = param_f64(node, "max_entrance_height_gap_m", 8.0);
            const float max_height_gap = std::isfinite(gap_in) ? static_cast<float>(std::clamp(gap_in, 0.5, 10000.0)) : 8.0f;

            auto nav = std::make_shared<NavigationGraph>();
#ifdef SEEDXEL_HAS_CYVEKYR
            nav->used_cyvekyr = true;
#endif

            const uint32_t kNoWp = UINT32_MAX;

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
                if (a == b || a == kNoWp || b == kNoWp) return;
                nav->links.push_back({a, b, mask, speed, width, crosswalk, stair, true});
            };

            // Rivers and rails share the CurveNetwork but are not streets; edges may also carry "no node" ids.
            auto is_street_edge = [](const CurveEdge& e) -> bool {
                return e.samples.size() >= 2 && e.road_class != RoadClass::River && e.road_class != RoadClass::Rail;
            };
            const std::size_t n_nodes = net.nodes.size();

            // 1. Create intersection hub waypoints (Vehicle + Pedestrian) for every CurveNode that carries a street.
            //    Rail-only / orphan nodes get no waypoint, so they can never count as part of the street network.
            std::vector<uint8_t> node_has_street(n_nodes, 0u);
            std::vector<uint8_t> node_at_grade(n_nodes, 0u);
            for (const auto& edge : net.edges) {
                if (!is_street_edge(edge)) continue;
                const bool at_grade = !edge.is_elevated && !edge.is_tunnel;
                if (edge.start_node < n_nodes) {
                    node_has_street[edge.start_node] = 1u;
                    if (at_grade) node_at_grade[edge.start_node] = 1u;
                }
                if (edge.end_node < n_nodes) {
                    node_has_street[edge.end_node] = 1u;
                    if (at_grade) node_at_grade[edge.end_node] = 1u;
                }
            }

            std::vector<uint32_t> node_veh_wp(n_nodes, kNoWp);
            std::vector<uint32_t> node_ped_wp(n_nodes, kNoWp);
            std::vector<uint32_t> street_ped_waypoints; // Every sidewalk / intersection pedestrian waypoint
            std::vector<uint32_t> snap_candidates;      // The at-grade ones a building entrance may link to
            for (std::size_t i = 0; i < n_nodes; ++i) {
                if (!node_has_street[i]) continue;
                const auto& cn = net.nodes[i];
                node_veh_wp[i] = add_wp(cn.position, NavAgent_Vehicle | NavAgent_HeavyVehicle);
                node_ped_wp[i] = add_wp({cn.position.x + 2.5f, cn.position.y, cn.position.z + 2.5f}, NavAgent_Pedestrian);
                street_ped_waypoints.push_back(node_ped_wp[i]);
                if (node_at_grade[i]) snap_candidates.push_back(node_ped_wp[i]);
            }

            // 2. Generate vehicle lanes + left/right pedestrian sidewalks along every road edge!
            for (const auto& edge : net.edges) {
                if (!is_street_edge(edge)) continue;
                const uint8_t veh_mask = (edge.road_class == RoadClass::Highway || edge.road_class == RoadClass::Avenue)
                                             ? (NavAgent_Vehicle | NavAgent_HeavyVehicle)
                                             : NavAgent_Vehicle;
                const bool has_start = edge.start_node < n_nodes;
                const bool has_end = edge.end_node < n_nodes;
                const bool at_grade = !edge.is_elevated && !edge.is_tunnel;
                const float lane_w = edge.width / std::max(1.0f, static_cast<float>(edge.lanes));

                uint32_t prev_veh = has_start ? node_veh_wp[edge.start_node] : kNoWp;
                uint32_t prev_ped_L = has_start ? node_ped_wp[edge.start_node] : kNoWp;
                uint32_t prev_ped_R = prev_ped_L;

                const float sw_off = edge.width * 0.5f + edge.sidewalk_width * 0.5f;

                // Interior samples get their own waypoints; an end sample too when the edge has no node there.
                const std::size_t last = edge.samples.size() - 1;
                const std::size_t s_begin = has_start ? 1u : 0u;
                const std::size_t s_end = has_end ? last : last + 1u; // exclusive
                for (std::size_t s = s_begin; s < s_end; ++s) {
                    const Vec3f& cur = edge.samples[s];
                    const Vec3f dir = edge.samples[std::min(s + 1, last)] - edge.samples[s > 0 ? s - 1 : 0];
                    const float len2d = std::sqrt(dir.x * dir.x + dir.z * dir.z);
                    const float rx = (len2d > 1e-4f) ? (-dir.z / len2d) : 1.0f;
                    const float rz = (len2d > 1e-4f) ? (dir.x / len2d) : 0.0f;

                    const uint32_t cur_veh = add_wp(cur, veh_mask);
                    add_link(prev_veh, cur_veh, veh_mask, edge.speed_limit_kmh, lane_w);
                    prev_veh = cur_veh;

                    const uint32_t cur_ped_L = add_wp({cur.x - rx * sw_off, cur.y, cur.z - rz * sw_off}, NavAgent_Pedestrian);
                    const uint32_t cur_ped_R = add_wp({cur.x + rx * sw_off, cur.y, cur.z + rz * sw_off}, NavAgent_Pedestrian);
                    add_link(prev_ped_L, cur_ped_L, NavAgent_Pedestrian, ped_speed, edge.sidewalk_width);
                    add_link(prev_ped_R, cur_ped_R, NavAgent_Pedestrian, ped_speed, edge.sidewalk_width);
                    street_ped_waypoints.push_back(cur_ped_L);
                    street_ped_waypoints.push_back(cur_ped_R);
                    if (at_grade) {
                        snap_candidates.push_back(cur_ped_L);
                        snap_candidates.push_back(cur_ped_R);
                    }
                    prev_ped_L = cur_ped_L;
                    prev_ped_R = cur_ped_R;
                }

                if (has_end) {
                    add_link(prev_veh, node_veh_wp[edge.end_node], veh_mask, edge.speed_limit_kmh, lane_w);
                    add_link(prev_ped_L, node_ped_wp[edge.end_node], NavAgent_Pedestrian, ped_speed, edge.sidewalk_width);
                    // An edge without interior samples has a single sidewalk chain: do not emit the same link twice.
                    if (prev_ped_R != prev_ped_L) {
                        add_link(prev_ped_R, node_ped_wp[edge.end_node], NavAgent_Pedestrian, ped_speed, edge.sidewalk_width);
                    }
                }

                // Crosswalk connecting both sidewalks near intersections
                if (prev_ped_L != prev_ped_R) {
                    add_link(prev_ped_L, prev_ped_R, NavAgent_Pedestrian, ped_speed * 0.9f, 3.0f, true, false);
                }
            }

            // Nearest at-grade sidewalk waypoint of a street-side world point (3D distance), limited in horizontal reach
            // and in height difference so a door never links to a far-away or stacked road.
            constexpr float kSnapCellM = 24.0f;
            std::unordered_map<uint64_t, std::vector<uint32_t>> snap_grid;
            int32_t grid_x0 = INT32_MAX, grid_x1 = INT32_MIN, grid_z0 = INT32_MAX, grid_z1 = INT32_MIN;
            auto snap_cell = [](float v) { return static_cast<int32_t>(std::floor(v / kSnapCellM)); };
            auto snap_key = [](int32_t x, int32_t z) { return (static_cast<uint64_t>(static_cast<uint32_t>(z)) << 32) | static_cast<uint32_t>(x); };
            auto add_snap_candidate = [&](uint32_t wid) {
                const Vec3f& p = nav->waypoints[wid].position;
                if (!std::isfinite(p.x) || !std::isfinite(p.z)) return;
                const int32_t x = snap_cell(p.x), z = snap_cell(p.z);
                grid_x0 = std::min(grid_x0, x); grid_x1 = std::max(grid_x1, x);
                grid_z0 = std::min(grid_z0, z); grid_z1 = std::max(grid_z1, z);
                snap_grid[snap_key(x, z)].push_back(wid);
            };
            for (const uint32_t wid : snap_candidates) add_snap_candidate(wid);
            auto find_nearest_sidewalk = [&](const Vec3f& pos) -> uint32_t {
                uint32_t best = kNoWp;
                float best_d2 = std::numeric_limits<float>::infinity();
                if (snap_grid.empty() || !std::isfinite(pos.x) || !std::isfinite(pos.z)) return best;
                auto scan = [&](int32_t x, int32_t z) {
                    const auto it = snap_grid.find(snap_key(x, z));
                    if (it == snap_grid.end()) return;
                    for (const uint32_t wid : it->second) {
                        const Vec3f d = nav->waypoints[wid].position - pos;
                        const float h2 = d.x * d.x + d.z * d.z;
                        if (!(h2 <= max_snap * max_snap)) continue;
                        const float dy = std::abs(d.y);
                        if (dy > max_height_gap && dy > 0.5f * std::sqrt(h2)) continue;
                        const float d2 = h2 + d.y * d.y;
                        if (d2 < best_d2 || (d2 == best_d2 && wid < best)) {
                            best_d2 = d2;
                            best = wid;
                        }
                    }
                };
                // Square rings of cells around the point; ring r is at least (r - 1) cells away.
                const int32_t cx = snap_cell(pos.x), cz = snap_cell(pos.z);
                const int32_t reach = std::max({cx - grid_x0, grid_x1 - cx, cz - grid_z0, grid_z1 - cz, 0});
                for (int32_t r = 0; r <= reach; ++r) {
                    const float away = static_cast<float>(r - 1) * kSnapCellM;
                    if (away > 0.0f && (away > max_snap || away * away > best_d2)) break;
                    for (int32_t x = cx - r; x <= cx + r; ++x) {
                        if (r == 0) { scan(x, cz); continue; }
                        scan(x, cz - r);
                        scan(x, cz + r);
                    }
                    for (int32_t z = cz - r + 1; z <= cz + r - 1; ++z) {
                        scan(cx - r, z);
                        scan(cx + r, z);
                    }
                }
                return best;
            };

            // Alleys: walkable lanes joined to the sidewalks at both ends
            if (inputs[0].city) {
                std::vector<uint32_t> lane;
                for (const auto& alley : inputs[0].city->alleys) {
                    const std::size_t first = lane.size();
                    if (alley.samples.size() < 2) continue;
                    const uint32_t from = find_nearest_sidewalk(alley.samples.front()), to = find_nearest_sidewalk(alley.samples.back());
                    uint32_t prev = from;
                    for (const auto& p : alley.samples) {
                        const uint32_t wp = add_wp(p, NavAgent_Pedestrian);
                        add_link(prev, wp, NavAgent_Pedestrian, ped_speed, alley.width_m);
                        prev = wp;
                        lane.push_back(wp);
                    }
                    add_link(prev, to, NavAgent_Pedestrian, ped_speed, alley.width_m);
                    if (from == kNoWp && to == kNoWp) lane.resize(first); // Joined to nothing: no door may use it
                }
                for (const uint32_t wp : lane) add_snap_candidate(wp);
            }

            uint32_t next_so_id = 1;
            std::size_t unsnapped_entrances = 0;

            // 3. Connect every building's entrance + full multi-floor interior rooms & staircases!
            if (inputs[0].city && !inputs[0].city->empty()) {
                for (const auto& b : inputs[0].city->buildings) {
                    if (b.is_destroyed) continue;
                    const uint32_t ent_wp = add_wp(b.entrance_world_pos, NavAgent_Pedestrian, true, false, b.id, 0);
                    ++nav->total_entrances;

                    const uint32_t sw_wp = find_nearest_sidewalk(b.entrance_world_pos);
                    if (sw_wp != kNoWp) {
                        add_link(sw_wp, ent_wp, NavAgent_Pedestrian, ped_speed, 1.8f);
                    } else {
                        ++unsnapped_entrances;
                    }

                    const Vec3f fwd{-std::sin(b.yaw_rad), 0.0f, std::cos(b.yaw_rad)};
                    nav->smart_objects.push_back({next_so_id++, "door_enter", b.entrance_world_pos, fwd, b.id});

                    std::unordered_map<uint32_t, uint32_t> room_to_wp;
                    std::unordered_map<uint32_t, const RoomSpec*> room_by_id;
                    std::unordered_map<uint32_t, float> level_y; // floor_index -> height in the building frame
                    for (const auto& fp : b.floorplans) {
                        level_y[fp.floor_index] = fp.elevation_y - b.center.y;
                        for (const auto& room : fp.rooms) {
                            Vec3f stand = b.interior_doors.empty() ? room.local_center(0.0f) : room.nav_point;
                            stand.y = fp.elevation_y - b.center.y;
                            room_to_wp[room.id] = add_wp(b.local_to_world(stand), NavAgent_Pedestrian, false, true, b.id, room.id);
                            room_by_id[room.id] = &room;
                            ++nav->total_rooms;
                        }
                    }
                    auto wp_of = [&](uint32_t room) {
                        const auto it = room_to_wp.find(room);
                        return it == room_to_wp.end() ? kNoWp : it->second;
                    };
                    bool shop_door = false;

                    if (b.interior_doors.empty()) {
                        // City data without doors: the lobby opens on the street and connected rooms on each other.
                        for (const auto& fp : b.floorplans) {
                            for (const auto& room : fp.rooms) {
                                if (fp.floor_index == 0 && room.type == RoomType::Lobby) add_link(ent_wp, wp_of(room.id), NavAgent_Pedestrian, ped_speed * 0.8f, 1.4f);
                                for (const uint32_t other : room.connected_rooms) {
                                    if (other <= room.id || wp_of(other) == kNoWp) continue;
                                    const float climb = nav->waypoints[wp_of(room.id)].position.y - nav->waypoints[wp_of(other)].position.y;
                                    const bool is_stair = room.type == RoomType::Stairwell && std::abs(climb) > 1.0f;
                                    add_link(wp_of(room.id), wp_of(other), NavAgent_Pedestrian, is_stair ? ped_speed * 0.55f : ped_speed * 0.85f, 1.2f, false, is_stair);
                                }
                            }
                        }
                    } else {
                        // Every link goes through the middle of a doorway, then straight to the free spot of the room.
                        for (const auto& door : b.interior_doors) {
                            const Vec3f at = b.local_to_world(door.local_pos);
                            const uint32_t door_wp = add_wp(at, NavAgent_Pedestrian, false, true, b.id, 0);
                            auto enter = [&](uint32_t room_id) {
                                const auto room = room_by_id.find(room_id);
                                if (room == room_by_id.end()) return;
                                const Vec3f d = room->second->nav_point - door.local_pos;
                                const float across = door.along_x ? d.z : d.x, along = door.along_x ? d.x : d.z;
                                uint32_t from = door_wp;
                                // A walk almost parallel to the wall would clip the door jamb: step in first.
                                if (std::abs(along) > std::abs(across) * 1.2f) {
                                    const float in = std::copysign(std::min(0.55f, std::abs(across)), across);
                                    Vec3f step = door.local_pos;
                                    (door.along_x ? step.z : step.x) += in;
                                    from = add_wp(b.local_to_world(step), NavAgent_Pedestrian, false, true, b.id, 0);
                                    add_link(door_wp, from, NavAgent_Pedestrian, ped_speed * 0.85f, door.width_m);
                                }
                                add_link(from, wp_of(room_id), NavAgent_Pedestrian, ped_speed * 0.85f, door.width_m);
                            };
                            enter(door.room_a);
                            if (!door.is_exterior) {
                                enter(door.room_b);
                                continue;
                            }
                            const float ex = at.x - b.entrance_world_pos.x, ez = at.z - b.entrance_world_pos.z;
                            if (ex * ex + ez * ez < 1.0f) {
                                add_link(ent_wp, door_wp, NavAgent_Pedestrian, ped_speed * 0.8f, door.width_m);
                                continue;
                            }
                            // A shop with its own street door
                            const Vec3f outside = at + fwd * 0.9f;
                            const uint32_t out_wp = add_wp(outside, NavAgent_Pedestrian, false, false, b.id, 0);
                            add_link(out_wp, door_wp, NavAgent_Pedestrian, ped_speed * 0.8f, door.width_m);
                            add_link(find_nearest_sidewalk(outside), out_wp, NavAgent_Pedestrian, ped_speed, 1.8f);
                            nav->smart_objects.push_back({next_so_id++, "shop_browse", outside, fwd, b.id});
                            shop_door = true;
                        }
                        for (std::size_t f = 0; f < b.floorplans.size(); ++f) {
                            for (const auto& room : b.floorplans[f].rooms) {
                                if (room.type == RoomType::Elevator) {
                                    for (const uint32_t other : room.connected_rooms) {
                                        const auto it = room_by_id.find(other);
                                        if (other > room.id && it != room_by_id.end() && it->second->type == RoomType::Elevator) {
                                            add_link(wp_of(room.id), wp_of(other), NavAgent_Pedestrian, 5.4f, 1.1f);
                                        }
                                    }
                                }
                            }
                        }
                        for (const auto& core : b.vertical_cores) {
                            if (core.is_elevator || !level_y.count(core.from_floor)) continue;
                            const RoomSpec* below = nullptr;
                            for (const auto& fp : b.floorplans) {
                                if (fp.floor_index != core.from_floor) continue;
                                for (const auto& room : fp.rooms) {
                                    if (room.type == RoomType::Stairwell) below = &room;
                                }
                            }
                            if (!below) continue;
                            const RoomSpec* above = nullptr;
                            const float y0 = level_y[core.from_floor];
                            for (const uint32_t other : below->connected_rooms) {
                                const auto it = room_by_id.find(other);
                                if (it != room_by_id.end() && it->second->floor_index != below->floor_index && level_y[it->second->floor_index] > y0) above = it->second;
                            }
                            if (!above) continue;
                            // Two parallel flights: up to the half landing, turn, up to the next floor
                            const float y1 = level_y[above->floor_index];
                            const bool foot_at_max = below->nav_point.z > (core.min_z + core.max_z) * 0.5f;
                            float run = core.max_z - core.min_z - 0.9f;
                            for (const auto& pl : b.placements) {
                                if (pl.floor_index == core.from_floor && pl.piece_id == "stair_flight") { run = pl.scale.z; break; }
                            }
                            const float foot = foot_at_max ? core.max_z : core.min_z, turn = foot_at_max ? foot - run : foot + run;
                            const float xa = core.min_x + (core.max_x - core.min_x) * 0.25f, xb = core.min_x + (core.max_x - core.min_x) * 0.75f;
                            const Vec3f path[4] = {{xa, y0, foot}, {xa, (y0 + y1) * 0.5f, turn}, {xb, (y0 + y1) * 0.5f, turn}, {xb, y1, foot}};
                            uint32_t prev = wp_of(below->id);
                            for (int k = 0; k < 4; ++k) {
                                const uint32_t wp = add_wp(b.local_to_world(path[k]), NavAgent_Pedestrian, false, true, b.id, 0);
                                add_link(prev, wp, NavAgent_Pedestrian, ped_speed * 0.55f, 1.0f, false, k == 1 || k == 3);
                                prev = wp;
                            }
                            add_link(prev, wp_of(above->id), NavAgent_Pedestrian, ped_speed * 0.85f, 1.0f);
                        }
                    }
                    if (!shop_door && (b.zone == BuildingZone::Commercial || b.zone == BuildingZone::Downtown)) {
                        nav->smart_objects.push_back({next_so_id++, "shop_browse", b.local_to_world({b.width_m * 0.2f, 0.0f, b.depth_m * 0.5f + 0.8f}), fwd, b.id});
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

            // 5. Reachability validation: label the connected components of the pedestrian graph, take the one that
            //    holds the most street sidewalk waypoints as the main street network, and count what it reaches.
            std::size_t street_components = 0;
            if (do_validate && !street_ped_waypoints.empty()) {
                const std::size_t n_wp = nav->waypoints.size();
                std::vector<std::vector<uint32_t>> adj(n_wp);
                for (const auto& l : nav->links) {
                    if (!(l.agent_mask & NavAgent_Pedestrian)) continue;
                    if (l.from_id >= n_wp || l.to_id >= n_wp) continue;
                    adj[l.from_id].push_back(l.to_id);
                    if (l.bidirectional) adj[l.to_id].push_back(l.from_id);
                }

                std::vector<uint8_t> is_street(n_wp, 0u);
                for (uint32_t sw : street_ped_waypoints) is_street[sw] = 1u;

                std::vector<uint32_t> comp(n_wp, kNoWp);
                std::vector<std::size_t> comp_street_count;
                std::vector<uint32_t> stack;
                for (uint32_t seed_wp : street_ped_waypoints) { // creation order: deterministic labels
                    if (comp[seed_wp] != kNoWp) continue;
                    const uint32_t cid = static_cast<uint32_t>(comp_street_count.size());
                    comp_street_count.push_back(0);
                    comp[seed_wp] = cid;
                    stack.push_back(seed_wp);
                    while (!stack.empty()) {
                        const uint32_t u = stack.back();
                        stack.pop_back();
                        if (is_street[u]) ++comp_street_count[cid];
                        for (uint32_t v : adj[u]) {
                            if (comp[v] == kNoWp) {
                                comp[v] = cid;
                                stack.push_back(v);
                            }
                        }
                    }
                }
                street_components = comp_street_count.size();

                uint32_t main_comp = 0;
                for (uint32_t c = 1; c < static_cast<uint32_t>(comp_street_count.size()); ++c) {
                    if (comp_street_count[c] > comp_street_count[main_comp]) main_comp = c;
                }

                for (std::size_t i = 0; i < n_wp; ++i) {
                    if (comp[i] != main_comp) continue;
                    if (nav->waypoints[i].is_building_entrance) ++nav->reachable_entrances;
                    if (nav->waypoints[i].is_interior && nav->waypoints[i].room_id != 0u) ++nav->reachable_rooms;
                }
            }

            if (do_validate && nav->total_entrances > 0 && nav->reachable_entrances == 0) {
                res.error = "nav.build_city_graph: none of the " + std::to_string(nav->total_entrances) +
                            " building entrances is connected to the street sidewalk network";
                return res;
            }

            res.output = inputs[0];
            res.output.metadata["nav_unsnapped_entrances"] = std::to_string(unsnapped_entrances);
            if (do_validate) {
                res.output.metadata["nav_street_components"] = std::to_string(street_components);
                res.output.metadata["nav_unreachable_entrances"] =
                    std::to_string(nav->total_entrances - nav->reachable_entrances);
                res.output.metadata["nav_unreachable_rooms"] = std::to_string(nav->total_rooms - nav->reachable_rooms);
            }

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
