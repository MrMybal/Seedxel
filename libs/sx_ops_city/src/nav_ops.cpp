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
        "Builds multi-agent traffic & pedestrian navigation graphs (lanes, sidewalks, crosswalks, building entrances, interior rooms/stairs, Smart Objects) and validates reachability (CyVekyr-ready).",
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

            // Helper: nearest at-grade sidewalk waypoint of a street-side world point (3D distance), limited in
            // horizontal reach and in height difference so a door never links to a far-away or stacked road.
            auto find_nearest_sidewalk = [&](const Vec3f& pos) -> uint32_t {
                uint32_t best = kNoWp;
                float best_d2 = std::numeric_limits<float>::infinity();
                for (uint32_t wid : snap_candidates) {
                    const Vec3f d = nav->waypoints[wid].position - pos;
                    const float h2 = d.x * d.x + d.z * d.z;
                    if (!(h2 <= max_snap * max_snap)) continue;
                    const float dy = std::abs(d.y);
                    if (dy > max_height_gap && dy > 0.5f * std::sqrt(h2)) continue;
                    const float d2 = h2 + d.y * d.y;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best = wid;
                    }
                }
                return best;
            };

            uint32_t next_so_id = 1;
            std::size_t unsnapped_entrances = 0;

            // 3. Connect every building's entrance + full multi-floor interior rooms & staircases!
            if (inputs[0].city && !inputs[0].city->empty()) {
                for (const auto& b : inputs[0].city->buildings) {
                    const uint32_t ent_wp = add_wp(b.entrance_world_pos, NavAgent_Pedestrian, true, false, b.id, 0);
                    ++nav->total_entrances;

                    const uint32_t sw_wp = find_nearest_sidewalk(b.entrance_world_pos);
                    if (sw_wp != kNoWp) {
                        add_link(sw_wp, ent_wp, NavAgent_Pedestrian, ped_speed, 1.8f);
                    } else {
                        ++unsnapped_entrances;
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
                            Vec3f rpos = b.local_to_world(room.local_center(fy));
                            if (room.polygon.size() >= 3) {
                                // Rooms clipped to a polygonal footprint: stand inside the real outline.
                                float sum_x = 0.0f, sum_z = 0.0f;
                                for (const auto& pv : room.polygon) {
                                    sum_x += pv.x;
                                    sum_z += pv.z;
                                }
                                const float inv = 1.0f / static_cast<float>(room.polygon.size());
                                rpos.x = sum_x * inv;
                                rpos.z = sum_z * inv;
                            }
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
                            const auto it_a = room_to_wp.find(room.id);
                            if (it_a == room_to_wp.end()) continue;
                            const uint32_t a = it_a->second;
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
                    if (nav->waypoints[i].is_interior) ++nav->reachable_rooms;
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
