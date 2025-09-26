
#include <assert.h>
#include <omp.h>

#include <algorithm>
#include <iostream>
#include <optional>
#include <vector>
#include <array>
#include <utility>
#include <numeric>

#include "common.h"

namespace traffic_prng {
extern PRNG* engine;
}

namespace {
inline int safeMod(int x, int L) { 
    int r = x % L;
    return r < 0 ? r + L : r; 
}

// one-lane snapshot at time t
struct LaneView {
    std::vector<int> cars; // car indxs which are in the lane 
    std::vector<int> sorted_pos; // position of cars[], asc order
};

// global state of lanes
struct State {
    std::vector<int> pos; // pos of the ith car
    std::vector<int> vel; // vel of the ith car
    std::vector<int> lane; // lane of the ith car 
};

// 2 laneviews for each lane in state, build from current global state
std::array<LaneView, 2> buildLaneViews(const State& st, int n) {
    std::array<LaneView, 2> lv;
    lv[0].cars.reserve(n);
    lv[1].cars.reserve(n);

    // 1) bucket cars by lane (single pass)
    for (int i = 0; i < n; ++i) {
        lv[st.lane[i]].cars.push_back(i);
    }

    // 2) per-lane build+sort can run in parallel
    auto build_one = [&](int lane) {
        auto &cars = lv[lane].cars;
        auto &posv = lv[lane].sorted_pos;
        posv.resize(cars.size());
        for (size_t k = 0; k < cars.size(); ++k) posv[k] = st.pos[cars[k]];

        std::vector<size_t> idx(cars.size());
        std::iota(idx.begin(), idx.end(), size_t{0});
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b){
            return posv[a] < posv[b];
        });

        std::vector<int> cars2(cars.size()), pos2(cars.size());
        for (size_t k = 0; k < idx.size(); ++k) {
            cars2[k] = cars[idx[k]];
            pos2[k]  = posv[idx[k]];
        }
        cars.swap(cars2);
        posv.swap(pos2);
    };

    if (!omp_in_parallel()) {
        #pragma omp parallel sections
        {
            #pragma omp section
            { build_one(0); }
            #pragma omp section
            { build_one(1); }
        }
    } else {
        // Already inside a team (e.g., called in an omp single).
        build_one(0);
        build_one(1);
    }

    return lv;
}

inline bool isEmptyAtPos(const LaneView& lv, int pos) {
    return !std::binary_search(lv.sorted_pos.begin(), lv.sorted_pos.end(), pos);
}

inline int forwardDistance(int fromPos, int toPos, int len) {
    return (toPos >= fromPos) ? (toPos - fromPos) : (toPos + len - fromPos);
}

// Find next car **ahead** in this lane by absolute position (not by index in lv.cars).
// Returns the car-id, or -1 if none ahead within one lap (e.g., lane empty OR only me in lane).
inline int getFrontCar(const LaneView& lv, int myPos) {
    if (lv.cars.empty()) return -1;
    auto it = std::upper_bound(lv.sorted_pos.begin(), lv.sorted_pos.end(), myPos);
    if (it == lv.sorted_pos.end()) {
        int firstPos = lv.sorted_pos.front();
        if (firstPos == myPos && lv.sorted_pos.size() == 1) return -1;
        int idx = 0;
        return lv.cars[idx];
    } else {
        int idx = int(it - lv.sorted_pos.begin());
        return lv.cars[idx];
    }
}

// Find previous car **behind** (strictly less than myPos, wrapping). Returns car-id or -1 if none.
inline int getBehindCar(const LaneView& lv, int myPos) {
    if (lv.cars.empty()) return -1;
    auto it = std::lower_bound(lv.sorted_pos.begin(), lv.sorted_pos.end(), myPos);
    if (it == lv.sorted_pos.begin()) {
        int lastPos = lv.sorted_pos.back();
        if (lastPos == myPos && lv.sorted_pos.size() == 1) return -1; // only me at this x
        int idx = int(lv.sorted_pos.size()) - 1;
        return lv.cars[idx];
    } else {
        int idx = int(it - lv.sorted_pos.begin()) - 1;
        return lv.cars[idx];
    }
}
} // end of namespace

void executeSimulation(Params params, std::vector<Car> cars) {
    int num_cars = params.n;
    int road_length = params.L;
    int vmax = params.vmax;

    State st;
    st.pos.resize(num_cars); 
    st.vel.resize(num_cars);
    st.lane.resize(num_cars);

    // copy state from input into our global state representation
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < num_cars; i++) {
        st.pos[i] = cars[i].position;
        st.vel[i] = cars[i].v;
        st.lane[i] = cars[i].lane;
    }

    std::vector<char> pending_start(num_cars, 0); // cars pending slow-start
    std::vector<char> want_change(num_cars, 0);
    std::vector<int>  new_lane(num_cars);
    std::vector<int>  new_vel(num_cars);
    std::vector<int>  new_pos(num_cars);
    std::vector<char> slow_flip(num_cars), decel_flip(num_cars);

    // core functionality, similar to pseudocode structure
    for (int epoch = 0; epoch < params.steps; epoch++) {

        // exactly two draws per car, in car-id order (deterministic), NO PARALLELIZATION??
        for (int i = 0; i < num_cars; i++) {
            slow_flip[i]  = flip_coin(params.p_start, traffic_prng::engine) ? 1 : 0;
            decel_flip[i] = flip_coin(params.p_dec,   traffic_prng::engine) ? 1 : 0;
        }

        // Views BEFORE lane change
        auto lanes_prev = buildLaneViews(st, num_cars);

        // ---------- Phase 1: lane-change decision ----------
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < num_cars; ++i) {
            want_change[i] = 0;

            const int cur   = st.lane[i];
            const int oth   = cur ^ 1;
            const int myPos = st.pos[i];
            const int myV   = st.vel[i];

            const LaneView& curLV = lanes_prev[cur];
            const LaneView& othLV = lanes_prev[oth];

            int c2 = getFrontCar(curLV, myPos);
            int c3 = getFrontCar(othLV, myPos);
            int c0 = getBehindCar(othLV, myPos);

            int d2 = (c2 == -1) ? road_length : forwardDistance(myPos, st.pos[c2], road_length);
            int d3 = (c3 == -1) ? road_length : forwardDistance(myPos, st.pos[c3], road_length);
            int d0 = (c0 == -1) ? road_length : forwardDistance(st.pos[c0], myPos, road_length);
            int v0 = (c0 == -1) ? 0 : st.vel[c0];

            bool cri4 = (c0 == -1) ? true : (d0 > v0);   // safe from behind

            want_change[i] = ((d2 < d3) && (myV >= d2) && isEmptyAtPos(othLV, myPos) && cri4) ? 1 : 0;
        }

        // ---------- Phase 2: apply lane changes simultaneously ----------
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < num_cars; i++) {
            new_lane[i] = st.lane[i] ^ (want_change[i] ? 1 : 0);
        }
        st.lane = new_lane;

        // Views AFTER lane change (for speed rules)
        auto lanes = buildLaneViews(st, num_cars);

        // ---------- Phase 3: velocity & position update ----------
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < num_cars; i++) {
            int v   = st.vel[i];
            int ln  = st.lane[i];
            int pos = st.pos[i];

            const LaneView& curLV = lanes[ln];

            int c2 = getFrontCar(curLV, pos);
            int d  = (c2 == -1) ? road_length : forwardDistance(pos, st.pos[c2], road_length);
            int vj = (c2 == -1) ? 0           : st.vel[c2];

            // pending slow-start (from previous epoch)
            char start_prev = pending_start[i];
            if (start_prev) { v = 1; pending_start[i] = 0; }

            bool suppress_accel = false;
            // Rule 1: Slow start
            if (v == 0 && d > 1) {
                if (!slow_flip[i]) {
                    v = 0;
                    suppress_accel = true;
                    pending_start[i] = 1; // grant v=1 next epoch
                }
            }

            // Rule 2: Deceleration (3 cases)
            bool modified = false;
            if (d <= v) {
                if (vj > v || v < 2) { v = d - 1; modified = true; }
                else if (vj <= v && v >= 2) {
                    v = std::min(d - 1, v - 2);
                    modified = true;
                }
            } else if (v < d && d <= 2 * v && vj <= v) {
                v -= (v - vj) / 2;
                modified = true;
            }

            // Rule 3: Acceleration 
            if (!suppress_accel && !modified && !start_prev && v < vmax && (v + 1) < d) {
                ++v;
            }

            // Rule 4: Random deceleration
            if (v > 0 && decel_flip[i]) --v;

            new_vel[i] = std::max(0, v);
            new_pos[i] = safeMod(pos + new_vel[i], road_length);
        }

        st.pos.swap(new_pos);
        st.vel.swap(new_vel);

        // sync cars vector for reporting
        for (int i = 0; i < num_cars; i++) {
            cars[i].id       = i;
            cars[i].lane     = st.lane[i];
            cars[i].position = st.pos[i];
            cars[i].v        = st.vel[i];
        }

        reportResult(cars, epoch);
    }

    // Final report
    for (int i = 0; i < num_cars; i++) {
        cars[i].id       = i;
        cars[i].lane     = st.lane[i];
        cars[i].position = st.pos[i];
        cars[i].v        = st.vel[i];
    }
    reportFinalResult(cars);
} 
