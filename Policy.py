"""
policy.py — Student Code
─────────────────────────────────────────────────────────────────────────────
The only function you need to implement: compute_policy(api)

Input:  api   — A DroneAPI object provided by server.py:
    api.get_all_states()                → list[tuple(row,col,damage)]
    api.get_possible_actions(state)     → list[str]  (empty if terminal)
    api.get_transitions(state, action)  → list[(next_state, prob)]
    api.get_reward(state, action, next_state) → float
    api.is_terminal(state)             → bool
    api.get_env_params()               → dict  {'fwd','left','right','gamma','rows','cols','portals'}
    api.get_storm_zone()               → dict | None  {r1,c1,r2,c2,eMin,eMax,eExpected}

Output: dict  — mapping state → action
    Key:   tuple (row, col, damage)  OR  string "row,col,damage"
    Value: one of 'N', 'S', 'E', 'W'

Scoring (per episode, max 5 episodes):
    Goal reached  : +300
    Medkit (fresh): +25, damage -1
    Storm S1      : -50,  damage +1
    Storm S2      : -100, damage +1
    Storm S3      : -125, damage +2
    Portal use    : -5
    Wall hit      : -3 extra
    Storm zone    : -random(eMin..eMax) each step inside
    Step cost     : -DMG_COST[damage]  where DMG_COST = [1,2,5,9,15]
    Timeout (80)  : -250
    Crash (dmg=5) : -200
─────────────────────────────────────────────────────────────────────────────
"""

import itertools


def compute_policy(api):
    params = api.get_env_params()
    gamma = params['gamma']
    THETA = 1e-4
    MAX_ITER = 600
    DMG_COST = [1, 2, 5, 9, 15]

    states = api.get_all_states()

    # recognize the medkits by the reward = 25
    medkit_cells = set()
    for s in states:
        if api.is_terminal(s):
            continue
        for a in api.get_possible_actions(s):
            for ns, prob in api.get_transitions(s, a):
                if api.get_reward(s, a, ns) == 25:
                    medkit_cells.add((ns[0], ns[1]))
    medkit_cells_list = sorted(list(medkit_cells))

    eaten_subsets = []
    for i in range(len(medkit_cells_list) + 1):
        for combo in itertools.combinations(medkit_cells_list, i):
            eaten_subsets.append(tuple(sorted(combo)))
    eaten_subsets.sort(key=len, reverse=True)  # بزرگ‌ترین اول

    V_dict = {}
    Policy_dict = {}

    for eaten in eaten_subsets:
        eaten_set = set(eaten)
        V = {s: 0.0 for s in states}

        for _ in range(MAX_ITER):
            delta = 0.0
            new_V = {}

            for s in states:
                if api.is_terminal(s):
                    new_V[s] = 0.0
                    continue

                actions = api.get_possible_actions(s)
                if not actions:
                    new_V[s] = V[s]
                    continue

                best_val = float('-inf')

                for a in actions:
                    q = _calc_q(s, a, api, V, V_dict,
                                medkit_cells, eaten_set,
                                gamma, DMG_COST)
                    if q > best_val:
                        best_val = q

                delta = max(delta, abs(best_val - V[s]))
                new_V[s] = best_val

            V = new_V
            if delta < THETA:
                break

        V_dict[eaten] = V

        policy = {}
        for s in states:
            if api.is_terminal(s):
                continue
            actions = api.get_possible_actions(s)
            if not actions:
                continue

            best_action, best_q = None, float('-inf')
            for a in actions:
                q = _calc_q(s, a, api, V, V_dict,
                            medkit_cells, eaten_set,
                            gamma, DMG_COST)
                if q > best_q:
                    best_q, best_action = q, a

            if best_action:
                policy[s] = best_action

        Policy_dict[eaten] = policy

    class MemoryDict(dict):
        def __init__(self, medkits, p_dict, api_ref):
            self.medkits = set(medkits)
            self.p_dict = p_dict
            self.api = api_ref
            self.eaten = set()
            self.last_state = None

        def _update_memory(self, state):
            # ریست حافظه بعد از terminal
            if self.last_state is not None and self.api.is_terminal(self.last_state):
                self.eaten = set()
            self.last_state = state

            pos = (state[0], state[1])
            if pos in self.medkits:
                self.eaten.add(pos)

        def _get_action(self, state):
            self._update_memory(state)
            e_tuple = tuple(sorted(self.eaten))
            sub_policy = self.p_dict.get(e_tuple, self.p_dict.get((), {}))
            return sub_policy.get(state, 'N')

        def __getitem__(self, state):
            return self._get_action(state)

        def get(self, state, default=None):
            self._update_memory(state)
            e_tuple = tuple(sorted(self.eaten))
            sub_policy = self.p_dict.get(e_tuple, self.p_dict.get((), {}))
            return sub_policy.get(state, default)

        def keys(self):
            return self.p_dict.get((), {}).keys()

        def items(self):
            return self.p_dict.get((), {}).items()

    return MemoryDict(medkit_cells_list, Policy_dict, api)


def _calc_q(s, a, api, V, V_dict, medkit_cells, eaten_set, gamma, DMG_COST):
    q = 0.0
    current_dmg = s[2]

    for ns, prob in api.get_transitions(s, a):
        base_reward = api.get_reward(s, a, ns)
        medkit_pos = (ns[0], ns[1])

        if medkit_pos in medkit_cells and ns != s:

            normal_reward = -DMG_COST[current_dmg]
            real_dmg = min(current_dmg + 1, len(DMG_COST) - 1)
            real_ns  = (ns[0], ns[1], real_dmg)
            q += prob * (normal_reward + gamma * V.get(real_ns, 0.0))

        else:
            q += prob * (base_reward + gamma * V.get(ns, 0.0))

    return q
