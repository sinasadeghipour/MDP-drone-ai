"""
local_env.py — Standalone MDP environment for testing and visualization.
Mirrors Server.py's DroneAPI without requiring Flask.
"""
import random


class DroneAPI:
    DMG_COST = [1, 2, 5, 9, 15]
    WALL_PENALTY = 3
    GOAL_REWARD = 300
    STORM_REWARD = {1: -50, 2: -100, 3: -125}
    STORM_DMG_INC = {1: 1, 2: 1, 3: 2}
    MAX_DAMAGE = 4
    MOVE = {'N': (-1, 0), 'S': (1, 0), 'E': (0, 1), 'W': (0, -1)}
    PERP = {'N': ['W', 'E'], 'S': ['E', 'W'], 'E': ['N', 'S'], 'W': ['S', 'N']}

    def __init__(self, env, params):
        self._env = env
        self._params = params
        self._grid = env['grid']
        self._rows = env['rows']
        self._cols = env['cols']
        self._storm_sev = env.get('stormSev', {})
        self._storm_zone = env.get('stormZone')
        self._portals = env.get('portalPairs', [])

    def _cell(self, r, c):
        return self._grid[r][c]

    def _in_bounds(self, r, c):
        return 0 <= r < self._rows and 0 <= c < self._cols

    def _is_obstacle(self, r, c):
        return self._cell(r, c) == 'obstacle'

    def _portal_dest(self, r, c):
        for pair in self._portals:
            a, b = pair['a'], pair['b']
            if a['row'] == r and a['col'] == c:
                return (b['row'], b['col'])
            if b['row'] == r and b['col'] == c:
                return (a['row'], a['col'])
        return None

    def _in_zone(self, r, c):
        z = self._storm_zone
        if not z:
            return False
        return z['r1'] <= r <= z['r2'] and z['c1'] <= c <= z['c2']

    def _try_move(self, row, col, action):
        dr, dc = self.MOVE[action]
        nr, nc = row + dr, col + dc
        if not self._in_bounds(nr, nc) or self._is_obstacle(nr, nc):
            return (row, col, True)
        return (nr, nc, False)

    def _resolve_portal(self, r, c):
        t = self._cell(r, c)
        if t in ('portal_a', 'portal_b'):
            dest = self._portal_dest(r, c)
            if dest:
                return dest[0], dest[1], True
        return r, c, False

    def _next_damage(self, dmg, dest_r, dest_c):
        t = self._cell(dest_r, dest_c)
        if t == 'storm':
            sev = self._storm_sev.get(f'{dest_r},{dest_c}', 1)
            return dmg + self.STORM_DMG_INC[sev]
        if t == 'medkit':
            return max(dmg - 1, 0)
        return dmg

    def get_env_params(self):
        return {
            'fwd': self._params['fwd'],
            'left': self._params['left'],
            'right': self._params['right'],
            'gamma': self._params['gamma'],
            'rows': self._rows,
            'cols': self._cols,
            'portals': self._portals,
        }

    def get_storm_zone(self):
        return self._storm_zone

    def get_all_states(self):
        states = []
        for r in range(self._rows):
            for c in range(self._cols):
                t = self._cell(r, c)
                if t == 'obstacle':
                    continue
                for d in range(self.MAX_DAMAGE + 1):
                    states.append((r, c, d))
        return states

    def get_possible_actions(self, state):
        r, c, dmg = state
        if self._cell(r, c) == 'goal':
            return []
        return ['N', 'S', 'E', 'W']

    def get_transitions(self, state, action):
        row, col, dmg = state
        fwd = self._params['fwd']
        left = self._params['left']
        right = self._params['right']
        perps = self.PERP[action]

        outcomes = {
            action: fwd,
            perps[0]: left,
            perps[1]: right,
        }

        result = {}
        for act, prob in outcomes.items():
            if prob == 0:
                continue
            nr, nc, wall = self._try_move(row, col, act)
            pr, pc, was_portal = self._resolve_portal(nr, nc)
            new_dmg = min(self._next_damage(dmg, pr, pc), self.MAX_DAMAGE)
            ns = (pr, pc, new_dmg)
            result[ns] = result.get(ns, 0) + prob

        return list(result.items())

    def get_reward(self, state, action, next_state):
        r, c, dmg = state
        nr, nc, ndmg = next_state

        t = self._cell(nr, nc)

        if t == 'goal':
            return self.GOAL_REWARD

        wall_hit = (r == nr and c == nc)

        reward = 0.0

        if wall_hit:
            reward += -self.DMG_COST[dmg] - self.WALL_PENALTY
        elif t == 'storm':
            sev = self._storm_sev.get(f'{nr},{nc}', 1)
            reward += self.STORM_REWARD[sev]
        elif t == 'medkit':
            reward += 25
        elif t in ('portal_a', 'portal_b'):
            reward += -5
        else:
            reward += -self.DMG_COST[dmg]

        if not wall_hit and t != 'goal' and self._in_zone(nr, nc):
            z = self._storm_zone
            if z:
                reward -= z['eExpected']

        return reward

    def is_terminal(self, state):
        r, c, _ = state
        return self._cell(r, c) == 'goal'

    def get_cell_type(self, state):
        r, c, _ = state
        return self._cell(r, c)

    def get_storm_severity(self, state):
        r, c, _ = state
        return self._storm_sev.get(f'{r},{c}', 1)

    def is_in_storm_zone(self, state):
        r, c, _ = state
        return self._in_zone(r, c)


def make_sample_env():
    """Create a representative 10x10 grid for plot generation."""
    rows, cols = 10, 10
    grid = [['normal'] * cols for _ in range(rows)]

    # Obstacles
    for r, c in [(1,1),(1,2),(2,1),(4,3),(4,4),(4,5),(6,7),(6,8),(7,7),(3,8),(3,9),(8,2),(8,3)]:
        grid[r][c] = 'obstacle'

    # Goal
    grid[0][9] = 'goal'

    # Storms of varying severity
    for r, c in [(2,5),(2,6),(3,5)]:
        grid[r][c] = 'storm'
    for r, c in [(5,2),(5,3)]:
        grid[r][c] = 'storm'
    grid[7][5] = 'storm'

    storm_sev = {
        '2,5': 1, '2,6': 1, '3,5': 2,
        '5,2': 1, '5,3': 1,
        '7,5': 3,
    }

    # Medkits
    grid[4][8] = 'medkit'
    grid[7][2] = 'medkit'

    # Portals
    grid[6][1] = 'portal_a'
    grid[1][8] = 'portal_b'
    portals = [{'a': {'row': 6, 'col': 1}, 'b': {'row': 1, 'col': 8}}]

    env = {
        'rows': rows,
        'cols': cols,
        'grid': grid,
        'stormSev': storm_sev,
        'stormZone': {'r1': 7, 'c1': 6, 'r2': 9, 'c2': 9,
                      'eMin': 5, 'eMax': 15, 'eExpected': 10.0},
        'portalPairs': portals,
        'startPos': {'row': 9, 'col': 0},
    }

    params = {
        'fwd': 0.85,
        'left': 0.08,
        'right': 0.07,
        'gamma': 0.95,
    }

    return env, params