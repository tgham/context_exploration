from enum import Enum
import gymnasium as gym
from gymnasium import spaces
gym.logger.set_level(40)  # Sets logger to 'Error' only, silencing warnings
import numpy as np
from plotter import *
import matplotlib.pyplot as plt
from matplotlib import animation
import seaborn as sns
import scipy
from scipy.spatial.distance import cdist
from scipy.special import softmax
import warnings
import heapq
import copy
from collections import defaultdict
from IPython.display import display, clear_output
from BAMCP.utils import *
from itertools import permutations, combinations
from BAMCP.samplers import GridSampler



class Actions(Enum):
    right = 0
    up = 1
    left = 2
    down = 3

class GridEnv(gym.Env):
    """
    Grid task in which each cell holds a Bernoulli outcome.

    Outcome convention:
        success_val: value of a success (e.g. no cost / a reward)
        failure_val: value of a failure (e.g. a cost / no reward)
        p_success:   (N, N) probability that each cell is a success
        outcomes:    (N, N) realised outcome value of each cell (success_val or failure_val)

    The `objective` sets the outcome values:
        'costs':   success_val = 0, failure_val = -1
        'rewards': success_val = 1, failure_val = 0
        'both':    success_val = 1, failure_val = -1
    """

    ## old attribute names -> new names, for unpickling envs saved before the success/failure rename
    _LEGACY_ATTRS = {
        'costs': 'outcomes',
        'costss': 'outcomes_by_trial',
        'low_cost': 'success_val',
        'high_cost': 'failure_val',
        'p_costs': 'p_success',
        'path_actual_costs': 'path_actual_values',
        'path_expected_costs': 'path_expected_values',
    }

    def __setstate__(self, state):
        for old, new in self._LEGACY_ATTRS.items():
            if old in state and new not in state:
                state[new] = state.pop(old)
        self.__dict__.update(state)

    def __init__(self, N, n_trials, expt_info, beta_params=None, seed=None):
        
        ## seed
        if seed is None:
            seed = np.random.randint(0, 1000)
        self.seed = seed
        np.random.seed(self.seed)

        ## initialise the grid
        self.N = N
        x = np.arange(N)
        y = np.arange(N)
        X,Y = np.meshgrid(x,y)
        self.locations = np.column_stack([X.ravel(), Y.ravel()])
        self.expt = expt_info['type']
        self.context = expt_info['context']
        self.n_afc = expt_info['n_afc'] if 'n_afc' in expt_info else 2
        if expt_info['objective'] is not None:
            self.objective = expt_info['objective']
        else:
            self.objective = 'costs'

        ### misc gym inits
        
        # Observation space is a 2D location on the grid
        self.observation_space = gym.spaces.Box(
            low=np.array([0, 0]),  # Minimum x and y
            high=np.array([self.N - 1, self.N - 1]),  # Maximum x and y
            dtype=np.int32
        )
        self.info = {} ## dummy info for compatibility with gym API

        ## define actions
        """
        The following dictionary maps abstract actions from `self.action_space` to 
        the direction we will walk in if that action is taken.
        i.e. 0 corresponds to "right", 1 to "up" etc.
        """
        self.action_space = spaces.Discrete(4)
        self.action_to_direction = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
        self.direction_to_action = {tuple(v): k for k, v in enumerate(self.action_to_direction)}
        self.n_actions = 4

        ## action labels (NB these deviate from env action space, because axes are flipped for plotting
        self.action_labels = ['down', 'right', 'up', 'left']

        ## define abstract sequences
        if self.N%2==1:
            self.path_len = self.N-1
        else:
            self.path_len = self.N-2
        max_turns =1
        self.abstract_sequences = self.generate_abstract_sequences(self.path_len, max_turns)

        ## initialise grid
        init_done = False
        t=0
        while not init_done:
            paths_found = False
            if self.objective == 'rewards':
                self.failure_val, self.success_val = 0, 1
            elif self.objective == 'costs':
                self.failure_val, self.success_val = -1, -0
            elif self.objective == 'both':
                self.failure_val, self.success_val = -1, 1
            self.alpha_row = beta_params['alpha_row']
            self.beta_row = beta_params['beta_row']
            self.alpha_col = beta_params['alpha_col']
            self.beta_col = beta_params['beta_col']
            
            ### determine context
            if self.context == 'row':
                self.row_p = np.random.beta(self.alpha_row,self.beta_row, self.N)
                self.col_q = np.ones(self.N)
                self.p_success = np.outer(self.row_p, self.col_q)
            elif self.context == 'column':
                self.row_p = np.ones(self.N)
                self.col_q = np.random.beta(self.alpha_col, self.beta_col, self.N)
                self.p_success = np.outer(self.row_p, self.col_q)


            ####  define outcomes

            ## actual binary outcomes (success/failure) for each cell, assuming they are the same across trials
            self.outcomes = np.array([self.failure_val if r>self.p_success.flatten()[ri] else self.success_val for ri, r in enumerate(np.random.random(self.N**2))]).reshape(self.N, self.N)

            ## check if decent spread of successes and failures - i.e. mean outcome should be around the mean of the two outcome values, +/- some tolerance
            mean_outcome = np.mean(self.outcomes)
            ideal_mean_outcome = (self.failure_val + self.success_val)/2
            tol = 0.05
            if (mean_outcome<ideal_mean_outcome-tol) or (mean_outcome>ideal_mean_outcome+tol):
                continue

            ## init trial info, depending on the expt type
            self.starts = []
            self.goals = []
            self.dominant_axis_A = []
            self.dominant_axis_B = []
            self.dominant_axis_C = []
            self.path_states = []
            self.path_actions = []
            self.sampled_abstract_sequences = []
            self.context_alignment = []
            self.path_actual_values = []
            self.path_expected_values = []
            self.n_trials = n_trials
            self.path_aligned_states = []  ## states on each path that are aligned with context
            self.path_orthogonal_states = []  ## states on each path that are orthogonal to context


            ## generate relevant trial info for each trial
            for t in range(n_trials):

                try:
                    max_turns=1
                    sampled_abstract_sequences, path_actions, path_states, starts, goals = self.sample_paths()
                    self.starts.append(starts)
                    self.goals.append(goals)
                    self.path_states.append(path_states)
                    self.path_actions.append(path_actions)
                    self.sampled_abstract_sequences.append(sampled_abstract_sequences)

                    ## more info on A and B wrt/ orientation and context
                    dominant_axis_list = [self.dominant_axis_A, self.dominant_axis_B, self.dominant_axis_C]
                    for si, s_a_s in enumerate(sampled_abstract_sequences):
                        alignment_tmp = []
                        
                        # determine the dominant axis - i.e. is the path more vertical or horizontal?
                        if s_a_s[0]> s_a_s[1]:
                            dominant_axis_list[si].append('vertical')
                            if self.context == 'row':
                                alignment_tmp.append('orthogonal')
                            elif self.context == 'column':
                                alignment_tmp.append('aligned')
                        elif s_a_s[0]< s_a_s[1]:
                            dominant_axis_list[si].append('horizontal')
                            if self.context == 'row':
                                alignment_tmp.append('aligned')
                            elif self.context == 'column':
                                alignment_tmp.append('orthogonal')
                        elif s_a_s[0]==s_a_s[1]:
                            dominant_axis_list[si].append('L-shaped')
                            alignment_tmp.append('L-shaped')
                        self.context_alignment.append(alignment_tmp)


                    ## save actual and expected (summed outcome) values of the paths
                    path_actual_values = []
                    path_expected_values = []
                    for path in self.path_states[t]:

                        ## pq = p(success)
                        path_expected_value = np.sum([self.p_success[x, y]*self.success_val + (1-self.p_success[x, y])*self.failure_val for x, y in path])
                        path_actual_value = np.sum([self.outcomes[x, y] for x, y in path])
                        path_expected_values.append(path_expected_value)
                        path_actual_values.append(path_actual_value)
                    self.path_expected_values.append(path_expected_values)
                    self.path_actual_values.append(path_actual_values)
                    
                    paths_found = True

                except:
                    break


            ## if all the SGs and paths have been found, then we then need to check overlap across trials
            if len(self.starts)==self.n_trials:
        
                ## hacky fix: make sure all coordinates in the path_states list are tuples of int, rather than tuples of int64
                for t in range(self.n_trials):
                    for p, path in enumerate(self.path_states[t]):
                        self.path_states[t][p] = [tuple([int(x) for x in state]) for state in path]
                
                ## get info on path overlaps 
                self.most_overlap = []
                self.path_future_overlaps = []
                self.path_future_row_overlaps = np.zeros((self.n_trials, self.n_afc))
                self.path_future_col_overlaps = np.zeros((self.n_trials, self.n_afc))
                self.path_future_row_and_col_overlaps = np.zeros((self.n_trials, self.n_afc))
                self.path_future_rel_overlaps = np.zeros((self.n_trials, self.n_afc))
                self.path_future_irrel_overlaps = np.zeros((self.n_trials, self.n_afc))

                ## check that no starts or goals are shared across trials
                all_starts = [tuple(s) for trial_starts in self.starts for s in trial_starts]
                all_goals = [tuple(g) for trial_goals in self.goals for g in trial_goals]
                n_distinct_starts = len(set(all_starts))
                n_distinct_goals = len(set(all_goals))
                n_distinct_starts_and_goals = len(set(all_starts + all_goals))
                if (n_distinct_starts != self.n_afc * self.n_trials) or (n_distinct_goals != self.n_afc * self.n_trials) or (n_distinct_starts_and_goals != 2 * self.n_afc * self.n_trials):
                    continue
                    
                for t in range(self.n_trials-1):

                    ## overlaps
                    n_overlaps = []
                    for path in self.path_states[t]:
                        path = path.copy()
                        intersections = []
                        for next_t in range(t+1, self.n_trials):
                            for next_path in self.path_states[next_t]:
                                next_path = next_path.copy()
                                intersection = set(path).intersection(set(next_path))
                                
                                ## if path and next_path share start and end, remove them from the intersection
                                if (path[0][0], path[0][1]) == (next_path[0][0], next_path[0][1]):
                                    intersection = intersection - set([path[0]])
                                if (path[-1][0], path[-1][1]) == (next_path[-1][0], next_path[-1][1]):
                                    intersection = intersection - set([path[-1]])


                                ## allow double counting (e.g. if [x,y] appears in trials 2 and 3, count it twice)
                                # intersections.extend(intersection)

                                ## or, prevent double counting of states by seeing if they have already been counted (e.g. if [x,y] appears in trials 2 and 3, count it once))
                                for state in intersection:
                                    if state not in intersections:
                                        intersections.append(state)
                        n_overlaps.append(len(intersections))
                    self.path_future_overlaps.append(n_overlaps)
                    self.most_overlap.append(np.argmax(n_overlaps))


                    ## for each path, check how many subsequently visited states are on rows or columns covered by these paths
                    for p, path in enumerate(self.path_states[t]):
                        row_overlap = []
                        col_overlap = []

                        ## get the rows and columns that are covered by the first path
                        p_rows = [state[0] for state in path]
                        p_cols = [state[1] for state in path]

                        ## loop through the future paths and check how many of them cover these rows and columns
                        for next_t in range(t+1, self.n_trials):
                            rel_overlap_tmp = []
                            irrel_overlap_tmp = []
                            for next_path in self.path_states[next_t]:
                                for state in next_path:
                                    if state[0] in p_rows:
                                        row_overlap.append(state)
                                        if self.context=='row':
                                            rel_overlap_tmp.append(state)
                                        elif self.context=='column':
                                            irrel_overlap_tmp.append(state)
                                    if state[1] in p_cols:
                                        col_overlap.append(state)
                                        if self.context=='column':
                                            rel_overlap_tmp.append(state)
                                        elif self.context=='row':
                                            irrel_overlap_tmp.append(state)

                            ## count total number of overlapping states (inc duplicates)
                        #     self.path_future_rel_irrel[t, next_t, p, 0] = len(rel_overlap_tmp)
                        #     self.path_future_rel_irrel[t, next_t, p, 1] = len(irrel_overlap_tmp)
                        # total_row_overlap = len(row_overlap)
                        # total_col_overlap = len(col_overlap)

                        ## count total number of overlapping states (exc duplicates)
                        total_row_overlap = len(set(row_overlap))
                        total_col_overlap = len(set(col_overlap))
                        self.path_future_row_overlaps[t, p] = total_row_overlap
                        self.path_future_col_overlaps[t, p] = total_col_overlap
                        if self.context == 'row':
                            self.path_future_rel_overlaps[t, p] = total_row_overlap
                            self.path_future_irrel_overlaps[t, p] = total_col_overlap
                        elif self.context == 'column':
                            self.path_future_rel_overlaps[t, p] = total_col_overlap
                            self.path_future_irrel_overlaps[t, p] = total_row_overlap

                ## trivially, the final trial has no future overlaps
                self.path_future_overlaps.append([0 for a in range(self.n_afc)]) 
                self.path_future_row_overlaps[-1, :] = np.zeros(self.n_afc)
                self.path_future_col_overlaps[-1, :] = np.zeros(self.n_afc)
                self.path_future_row_and_col_overlaps[-1, :] = np.zeros(self.n_afc)
                self.path_future_rel_overlaps[-1, :] = np.zeros(self.n_afc)
                self.path_future_irrel_overlaps[-1, :] = np.zeros(self.n_afc)

                
                ## for the relevant context, get the ratio between paths of relevant future overlaps, and then irrelevant future overlaps
                relevant_first_overlaps = self.path_future_rel_overlaps[0]
                irrelevant_first_overlaps = self.path_future_irrel_overlaps[0]
                relevant_overlap_ratio = np.max(relevant_first_overlaps) / np.min(relevant_first_overlaps)
                irrelevant_overlap_ratio = np.max(irrelevant_first_overlaps) / np.min(irrelevant_first_overlaps)
                overlap_ratio_tol = 2

                ## must be at least overlap_ratio_tol times as many overlaps in one path than the other
                # if relevant_overlap_ratio >= overlap_ratio_tol:
                #     self.same_overlaps = False
                #     self._trial = 0
                #     init_done = True

                ## or, even more restrictive: the context-aligned path must have more relevant overlaps
                # if (relevant_overlap_ratio >= overlap_ratio_tol) & (relevant_first_overlaps[1]>relevant_first_overlaps[0]):
                #     self.same_overlaps = False
                #     self._trial = 0
                #     init_done = True

                ## or, very restrictive: the context-aligned path must have more relevant overlaps, BUT the other path must have more irrelevant overlaps?
                # if (relevant_overlap_ratio >= overlap_ratio_tol) & (relevant_first_overlaps[1]>relevant_first_overlaps[0]) & (irrelevant_overlap_ratio>=overlap_ratio_tol) & (irrelevant_first_overlaps[1]<irrelevant_first_overlaps[0]):
                #     self.same_overlaps = False
                #     self._trial = 0
                #     init_done = True

                ## as above, but no constraint on ordering - i.e. one of them must have more relevant overlaps, and the other must have more irrelevant overlaps
                if (relevant_overlap_ratio >= overlap_ratio_tol) & (irrelevant_overlap_ratio>=overlap_ratio_tol) & (((relevant_first_overlaps[0]<relevant_first_overlaps[1]) & (irrelevant_first_overlaps[0]>irrelevant_first_overlaps[1])) or ((relevant_first_overlaps[0]>relevant_first_overlaps[1]) & (irrelevant_first_overlaps[0]<irrelevant_first_overlaps[1]))):
                    self.same_overlaps = False
                    self._trial = 0
                    init_done = True
                    self.path_aligned_states, self.path_orthogonal_states, self.path_weights = self.get_alignment(self.path_states)
                    self.get_future_states()


                ## or just skip this if debugging...
                # self.same_overlaps = True
                # init_done = True
                # self._trial = 0
                # self.path_aligned_states, self.path_orthogonal_states, self.path_weights  = self.get_alignment(self.path_states)
                # self.get_future_states()

            t+=1
            if t>500:
                raise ValueError('couldnt initialise env. paths: ', paths_found)

        self.sim = False

    ## get info from current state
    @property
    def trial(self):
        return self._trial
    @property
    def current(self):
        return self.starts[self._trial]
    
    # increment trial
    def increment_trial(self):
        self._trial += 1
    
    ## set the horizon trial in the env
    def set_trunc_trial(self, trunc_trial):
        self.trunc_trial = trunc_trial

    ## create lightweight shallow copy of env
    def sim_clone(self, outcomes):
        sim_env = copy.copy(self)

        # Inject the new underlying sampled MDP dynamics
        sim_env.outcomes = outcomes
        sim_env.sim = True

        sim_env._path_table = None
        sim_env._sample_idx = None

        return sim_env


    ## FUNCTIONS OPTIMISED FOR SIMULATION - PRECOMPUTE AS MUCH AS POSSIBLE
    def sim_clones(self, sample_grids):
        """
        Create one sim env per sampled outcome grid (e.g. posterior samples for MCTS).

        Paths are fixed, so only the outcome grid differs between samples. So for every trial within the
        search horizon (current trial to trunc_trial), the observation and weighted value of each path
        are precomputed here, vectorised across samples. The table is shared by all clones, and each
        clone knows its own sample index, which makes each simulated step() a table lookup.

        Args:
            sample_grids: (S, N, N) array of sampled outcome grids.
        Returns:
            list of S sim envs.
        """
        ### shared table
         ##   path_obs[t][a][s]: list of outcomes along path a on trial t, under sample s
         ##   path_values[t][s]:  list over paths of the weighted path value on trial t, under sample s
        path_obs = [None] * self.n_trials
        path_values = [None] * self.n_trials
        for t in range(self._trial, self.trunc_trial + 1):
            path_obs[t], values_t = [], []
            for a, path in enumerate(self.path_states[t]):
                path = np.asarray(path, dtype=np.int64)
                cell_outcomes = sample_grids[:, path[:, 0], path[:, 1]]       # (S, L)
                path_obs[t].append(cell_outcomes.tolist())
                values_t.append(self._weighted_sum(cell_outcomes, self.path_weights[t][a]))
            path_values[t] = np.stack(values_t, axis=1).tolist()             # (S, n_afc)
        table = (path_obs, path_values)

        sim_envs = []
        for s in range(sample_grids.shape[0]):
            sim_env = self.sim_clone(sample_grids[s])
            sim_env._path_table, sim_env._sample_idx = table, s
            sim_envs.append(sim_env)
        return sim_envs

    def _weighted_sum(self, cell_outcomes, path_weight_idx):
        """
        Weighted value of a path: sum_k outcome_k * sim_weight_map[path_weight_idx[k]].
        cell_outcomes has shape (L,) or (S, L).
        """
        cell_outcomes = np.asarray(cell_outcomes, dtype=np.float64)
        cell_outcomes = cell_outcomes * self.valence_weight(cell_outcomes)
        w = self.sim_weight_map[np.asarray(path_weight_idx)]
        total = cell_outcomes[..., 0] * w[0]
        for k in range(1, len(w)):
            total = total + cell_outcomes[..., k] * w[k]
        return total

    def valence_weight(self, values):
        """Weight for outcome values by valence: positive -> reward_weight, negative -> cost_weight (0 stays 0)."""
        reward_w = getattr(self, 'reward_weight', 1.0)
        cost_w = getattr(self, 'cost_weight', 1.0)
        values = np.asarray(values, dtype=np.float64)
        return np.where(values > 0, reward_w, np.where(values < 0, cost_w, 0.0))

    def weighted_path_values(self, t):
        """Subjective (aligned/orthogonal-weighted) value of each path on trial t, under this env's outcome grid."""
        table = getattr(self, '_path_table', None)
        if table is not None and table[1][t] is not None:
            return table[1][t][self._sample_idx]
        return [float(self._weighted_sum(self.outcomes[tuple(np.asarray(path).T)], self.path_weights[t][a]))
                for a, path in enumerate(self.path_states[t])]

    def path_obs(self, t, action):
        """Observation from taking path `action` on trial t: tuple of the outcomes along the path, in path order."""
        table = getattr(self, '_path_table', None)
        if table is not None and table[0][t] is not None:
            return tuple(table[0][t][action][self._sample_idx])
        path = np.asarray(self.path_states[t][action])
        return tuple(self.outcomes[path[:, 0], path[:, 1]].tolist())

    ## reset the environment
    def reset(self, seed=None):
        super().reset(seed=seed)

        ## initialise trial info
        self.terminated = False
        self.set_trunc_trial(self.n_trials-1)

        ## initialise obs if first trial
        if self._trial == 0:
            self.obs = np.empty((0, 3), dtype=int)
        
        ## hack to deal with old envs...
        if not hasattr(self, 'outcomes'):
            self.outcomes = self.outcomes_by_trial[self._trial]
        if not hasattr(self, 'info'):
            self.info = {}
        if not hasattr(self, 'path_weights'):
            self.path_aligned_states, self.path_orthogonal_states, self.path_weights = self.get_alignment(self.path_states)


    ## sample paths
    def sample_paths(self):
        diff_axes = False
        while not diff_axes:

            ## sample a pair of abstract sequences, ensuring that we don't have straight line seqs
            seq_idxs = np.random.randint(1, len(self.abstract_sequences)-1, size=self.n_afc) 
            sampled_abstract_sequences = [self.abstract_sequences[i] for i in seq_idxs]

            if self.n_afc == 2:
                if len(self.starts)==0:
                    
                    ## for t0, we want two Ls of the same kind, where each arm is the same length 
                    sampled_abstract_sequences = [self.abstract_sequences[len(self.abstract_sequences)//2], self.abstract_sequences[len(self.abstract_sequences)//2]]
                    diff_axes = True
                else:

                    ## one vertically dominant, one horizontally dominant
                    if ((sampled_abstract_sequences[0][0]>sampled_abstract_sequences[0][1]) and (sampled_abstract_sequences[1][0]<sampled_abstract_sequences[1][1])) or ((sampled_abstract_sequences[0][0]<sampled_abstract_sequences[0][1]) and (sampled_abstract_sequences[1][0]>sampled_abstract_sequences[1][1])):
                        diff_axes = True

    
            elif self.n_afc > 2:
                
                ## one long vertical, one long horizontal, one right-angled L (i.e. the middle abstract sequence)
                if len(self.starts)==0:
                    if self.context == 'column':
                        sampled_abstract_sequences = [self.abstract_sequences[0], self.abstract_sequences[-1], self.abstract_sequences[len(self.abstract_sequences)//2]]
                    elif self.context == 'row':
                        sampled_abstract_sequences = [self.abstract_sequences[-1], self.abstract_sequences[0], self.abstract_sequences[len(self.abstract_sequences)//2]]
                    diff_axes = True

                
                ## sample any sequences, as long as at least one is vertically dominant and one is horizontally dominant
                else:
                    one_vertical = False
                    one_horizontal = False
                    for s_a_s in sampled_abstract_sequences:
                        if s_a_s[0] > s_a_s[1]:
                            one_vertical = True
                        elif s_a_s[0] < s_a_s[1]:
                            one_horizontal = True
                    if one_vertical and one_horizontal:
                        diff_axes = True
                    
        
        ## set path criteria
        diff_starts = False
        n_common_within_trial = np.inf
        if len(self.path_states)>0:
            n_common_across_trials = np.inf
        else:
            n_common_across_trials = 0
        max_common_within_trial = 1
        max_common_across_trials = (self.path_len-1)/2
        vals_diff = False


        ### get the concrete sequences
        max_attempts = 1000
        attempt=0
        while (not diff_starts) or (n_common_within_trial > max_common_within_trial) or (n_common_across_trials > max_common_across_trials) or (not vals_diff):
            attempt+=1
            if attempt>max_attempts:
                raise RuntimeError(f"Exceeded maximum attempts ({max_attempts}) while generating paths and start-goal pairs for trial {len(self.starts)}. Failed using sequences {sampled_abstract_sequences}; paths {path_states};\n criteria: diff starts: {diff_starts}, n common within trial: {n_common_within_trial}, n common across trials: {n_common_across_trials}, max common within trial: {max_common_within_trial}, max common across trials: {max_common_across_trials}")
            path_states = []
            path_actions = []
            starts = []
            goals = []
            
            ## if placing in opposite corners, determine which diagonal pairing to use (i.e. top left and bottom right, top right and bottom left, bottom left and top right, bottom right and top left)
            if len(self.starts)==0:
                corner_pairing = np.random.choice([0,1,2,3])

            for s_a_s_i, s_a_s in enumerate(sampled_abstract_sequences):
                in_grid = False
                
                while not in_grid:
                    transformation = np.random.choice(['none', 'x', 'y', 'xy']) ## i.e. reflect along an axis
                    reverse = np.random.choice([True, False]) ## i.e. start and goal are reversed

                    ## optional: force Ls to slot right into the corner?
                    slot = True

                    ## or, if first trial, put them in either top left and bottom right, or top right and bottom left corners
                    if len(self.starts)==0:
                        if corner_pairing == 0:
                            if s_a_s_i==0:
                                start = np.array([0, 0])
                                if slot:
                                    transformation = 'x' 
                            elif s_a_s_i==1:
                                start = np.array([self.N-1, self.N-1])
                                if slot:
                                    transformation = 'y' 
                        elif corner_pairing == 1:
                            if s_a_s_i==0:
                                start = np.array([0, self.N-1])
                                if slot:
                                    transformation = 'xy' 
                            elif s_a_s_i==1:
                                start = np.array([self.N-1, 0])
                                if slot:
                                    transformation = 'none' 
                        elif corner_pairing == 2:
                            if s_a_s_i==0:
                                start = np.array([self.N-1, 0])
                                if slot:
                                    transformation = 'none' 
                            elif s_a_s_i==1:
                                start = np.array([0, self.N-1])
                                if slot:
                                    transformation = 'xy' 
                        elif corner_pairing == 3:
                            if s_a_s_i==0:
                                start = np.array([self.N-1, self.N-1])
                                if slot:
                                    transformation = 'y' 
                            elif s_a_s_i==1:
                                start = np.array([0, 0])
                                if slot:
                                    transformation = 'x' 
                        path, actions = self.generate_concrete_sequence(s_a_s[0], s_a_s[1], start=start, transformation=transformation, reverse=reverse)

                    ## otherwise, random location
                    else:
                        start = np.random.randint(0, self.N-1, size=2)
                        path, actions = self.generate_concrete_sequence(s_a_s[0], s_a_s[1], start=start, transformation=transformation, reverse=reverse)


                    ## if these paths fall outside the grid, push them back in
                    if np.any(path[:,0] > self.N-1):
                        excess = np.max(path[:,0]) - (self.N-1)
                        path[:,0] = path[:,0] - excess
                    if np.any(path[:,0] < 0):
                        excess = np.min(path[:,0])
                        path[:,0] = path[:,0] - excess
                    if np.any(path[:,1] > self.N-1):
                        excess = np.max(path[:,1]) - (self.N-1)
                        path[:,1] = path[:,1] - excess
                    if np.any(path[:,1] < 0):
                        excess = np.min(path[:,1])
                        path[:,1] = path[:,1] - excess
                    start = path[0]

                    ## check to see if all states are in the grid
                    if np.all(path >= 0) and np.all(path < self.N):
                        in_grid = True
            
                path_states.append(path)
                path_actions.append(actions)
                starts.append(path[0])
                goals.append(path[-1])
            
            ## check that the two start and goal locations are different
            n_distinct_starts = len(set([tuple(s) for s in starts]))
            n_distinct_goals = len(set([tuple(g) for g in goals]))
            if (n_distinct_starts == self.n_afc) and (n_distinct_goals == self.n_afc):
                diff_starts = True

            ## check that the start or goal of path A is not a state that appears on the other path
            for i in range(self.n_afc):
                path_A = set(map(tuple, path_states[i]))
                for j in range(self.n_afc):
                    if i != j:
                        path_B = set(map(tuple, path_states[j]))
                        if tuple(starts[i]) in path_B or tuple(goals[i]) in path_B or tuple(starts[j]) in path_A or tuple(goals[j]) in path_A:
                            diff_starts = False
                            break                

            ## check overlap between paths across/within trials
            path_states = [tuple(map(tuple, path)) for path in path_states]
            n_common_within_trial, n_common_across_trials = self.check_overlap(path_states,0)

            
            ## prevent overlaps with t1 on any trial
            if len(self.starts)>0:
                common_with_t1 = 0
                for path_t1 in self.path_states[0]:
                    for path_tn in path_states:
                        common_with_t1 += len(set(path_t1).intersection(path_tn))
                if common_with_t1>0:
                    n_common_across_trials = np.inf ## i.e. force failure unless there are 0 overlaps

            
            ### check that the values of the paths are sufficiently different

            ## absolute difference in value
            t = len(self.starts)
            path_values = [np.sum([self.outcomes[x, y] for x, y in path]) for path in path_states]
            value_tol = self.N/3
            vals_diff = np.abs(max(path_values) - min(path_values)) >= value_tol

        ## final randomisation of order of the two options
        order = np.random.permutation(self.n_afc)
        sampled_abstract_sequences = [sampled_abstract_sequences[i] for i in order]
        path_states = [path_states[i] for i in order]
        path_actions = [path_actions[i] for i in order]
        starts = [starts[i] for i in order]
        goals = [goals[i] for i in order]
        
        return sampled_abstract_sequences, path_actions, path_states, starts, goals
    


    ## count number of overlapping states
    def check_overlap(self, paths, minus=2):

        ## within trial
        n_common_within_trial = 0
        for path1, path2 in combinations(paths, 2):  # Generate all unique pairs of paths
            n_common_within_trial += len(set(path1).intersection(set(path2))) - minus

        ## across trials
        if len(self.path_states)>0:
            common_across_trials = []
            for trial_paths in self.path_states:
                for tp in trial_paths:
                    for cp in paths:
                        common_across_trials.append(len(set(tp).intersection(set(cp)))-minus)
            n_common_across_trials = np.max(common_across_trials)
        else:
            n_common_across_trials = 0
        return n_common_within_trial, n_common_across_trials
        


    ### some more functions for path building

    ## count number of turns in a sequence of moves
    def count_turns(self, moves):
        """Count the number of turns (non-consecutive action changes) in a movement sequence."""
        if isinstance(moves[0], tuple):
            turns = 0
            for i in range(1, len(moves)):
                if moves[i] != moves[i - 1]:  # A turn occurs when the direction changes
                    turns += 1
        elif isinstance(moves[0], int) or isinstance(moves[0], np.int64):

            turns = sum(m1 != m2 and (m1 + m2) % 2 == 1 for m1, m2 in zip(moves[:-1], moves[1:]))
        else:
            raise ValueError("Invalid input type: %s" % type(moves[0]))
        return turns
    
    ## generate abstract and concrete sequences
    def generate_abstract_sequences(self, path_len, max_turns):
        """Generate unique movement sequences based on abstract structure (number of horizontal/vertical moves)."""
        
        abstract_structures = []  # Store unique (num_right, num_up) pairs

        for num_right in range(path_len + 1):
            num_up = path_len - num_right  # Remaining moves must be 'up'
            if num_right > 0 or num_up > 0:
                # Check if at least one valid sequence exists with max_turns constraint
                example_sequence = [(1, 0)] * num_right + [(0, 1)] * num_up
                for perm in permutations(example_sequence):
                    if self.count_turns(perm) <= max_turns:
                        abstract_structures.append((num_right, num_up))
                        break  # Only need one example to confirm it's valid

        return abstract_structures

    def generate_concrete_sequence(self, num_right, num_up, start = np.array([0,0]),transformation='none', reverse=False):
        """Convert an abstract sequence into a concrete state sequence."""
        if transformation == 'none':
            moves = [(1, 0)] * num_right + [(0, 1)] * num_up
        elif transformation == 'x':
            moves = [(-1, 0)] * num_right + [(0, 1)] * num_up
        elif transformation == 'y':
            moves = [(1, 0)] * num_right + [(0, -1)] * num_up
        elif transformation =='xy':
            moves = [(-1, 0)] * num_right + [(0, -1)] * num_up
        else:
            raise ValueError("Invalid transformation")
        
        state = start.copy()
        path = [state.copy()]
        for move in moves:
            state += np.array(move)
            path.append(state.copy())

        ## if reverse, flip the path round
        if reverse:
            path = path[::-1]
            moves = moves[::-1]
            moves = [(-m[0], -m[1]) for m in moves]


        ## convert moves from tuples to integers
        moves = [self.direction_to_action[tuple(m)] for m in moves]
        return np.array(path), moves

    
    ## custom functions for manually editing the env
    def set_sim(self, sim):
        self.sim = sim
    def set_sim_weights(self, aligned_weight, orthogonal_weight, reward_weight=None, cost_weight=None):
        self.sim_weight_map = np.array([aligned_weight, orthogonal_weight])
        if reward_weight is not None:
            self.reward_weight = reward_weight
        if cost_weight is not None:
            self.cost_weight = cost_weight

    def receive_task_params(self, task_params):
        aligned_weight = task_params.get('aligned_weight', None)
        orthogonal_weight = task_params.get('orthogonal_weight', None)
        if aligned_weight is not None and orthogonal_weight is not None:
            self.set_sim_weights(aligned_weight, orthogonal_weight)

        ## valence weights (default 1.0 = unweighted)
        self.reward_weight = task_params.get('reward_weight', 1.0)
        self.cost_weight = task_params.get('cost_weight', 1.0)

    ## receiving predictions from the agent
    def receive_predictions(self, outcomes):
        self.outcomes = outcomes


    ## construct a task-specific sampler for this environment
    def make_sampler(self):
        """Create a GridSampler from this environment's parameters and the given observations."""
        return GridSampler(self)

    
    ## take a whole path using pre-computed path_states
    def step(self, action):
        t = self._trial
        self.trial_obs = self.path_obs(t, action)

        ## in simulation, 'observed' outcomes are subjectively weighted by aligned/orthogonal weights
        if self.sim:
            reward = self.weighted_path_values(t)[action]

        ## actual interaction with the env
        else:
            path = np.asarray(self.path_states[t][action], dtype=np.int64)
            outcomes = np.asarray(self.trial_obs, dtype=np.float64)
            self.obs = np.vstack([self.obs, np.column_stack([path, outcomes])])
            reward = sum(outcomes)

        ## mark as terminated if done final trial
        self.terminated = t >= self.n_trials - 1

        ## mark as truncated if we have reached horizon
        truncated = t >= self.trunc_trial
        
        # Update trial counter
        self.increment_trial()

        return self.trial_obs, reward, self.terminated, truncated, self.info
        
    

    ## get information on which states are orthogonal vs aligned to the context
    def get_alignment(self, path_states):
        """
        Classify states in paths as aligned or orthogonal to the context for all trials, 
        and store them directly as attributes.
        
        For column context: aligned states are those where movement is vertical (row changes, column stays same)
        For row context: aligned states are those where movement is horizontal (column changes, row stays same)
            
        Stores:
            Populates self.path_aligned_states and self.path_orthogonal_states for all trials
        """

        ## init lists
        path_aligned_states = []
        path_orthogonal_states = []
        path_weights = []

        # Process all trials
        n_trials_tmp = len(path_states)
        for trial_idx in range(n_trials_tmp):
            trial_aligned_states = []
            trial_orthogonal_states = []
            trial_weights = []
            n_afc_tmp = len(path_states[trial_idx])
            for choice_idx in range(n_afc_tmp):
                ps = path_states[trial_idx][choice_idx]
                aligned_states = set()
                orthogonal_states = set()

                # Iterate through consecutive state pairs to determine movement direction
                for idx in range(len(ps) - 1):
                    current_state = ps[idx]
                    next_state = ps[idx + 1]

                    if self.context == 'column':
                        # Aligned: vertical movement (column stays constant)
                        if current_state[1] == next_state[1] and current_state[0] != next_state[0]:
                            aligned_states.add(tuple(current_state))
                            aligned_states.add(tuple(next_state))
                        # Orthogonal: horizontal movement (row stays constant)
                        elif current_state[0] == next_state[0] and current_state[1] != next_state[1]:
                            orthogonal_states.add(tuple(current_state))
                            orthogonal_states.add(tuple(next_state))

                    elif self.context == 'row':
                        # Aligned: horizontal movement (row stays constant)
                        if current_state[0] == next_state[0] and current_state[1] != next_state[1]:
                            aligned_states.add(tuple(current_state))
                            aligned_states.add(tuple(next_state))
                        # Orthogonal: vertical movement (column stays constant)
                        elif current_state[1] == next_state[1] and current_state[0] != next_state[0]:
                            orthogonal_states.add(tuple(current_state))
                            orthogonal_states.add(tuple(next_state))

                # corner states should only be counted as aligned
                corner_states = aligned_states.intersection(orthogonal_states)
                orthogonal_states -= corner_states

                # Pre-convert sets to numpy arrays for faster arm_reweighting
                aligned_arr = np.array(list(aligned_states)) if aligned_states else np.empty((0, 2), dtype=int)
                orthogonal_arr = np.array(list(orthogonal_states)) if orthogonal_states else np.empty((0, 2), dtype=int)

                # Build weight category mask: 0=aligned, 1=orthogonal
                n_states = len(ps)
                categories = np.zeros(n_states, dtype=np.int8)
                for idx in range(n_states):
                    state = tuple(ps[idx])
                    if state in aligned_states:
                        categories[idx] = 0
                    elif state in orthogonal_states:
                        categories[idx] = 1
                    else:
                        raise ValueError(f"State {state} in path not classified as aligned or orthogonal. This should not happen.")

                trial_aligned_states.append(aligned_arr)
                trial_orthogonal_states.append(orthogonal_arr)
                trial_weights.append(categories)

            # Store results as attributes
            path_aligned_states.append(trial_aligned_states)
            path_orthogonal_states.append(trial_orthogonal_states)
            path_weights.append(trial_weights)

        ## sometimes, we're only returning aligned and orthogonal states for a single trial, and a single choice, so we can just return the arrays for that trial and choice rather than the whole list of lists
        if n_trials_tmp == 1 and n_afc_tmp == 1:
            return path_aligned_states[0][0], path_orthogonal_states[0][0], path_weights[0][0]

        return path_aligned_states, path_orthogonal_states, path_weights


    ## get grid of upcoming states - i.e. intersections that may potentially be visited on any of the upcoming trials
    def get_future_states(self):
        self.future_states = []
        
        for t in range(self.n_trials):
            # Create an N*N binary array for this trial
            future_grid = np.zeros((self.N, self.N), dtype=int)
            
            # Look at all future trials (t+1 onwards)
            for future_t in range(t + 1, self.n_trials):
                # Look at all paths in the future trial
                for path in self.path_states[future_t]:
                    # Mark each state on this path
                    for state in path:
                        future_grid[state[0], state[1]] = 1
            
            self.future_states.append(future_grid)
        
