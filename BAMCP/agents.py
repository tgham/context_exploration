from abc import ABC, abstractmethod
from enum import Enum
from itertools import product
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from plotter import *
import matplotlib.pyplot as plt
from matplotlib import animation
import scipy
from scipy.spatial.distance import cdist
from scipy.special import softmax
import warnings
import heapq 
from collections import defaultdict
from IPython.display import display, clear_output
from BAMCP.utils import *
from scipy.special import beta, logsumexp, digamma, comb, betaln
from BAMCP.MCTS import *


### base model shared by BAMCP and CE 
class Base(ABC):

    def __init__(self,
                 mcts_class=None, run_fn=None, 
                 temp=1, lapse = 0, horizon=3,
                 exploration_constant=None, discount_factor=None, n_samples=None,
                 **task_params):

        ## behavioural parameters
        self.temp = temp
        self.lapse = lapse

        ## task-specific parameters (passed through to env via receive_task_params)
        self.task_params = task_params

        ## MCTS parameters
        self.horizon = horizon
        self.exploration_constant = exploration_constant
        self.discount_factor = discount_factor
        self.n_samples = n_samples
        self._mcts_class = mcts_class

        ## run function
        self.run_fn = run_fn
    
    
    ### general methods for sampling, choice, fitting etc.

    ## create a sampler object from the environment's current state
    def init_sampler(self, env):
        """Delegate to the environment's task-specific sampler factory."""

        ## pass task-specific parameters to env (not all envs support this)
        if hasattr(env, 'receive_task_params'):
            env.receive_task_params(self.task_params)

        ## make sampler if there is not one, otherwise we just need to update the sampler's observations
        self.sampler = env.make_sampler()

        ## if dealing with context priors, give this to the sampler
        if hasattr(self, 'context_prior'):
            self.sampler.context_prior = self.context_prior

            
    ## agent-specific calculation of Q values based on posterior
    @abstractmethod
    def compute_Q(self, env_copy, tree_reset=True):
        pass

    ## CE Q values: act based on posterior mean
    def compute_CE_Q(self, env_copy):

        ## get task-specific sampler
        self.init_sampler(env_copy)

        ## get posterior mean grid
        CE_Q = self.sampler.posterior_mean_val()
        return CE_Q

    ## choice function
    def softmax(self, Q):
        CPs = (1-self.lapse) * softmax(Q/self.temp) + self.lapse/len(Q)
        # CPs = softmax(Q/self.temp)
        return CPs

    ## run agent — delegates to the injected run function
    def run(self, *args, **kwargs):
        return self.run_fn(self, *args, **kwargs)



## define subclasses
class BAMCP(Base):

    def __init__(self,
                 mcts_class, run_fn,
                 temp=1, lapse=0,
                 horizon=3,
                 exploration_constant=None, discount_factor=None, n_samples=None,
                 **task_params):
        super().__init__(
            mcts_class, run_fn,
            temp, lapse, horizon, exploration_constant, discount_factor, n_samples,
            **task_params)
        self.debug = task_params.get('debug', False)
        
        ## task-specific params
        self.aligned_weight = task_params.get('aligned_weight', 1.0)
        self.orthogonal_weight = task_params.get('orthogonal_weight', 1.0)
        self.reward_weight = task_params.get('reward_weight', 1.0)
        self.cost_weight = task_params.get('cost_weight', 1.0)


    ## initialise MCTS object for tree search
    def init_mcts(self, env, reset=True):

        ## create a new MCTS object
        if reset:
            tree = Tree()
            self.mcts = self._mcts_class(
                env=env,
                tree=tree,
                exploration_constant=self.exploration_constant,
                discount_factor=self.discount_factor,
                horizon=self.horizon,
                debug=self.debug,
            )

        ## or, update the existing object
        else:
            self.mcts.refresh_env(env)


    ## tree search using this agent's internal MCTS object
    def search(self):

        if self.mcts is None:
            raise ValueError("MCTS object has not been initialized")

        ## check root
        assert self.mcts.root_trial == self.mcts.env.trial, 'trial mismatch between env and tree at start of search\n env trial: {} \n tree trial: {}'.format(self.mcts.env.trial, self.mcts.root_trial)

        ## generate new set of root samples
        # if self.mcts.env.trial ==0:
        #     n_samples = int(self.n_samples)
        # else:
        #     n_samples = int(self.n_samples/2)
        # n_samples = int(self.n_samples)

        ## or, receding number of samples based on remaining trials
        n_samples = int(self.n_samples * self.mcts.env.n_trials/(self.mcts.env.n_trials - self.mcts.env.trial))
        self.all_posterior_MDPs = self.sampler.sample_mdps(n_samples)

        ## debugging trackers
        debug = self.mcts.debug
        if debug:
            self.mcts.reset_trackers()

        ## loop through simulations
        for s in range(n_samples):
            
            ## root sampling of new posterior
            self.mcts.env = self.all_posterior_MDPs[s]

            ## selection, expansion, simulation
            action_leaf = self.mcts.traverse_tree()
            self.mcts.rollout(action_leaf)
            
            ##backup
            self.mcts.backup()

            ## update Q tracker
            if debug:
                root_leaves = self.mcts.tree.root.action_leaves.values()
                if all(leaf is not None for leaf in root_leaves):
                    self.mcts.Q_tracker.append([leaf.performance for leaf in root_leaves])

        ## return final Q estimates
        MCTS_estimates = np.full(self.mcts.n_afc, np.nan)
        for action, leaf in self.mcts.tree.root.action_leaves.items():
            MCTS_estimates[action] = leaf.performance

        return MCTS_estimates


    ## get MCTS Q estimates
    def compute_Q(self, env_copy, tree_reset=True):

        ## get task-specific sampler
        self.init_sampler(env_copy)

        ## reset tree (or reuse it)
        self.init_mcts(env=env_copy, reset=tree_reset)
        assert self.mcts.env.trial == self.mcts.root_trial, 'trial mismatch between env and MCTS\n env: {} \n MCTS: {}'.format(env_copy.trial, self.mcts.root_trial)
        assert self.mcts.env.sim == True, 'env not in sim mode'

        ## search
        MCTS_Q = self.search()

        return MCTS_Q
    

    ## update the MCTS tree
    def update_tree(self, env_copy, action):

        ## prune tree (not always successful due to high branching factor, or if participant made no choice in which case reset the tree)
        init_info_state = self.mcts.tree.root.node_id
        trial_obs = env_copy.trial_obs
        t = self.mcts.root_trial
        next_node_id = self.mcts.init_node_id(trial_obs, init_info_state)

        if next_node_id in self.mcts.tree.root.action_leaves[action].children:
            self.mcts.tree.prune(action, next_node_id)
            assert self.mcts.tree.root.trial == t+1, 'trial mismatch after pruning\n env trial: {}, MCTS trial: {}'.format(t, self.mcts.tree.root.trial)
            tree_reset = False
        else:
            tree_reset = True

        ## hacky: unless full horizon, reset the tree, since Q-value estimates are effectively truncated 
        if self.horizon < (env_copy.n_trials-t-1):
            tree_reset = True
    
        return tree_reset
        


## certainty-equivalent agent (no sampling)
class CE(BAMCP):
    def __init__(self,
                 mcts_class, run_fn,
                 temp=1, lapse=0, horizon=None,
                 exploration_constant=None, discount_factor=None, n_samples=None,
                 **task_params):
        super().__init__(mcts_class, run_fn,
                         temp=temp, lapse=lapse, horizon=horizon,
                         exploration_constant=exploration_constant, discount_factor=discount_factor, n_samples=n_samples,
                         **task_params)
        self.aligned_weight = task_params.get('aligned_weight', 1.0)
        self.orthogonal_weight = task_params.get('orthogonal_weight', 1.0)
        self.reward_weight = task_params.get('reward_weight', 1.0)
        self.cost_weight = task_params.get('cost_weight', 1.0)


    ## act based on posterior mean grid
    def compute_Q(self, env_copy, tree_reset=None):
        CE_Q = self.compute_CE_Q(env_copy)
        return CE_Q


    ## (trivially need to do this)
    def update_tree(self, env_copy, action):
        return True
    