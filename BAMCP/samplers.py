from numba import njit
import seaborn as sns
import numpy as np
import random
from math import log, exp, gamma
from functools import lru_cache
from matplotlib import pyplot as plt
from scipy.special import beta, logsumexp, digamma


@njit
def propose(alpha, beta, size=1):
    return np.random.beta(alpha, beta, size=size)


class GridSampler:
    def __init__(self, env):
        self.alpha_row = env.alpha_row
        self.beta_row = env.beta_row
        self.alpha_col = env.alpha_col
        self.beta_col = env.beta_col
        self.N = env.N
        self.success_val = env.success_val
        self.failure_val = env.failure_val
        self.set_obs(env.obs)
        self.env = env


    def set_obs(self, obs):
        self.obs = obs

        ## nothing observed yet - set up empty structures
        if len(self.obs) == 0:
            self.success_counts_rows = np.zeros(self.N, dtype=int)
            self.success_counts_cols = np.zeros(self.N, dtype=int)
            self.failure_counts_rows = np.zeros(self.N, dtype=int)
            self.failure_counts_cols = np.zeros(self.N, dtype=int)
        
        else:
            ## hacky fix: should be no duplicates in obs!
            self.obs = np.array([(int(i), int(j), float(cost)) for (i, j, cost) in self.obs])
            self.obs = np.unique(self.obs, axis=0)

            ## precompute row and column counts directly from obs
            obs_rows = self.obs[:, 0].astype(int)
            obs_cols = self.obs[:, 1].astype(int)
            obs_outcomes = self.obs[:, 2]

            self.success_counts_rows = np.bincount(obs_rows[obs_outcomes == self.success_val], minlength=self.N).astype(int)
            self.failure_counts_rows = np.bincount(obs_rows[obs_outcomes == self.failure_val], minlength=self.N).astype(int)
            self.success_counts_cols = np.bincount(obs_cols[obs_outcomes == self.success_val], minlength=self.N).astype(int)
            self.failure_counts_cols = np.bincount(obs_cols[obs_outcomes == self.failure_val], minlength=self.N).astype(int)

    
    ## sampling row and column probabilities from posterior
    def sample_probs(self, col_context=True, n_samples=1):
        self.col_probs = np.ones((n_samples, self.N)) 
        self.row_probs = np.ones((n_samples, self.N))
        
        if col_context:
            for j in range(self.N):
                success_counts_col = self.success_counts_cols[j]
                failure_counts_col = self.failure_counts_cols[j]
                alpha = self.alpha_col + success_counts_col
                beta = self.beta_col + failure_counts_col
                self.col_probs[:,j] = propose(alpha, beta, size=n_samples)
        else:
            for i in range(self.N):
                success_counts_row = self.success_counts_rows[i]
                failure_counts_row = self.failure_counts_rows[i]
                alpha = self.alpha_row + success_counts_row
                beta = self.beta_row + failure_counts_row
                self.row_probs[:,i] = propose(alpha, beta, size=n_samples)

        return self.row_probs, self.col_probs
    
    ## get posterior mean row and column probabilities
    def mean_probs(self, col_context=True):
        self.col_probs = np.ones(self.N) 
        self.row_probs = np.ones(self.N)
    
        ## parameters are fixed at the mean of the beta distribution, whose parameters are determined by the counts
        if col_context:
            for j in range(self.N):
                success_counts_col = self.success_counts_cols[j]
                failure_counts_col = self.failure_counts_cols[j]
                alpha = self.alpha_col + success_counts_col
                beta = self.beta_col + failure_counts_col
                self.col_probs[j] = alpha / (alpha + beta)
        else:
            for i in range(self.N):
                success_counts_row = self.success_counts_rows[i]
                failure_counts_row = self.failure_counts_rows[i]
                alpha = self.alpha_row + success_counts_row
                beta = self.beta_row + failure_counts_row
                self.row_probs[i] = alpha / (alpha + beta)
        return self.row_probs, self.col_probs
    

    ## update the context posterior based on the observed data and the current context prior
    def update_context_posterior(self, context_prior=0.5):

        ## known context - no need for inference
        if context_prior == 0.0 or context_prior == 1.0:
            return context_prior
        
        # Compute log-likelihood for columns
        log_col_likelihoods = []
        for j in range(self.N):
            success_counts_col = self.success_counts_cols[j]
            failure_counts_col = self.failure_counts_cols[j]
            log_lik_j = np.log(beta(self.alpha_col + success_counts_col, self.beta_col + failure_counts_col)) - np.log(beta(self.alpha_col, self.beta_col))
            log_col_likelihoods.append(log_lik_j)
        log_col_likelihood = np.sum(log_col_likelihoods)

        
        # Compute log-likelihood for rows
        log_row_likelihoods = []
        for i in range(self.N):
            success_counts_row = self.success_counts_rows[i]
            failure_counts_row = self.failure_counts_rows[i]
            log_lik_i = np.log(beta(self.alpha_row + success_counts_row, self.beta_row + failure_counts_row)) - np.log(beta(self.alpha_row, self.beta_row))
            log_row_likelihoods.append(log_lik_i)
        log_row_likelihood = np.sum(log_row_likelihoods)
        
        # Combine with the log priors (where context_prior is the prior for the context being the column world)
        log_prior_col = np.log(context_prior)
        log_prior_row = np.log(1 - context_prior)
        
        # Compute the log joint probabilities:
        log_joint_col = log_col_likelihood + log_prior_col
        log_joint_row = log_row_likelihood + log_prior_row
        
        # Use logsumexp for the denominator:
        log_denominator = logsumexp([log_joint_col, log_joint_row])
        
        # Compute the posterior probability for context being the column world
        posterior_col = np.exp(log_joint_col - log_denominator)
        
        return posterior_col

    
    ## sample MDPs from the posterior
    def sample_mdps(self, n_samples):
        
        ## update context posterior and determine how many samples to draw under each context
        context_indicators = np.random.binomial(1, self.context_prior, size=n_samples).astype(bool)
        n_col_samples = int(np.sum(context_indicators))
        n_row_samples = n_samples - n_col_samples

        ## sample row and column probabilities under each context
        posterior_ps_col, posterior_qs_col = self.sample_probs(col_context=True, n_samples=n_col_samples)
        posterior_ps_row, posterior_qs_row = self.sample_probs(col_context=False, n_samples=n_row_samples)

        ## assemble into (n_samples, N) arrays
        all_ps = np.zeros((n_samples, self.N))
        all_qs = np.zeros((n_samples, self.N))
        all_ps[:n_col_samples, :] = posterior_ps_col
        all_ps[n_col_samples:, :] = posterior_ps_row
        all_qs[:n_col_samples, :] = posterior_qs_col
        all_qs[n_col_samples:, :] = posterior_qs_row

        ## shuffle consistently
        idx = np.random.permutation(n_samples)
        all_ps = all_ps[idx]
        all_qs = all_qs[idx]

        ## compute sampled MDP grids via outer product
        sample_probs = np.einsum('si,sj->sij', all_ps, all_qs)

        ## pin observed cells to their known values
        for i, j, c in self.obs:
            i = int(i)
            j = int(j)
            prob = 1 if c == self.success_val else 0
            sample_probs[:, i, j] = prob
        
        ## fill in with binary values, i.e. p = p(success)
        sample_grids = np.where(
            np.random.rand(*sample_probs.shape) < sample_probs, self.success_val, self.failure_val
        )

        ## clone the environment for each sample grid
        sample_mdps = self.env.sim_clones(sample_grids)

        return sample_mdps



    ## compute the posterior mean MDP grid (no sampling)
    def mean_mdp(self):

        posterior_ps_col, posterior_qs_col = self.mean_probs(col_context=True)
        posterior_ps_row, posterior_qs_row = self.mean_probs(col_context=False)

        posterior_mean_grid = (
            self.context_prior * np.outer(posterior_ps_col, posterior_qs_col)
            + (1 - self.context_prior) * np.outer(posterior_ps_row, posterior_qs_row)
        )

        ## pin observed cells
        for i, j, c in self.obs:
            i = int(i)
            j = int(j)
            prob = 1 if c == self.success_val else 0
            posterior_mean_grid[i, j] = prob

        posterior_mean_mdp = self.env.sim_clone(posterior_mean_grid)

        return posterior_mean_mdp

    ## map p(success) to the expected cell value in task units
    ##   rewards (success=1, failure=0): p;  costs (success=0, failure=-1): p-1;  both (success=1, failure=-1): 2p-1
    def _expected_value(self, p):
        vw = self.env.valence_weight
        return (p * self.success_val * float(vw(self.success_val))
                + (1 - p) * self.failure_val * float(vw(self.failure_val)))

    def posterior_mean_val(self):

        ## get posterior mean grid (of p(success))
        posterior_mean_mdp = self.mean_mdp()

        ## get the expected value of each path under the posterior mean (weighted by arm_weight)
        t = self.env.trial
        path_values = []
        for path_id in range(self.env.n_afc):
            path = posterior_mean_mdp.path_states[t][path_id]
            path_weight_idx = posterior_mean_mdp.path_weights[t][path_id]
            try:
                weighted_values = [self._expected_value(float(posterior_mean_mdp.outcomes[x, y])) * posterior_mean_mdp.sim_weight_map[path_weight_idx[k]] for k, (x, y) in enumerate(path)]
            except:
                weighted_values = [self._expected_value(float(posterior_mean_mdp.outcomes_by_trial[t][x, y])) * posterior_mean_mdp.sim_weight_map[path_weight_idx[k]] for k, (x, y) in enumerate(path)]
            path_values.append(sum(weighted_values))

        posterior_mean_Q = np.array(path_values)
        return posterior_mean_Q

    
    ## sum posterior mean values on the aligned and orthogonal arms of each path
    def posterior_mean_arm_vals(self):

        ## get posterior mean grid
        posterior_mean_mdp = self.mean_mdp()

        ## split each path's posterior mean value by arm (category 0=aligned, 1=orthogonal)
        t = self.env.trial
        arm_vals = np.zeros((self.env.n_afc, 2))
        for path_id in range(self.env.n_afc):
            path = np.array(posterior_mean_mdp.path_states[t][path_id], dtype=int)
            path_weight_idx = posterior_mean_mdp.path_weights[t][path_id]
            state_vals = self._expected_value(posterior_mean_mdp.outcomes[path[:, 0], path[:, 1]].astype(float))
            arm_vals[path_id] = np.bincount(path_weight_idx, weights=state_vals, minlength=2)

        return arm_vals


### MAB sampler
class BanditSampler:
    def __init__(self, env):
        self.alpha = env.alpha
        self.beta = env.beta
        self.n_afc = env.n_afc
        self.success = 1
        self.failure = 0
        self.env = env
        self.set_obs(env.obs)


    ## update counts from obs history
    def set_obs(self, obs):
        self.obs = obs

        ## nothing observed yet - set up empty structures
        if len(self.obs) == 0:
            self.n_successes = np.zeros(self.n_afc, dtype=int)
            self.n_failures = np.zeros(self.n_afc, dtype=int)
        
        else:

            ## precompute number of successes and failures for each arm directly from obs
            obs_actions = self.obs[:, 0].astype(int)
            obs_rewards = self.obs[:, 1].astype(int)

            self.n_successes = np.bincount(obs_actions[obs_rewards == self.success], minlength=self.n_afc).astype(int)
            self.n_failures = np.bincount(obs_actions[obs_rewards == self.failure], minlength=self.n_afc).astype(int)

    ## sample mdps
    def sample_mdps(self, n_samples, context_prior=None):

        ## sample posterior probabilities
        sampled_ps = np.zeros((n_samples, self.n_afc))
        for a in range(self.n_afc):
            alpha = self.alpha + self.n_successes[a]
            beta = self.beta + self.n_failures[a]
            sampled_ps[:,a] = propose(alpha, beta, size=n_samples)

        ## clone environment for each sample
        sample_mdps = [self.env.sim_clone(sampled_ps[s]) for s in range(n_samples)]

        return sample_mdps
    
    ## mean probs
    def mean_probs(self):
        mean_ps = np.zeros(self.n_afc)
        for a in range(self.n_afc):
            alpha = self.alpha + self.n_successes[a]
            beta = self.beta + self.n_failures[a]
            mean_ps[a] = alpha / (alpha + beta)

        return mean_ps
    
    def posterior_mean_val(self):
        mean_ps = self.mean_probs()

        ## expected reward = p(success) * r_dist for each arm
        r_dist = self.env.r_dist
        posterior_mean_Q = np.array([mean_ps[a] * r_dist[a] for a in range(self.env.n_afc)])

        return posterior_mean_Q