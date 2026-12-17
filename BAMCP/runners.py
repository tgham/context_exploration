import copy
import itertools
import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm.auto import tqdm
from scipy.optimize import brentq, bisect


## useful function for getting trial info that's relevant for behavioural analysis
def extract_grid_info(agent, env_copy, city, day, t):
    """Extract useful behavioural measures when yoking to human choices."""
    paths = env_copy.path_states[t].copy()
    obs_list = [tuple(obs[:2]) for obs in env_copy.obs.tolist()]
    obs_list = list(set(obs_list)) # no repeated obs!
    for i, path in enumerate(paths):
        
        try:

            ## get the number of states that overlap with the paths
            overlap = set(path).intersection(set(obs_list))
            path_past_overlap = len(overlap)

            ## get the number of failures and successes that comprise these overlapping states
            try:
                actual_failures = sum(env_copy.outcomes[obs[0], obs[1]] == env_copy.failure_val for obs in overlap)
                actual_successes = sum(env_copy.outcomes[obs[0], obs[1]] == env_copy.success_val for obs in overlap)
            except:
                actual_failures = sum(env_copy.outcomes_by_trial[t][obs[0], obs[1]] == env_copy.failure_val for obs in overlap)
                actual_successes = sum(env_copy.outcomes_by_trial[t][obs[0], obs[1]] == env_copy.success_val for obs in overlap)
            agent.path_future_overlaps[city, day, t, i] = env_copy.path_future_overlaps[t][i]
            agent.path_past_overlaps[city, day, t, i] = path_past_overlap
            agent.actual_failures[city, day, t, i] = actual_failures
            agent.actual_successes[city, day, t, i] = actual_successes
            agent.actual_net_successes[city, day, t, i] = actual_successes - actual_failures

        ## sometimes need to convert each np array to list of tuples...
        except:
            path = set(map(tuple, path))
            overlap = set(path).intersection(set(obs_list))
            path_past_overlap = len(overlap)
            try:
                actual_failures = sum(env_copy.outcomes[obs[0], obs[1]] == env_copy.failure_val for obs in overlap)
                actual_successes = sum(env_copy.outcomes[obs[0], obs[1]] == env_copy.success_val for obs in overlap)
            except:
                actual_failures = sum(env_copy.outcomes_by_trial[t][int(obs[0]), int(obs[1])] == env_copy.failure_val for obs in overlap)
                actual_successes = sum(env_copy.outcomes_by_trial[t][int(obs[0]), int(obs[1])] == env_copy.success_val for obs in overlap)
            agent.path_future_overlaps[city, day, t, i] = env_copy.path_future_overlaps[t][i]
            agent.path_past_overlaps[city, day, t, i] = path_past_overlap
            agent.actual_failures[city, day, t, i] = actual_failures
            agent.actual_successes[city, day, t, i] = actual_successes
            agent.actual_net_successes[city, day, t, i] = actual_successes - actual_failures
        assert agent.path_past_overlaps[city, day, t, i] == agent.actual_failures[city, day, t, i] + agent.actual_successes[city, day, t, i], 'path {} past overlap does not match observed failures and successes\n path past overlap: {}, path observed failures: {}, path observed successes: {}'.format(i+1, agent.path_past_overlaps[city, day, t, i], agent.actual_failures[city, day, t, i], agent.actual_successes[city, day, t, i])


        ## get aligned vs orthogonal states
        path_states = env_copy.path_states[t][i]
        aligned_states, orthogonal_states = env_copy.path_aligned_states[t][i], env_copy.path_orthogonal_states[t][i]
        agent.aligned_arm_len[city, day, t, i] = len(aligned_states)
        agent.orthogonal_arm_len[city, day, t, i] = len(orthogonal_states)

        ## get info on outcomes on rows and columns
        observed_failure_states = {tuple(obs) for obs in obs_list if env_copy.outcomes[int(obs[0]), int(obs[1])] == env_copy.failure_val}
        observed_success_states = {tuple(obs) for obs in obs_list if env_copy.outcomes[int(obs[0]), int(obs[1])] == env_copy.success_val}


        ### actual successes and failures
        agent.aligned_arm_actual_failures[city, day, t, i] = sum(
            1 for state in aligned_states
            if (tuple(state) in observed_failure_states)
        )
        agent.aligned_arm_actual_successes[city, day, t, i] = sum(
            1 for state in aligned_states
            if (tuple(state) in observed_success_states)
        )
        agent.orthogonal_arm_actual_failures[city, day, t, i] = sum(
            1 for state in orthogonal_states
            if (tuple(state) in observed_failure_states)
        )
        agent.orthogonal_arm_actual_successes[city, day, t, i] = sum(
            1 for state in orthogonal_states
            if (tuple(state) in observed_success_states)
        )
        agent.aligned_arm_actual_net_successes[city, day, t, i] = agent.aligned_arm_actual_successes[city, day, t, i] - agent.aligned_arm_actual_failures[city, day, t, i]
        agent.orthogonal_arm_actual_net_successes[city, day, t, i] = agent.orthogonal_arm_actual_successes[city, day, t, i] - agent.orthogonal_arm_actual_failures[city, day, t, i]

        ## axis overlaps with future states
        agent.path_future_rel_overlaps[city, day, t, i] = env_copy.path_future_rel_overlaps[t][i]
        agent.path_future_irrel_overlaps[city, day, t, i] = env_copy.path_future_irrel_overlaps[t][i]
    
    ## misc
    agent.day_values[city, day, t] = np.nansum(agent.trial_values[city, day, :t+1])
    agent.path_len[city, day, t] = len(env_copy.path_states[t][0])


## run an agent on the grid task
def run_grid(agent, hyperparams, agent_name='CE', df_trials=None, envs=None, yoked=False, progress=False):

    ## init expt info
    try:
        n_trials = int(df_trials['trial'].max())
        n_days = int(df_trials['day'].max() )
        n_cities = int(df_trials['city'].max())
        N = envs['city_1_grid_1_env_object'][0].N
        n_afc = df_trials['path_chosen'].nunique()
    except:
        n_trials = hyperparams['n_trials']
        n_days = hyperparams['n_days']
        n_cities = hyperparams['n_cities']
        N = hyperparams['N']
        n_afc = hyperparams['n_afc']

    ## determine policy - i.e. greedy vs softmax
    if hyperparams is None:
        hyperparams = {}
    if 'greedy' in hyperparams:
        agent.greedy = hyperparams['greedy']
    else:
        agent.greedy = True
        # agent.greedy = False

    ## initialise model's internal variables
    agent.n_afc = n_afc
    agent.p_choice = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.p_correct = np.zeros((n_cities, n_days, n_trials))
    agent.p_chose_orthogonal = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_idx = np.zeros((n_cities, n_days, n_trials)) + np.nan
    agent.chose_orthogonal = np.zeros((n_cities, n_days, n_trials)) + np.nan
    agent.p_chose_more_future_rel_overlap = np.zeros((n_cities, n_days, n_trials))
    agent.Q_vals = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.actions = np.zeros((n_cities, n_days, n_trials))
    agent.objective = np.zeros((n_cities, n_days, n_trials))
    agent.CE_actions = np.zeros((n_cities, n_days, n_trials)) + np.nan
    agent.CE_p_choice = np.zeros((n_cities, n_days, n_trials, agent.n_afc)) + np.nan
    agent.CE_p_correct = np.zeros((n_cities, n_days, n_trials)) + np.nan
    agent.CE_Q_vals = np.zeros((n_cities, n_days, n_trials, agent.n_afc)) + np.nan
    agent.context_priors = np.zeros((n_cities, n_days, n_trials))
    agent.context_posteriors = np.zeros((n_cities, n_days, n_trials))
    agent.leaf_visits = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.trial_values = np.zeros((n_cities, n_days, n_trials))
    agent.true_context = []

    ## for extracting some useful trial data...
    agent.path_future_overlaps = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.path_future_rel_overlaps = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.path_future_irrel_overlaps = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.path_past_overlaps = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.path_len = np.zeros((n_cities, n_days, n_trials))
    agent.day_values = np.zeros((n_cities, n_days, n_trials))
    agent.distr_diff = np.zeros((n_cities, n_days, n_trials))

    ## observations on the context-aligned and orthogonal arm of each path
    agent.actual_failures = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.actual_successes = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.actual_net_successes = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.aligned_arm_actual_failures = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.aligned_arm_actual_successes = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.aligned_arm_actual_net_successes = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.orthogonal_arm_actual_failures = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.orthogonal_arm_actual_successes = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.orthogonal_arm_actual_net_successes = np.zeros((n_cities, n_days, n_trials, agent.n_afc))


    ## posterior mean (CE) value on the aligned and orthogonal arm of each path
    agent.aligned_arm_CE_vals = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.orthogonal_arm_CE_vals = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.CE_vals = np.zeros((n_cities, n_days, n_trials, agent.n_afc))

    agent.aligned_arm_len = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.orthogonal_arm_len = np.zeros((n_cities, n_days, n_trials, agent.n_afc))
    agent.aligned_path_aligned_arm_len = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_path_orthogonal_arm_len = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_aligned_arm_len = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_orthogonal_arm_len = np.zeros((n_cities, n_days, n_trials))

    agent.aligned_path_actual_failures = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_path_actual_successes = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_path_actual_net_successes = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_actual_failures = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_actual_successes = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_actual_net_successes = np.zeros((n_cities, n_days, n_trials))

    agent.aligned_path_aligned_arm_actual_failures = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_path_aligned_arm_actual_successes = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_path_aligned_arm_actual_net_successes = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_path_orthogonal_arm_actual_failures = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_path_orthogonal_arm_actual_successes = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_path_orthogonal_arm_actual_net_successes = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_aligned_arm_actual_failures = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_aligned_arm_actual_successes = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_aligned_arm_actual_net_successes = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_orthogonal_arm_actual_failures = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_orthogonal_arm_actual_successes = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_orthogonal_arm_actual_net_successes = np.zeros((n_cities, n_days, n_trials))
    
    agent.aligned_path_aligned_arm_CE_vals = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_path_orthogonal_arm_CE_vals = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_aligned_arm_CE_vals = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_orthogonal_arm_CE_vals = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_path_CE_vals = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_path_arm_CE_vals = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_CE_vals = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_arm_CE_vals = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_arm_len_diff = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_arm_len_diff = np.zeros((n_cities, n_days, n_trials))
    agent.actual_failures_diff = np.zeros((n_cities, n_days, n_trials))
    agent.actual_successes_diff = np.zeros((n_cities, n_days, n_trials))
    agent.actual_net_successes_diff = np.zeros((n_cities, n_days, n_trials))
    
    agent.aligned_arm_actual_failures_diff = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_arm_actual_successes_diff = np.zeros((n_cities, n_days, n_trials))
    agent.aligned_arm_actual_net_successes_diff = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_arm_actual_failures_diff = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_arm_actual_successes_diff = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_arm_actual_net_successes_diff = np.zeros((n_cities, n_days, n_trials))

    agent.aligned_arm_CE_vals_diff = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_arm_CE_vals_diff = np.zeros((n_cities, n_days, n_trials))
    agent.path_CE_vals_diff = np.zeros((n_cities, n_days, n_trials))
    
    agent.aligned_path_future_rel_overlap = np.zeros((n_cities, n_days, n_trials))
    agent.orthogonal_path_future_rel_overlap = np.zeros((n_cities, n_days, n_trials))
    agent.future_rel_overlap_diff = np.zeros((n_cities, n_days, n_trials))

    ## define whether or not we're extracting expt info based on yoked
    if yoked:
        extract_fn = extract_grid_info
    else:
        extract_fn = lambda agent, env_copy, city, day, t: None # i.e. if not, then we can save time
    

    if progress:
        pbar = tqdm(total=n_cities*n_days*n_trials, desc='Running {} agent'.format(agent_name), leave=False)

    ## loop through cities
    for city in range(n_cities):

        ## expts 1-2 - unknown row vs column context
        start_of_day_context_prior = 0.5

        ## loop through days
        for day in range(n_days):

            ## get the environment for this day
            if envs:
                env = envs['city_{}_grid_{}_env_object'.format(city+1, day+1)][0]

                ## need to do some fixes for old envs
                if env.expt == '2AFC':
                    env.expt = 'AFC'

                ## likewise, some envs are outdated and need to be given sim_weight_map
                if not hasattr(env, 'sim_weight_map'):
                    env.set_sim_weights(agent.aligned_weight, agent.orthogonal_weight, agent.reward_weight, agent.cost_weight)

                ## get context alignment of states
                env.path_aligned_states, env.path_orthogonal_states, env.path_weights = env.get_alignment(env.path_states)

            env_copy = copy.deepcopy(env)
            assert not hasattr(env_copy, 'obs'), 'env_copy.obs should not exist before the first trial: {}'.format(len(env_copy.obs),', city:', city+1, 'day:', day+1)

            ## expt 3 - context is known
            if env_copy.context == 'column':
                start_of_day_context_prior = 1.0
            elif env_copy.context == 'row':
                start_of_day_context_prior = 0.0

            ## context prior resets
            agent.context_prior = start_of_day_context_prior

            ## FIX FOR OLD ENVS: rename some attributes (episode --> trial, etc.)
            if hasattr(env_copy, 'n_episodes'):
                env_copy.n_trials = env_copy.n_episodes

            ## initialise planner
            agent.mcts = None
            tree_reset = True

            ## loop through trials within day
            for t in range(n_trials):

                ## reset env/trial
                env_copy.reset()
                env_copy.set_sim(True)

                ### extract useful behavioural measures
                extract_fn(agent, env_copy, city, day, t)

                ## agent-specific path selection
                Q_vals = agent.compute_Q(env_copy, tree_reset)
                action_probs = agent.softmax(Q_vals)

                ## action selection
                assert not np.isnan(np.nansum(Q_vals)), 'no Q estimates": {}'.format(Q_vals)
                if agent.greedy:
                    max_Q = np.nanmax(Q_vals)
                    action = np.argmax(Q_vals)

                else:
                    action = np.random.choice(len(Q_vals), p=action_probs)

                ## optionally force the first choice to the agent's preferred ('optimal', argmax Q)
                ## or least-preferred ('suboptimal', argmin Q) path. p_choice/Q_vals still record the agent's own
                ## preferences; only the realised action (and hence later beliefs) is overridden
                force_first_choice = getattr(agent, 'force_first_choice', None)
                if force_first_choice is not None and t == 0 and not yoked:
                    ## rank paths by Q, breaking ties at random so optimal and suboptimal always differ
                    Q_order = np.lexsort((np.random.rand(len(Q_vals)), Q_vals))
                    if force_first_choice == 'optimal':
                        action = int(Q_order[-1])
                    elif force_first_choice == 'suboptimal':
                        action = int(Q_order[0])
                    else:
                        raise ValueError("force_first_choice must be None, 'optimal' or 'suboptimal', got {}".format(force_first_choice))

                agent.actions[city, day, t] = action
                agent.Q_vals[city, day, t] = Q_vals
                agent.p_choice[city, day, t] = action_probs
                correct_path = np.argmax(env_copy.path_actual_values[t])
                agent.p_correct[city, day, t] = agent.p_choice[city, day, t][correct_path]
                if env_copy.objective == 'costs':
                    agent.objective[city, day, t] = -1
                elif env_copy.objective == 'rewards':
                    agent.objective[city, day, t] = 1

                ## let's also calculate the CE choice under the current agent's knowledge
                CE_Q_vals = agent.compute_CE_Q(env_copy)
                CE_action = np.argmax(CE_Q_vals)
                CE_action_probs = agent.softmax(CE_Q_vals)
                agent.CE_Q_vals[city, day, t] = CE_Q_vals
                agent.CE_actions[city, day, t] = CE_action
                agent.CE_p_choice[city, day, t] = CE_action_probs
                agent.CE_p_correct[city, day, t] = agent.CE_p_choice[city, day, t][correct_path]

                ## split the CE value of each path into its aligned and orthogonal arms
                CE_arm_vals = agent.sampler.posterior_mean_arm_vals()
                agent.aligned_arm_CE_vals[city, day, t] = CE_arm_vals[:, 0]
                agent.orthogonal_arm_CE_vals[city, day, t] = CE_arm_vals[:, 1]

                ## sum the CE vals of the arms to get the CE value of each path
                agent.CE_vals[city, day, t] = CE_arm_vals @ env_copy.sim_weight_map
                assert np.allclose(CE_arm_vals @ env_copy.sim_weight_map, CE_Q_vals), 'arm-wise CE values do not sum to CE Q values\n arm vals: {}, CE Q: {}'.format(CE_arm_vals, CE_Q_vals)

                ## get info on orthogonal/overlap of paths
                more_future_rel_overlap = np.argmax(env_copy.path_future_rel_overlaps[t])
                less_future_rel_overlap = np.argmin(env_copy.path_future_rel_overlaps[t])
                agent.p_chose_more_future_rel_overlap[city, day, t] = agent.p_choice[city, day, t][more_future_rel_overlap]
                if env_copy.context == 'row':
                    if env_copy.dominant_axis_A[t] == 'horizontal':
                        aligned_path = 0
                        orthogonal_path = 1
                    elif env_copy.dominant_axis_A[t] == 'vertical':
                        aligned_path = 1
                        orthogonal_path = 0
                    elif env_copy.dominant_axis_A[t] == 'L-shaped':
                        
                        ## define as nan
                        # aligned_path = np.nan
                        # orthogonal_path = np.nan

                        ## or, we can define orthogonal path as that with more future rel overlap
                        aligned_path = less_future_rel_overlap
                        orthogonal_path = more_future_rel_overlap
                        
                elif env_copy.context == 'column':
                    if env_copy.dominant_axis_A[t] == 'vertical':
                        aligned_path = 0
                        orthogonal_path = 1
                    elif env_copy.dominant_axis_A[t] == 'horizontal':
                        aligned_path = 1
                        orthogonal_path = 0
                    elif env_copy.dominant_axis_A[t] == 'L-shaped':
                        
                        ## define as nan
                        # aligned_path = np.nan
                        # orthogonal_path = np.nan

                        ## or, we can define orthogonal path as that with more future rel overlap
                        aligned_path = less_future_rel_overlap
                        orthogonal_path = more_future_rel_overlap
                        
                if not np.isnan(orthogonal_path):
                    agent.p_chose_orthogonal[city, day, t] = agent.p_choice[city, day, t][orthogonal_path]
                    agent.orthogonal_path_idx[city, day, t] = orthogonal_path

                    ## also save arm lengths etc.
                    agent.aligned_path_aligned_arm_len[city,day,t] = agent.aligned_arm_len[city, day, t, aligned_path]
                    agent.aligned_path_orthogonal_arm_len[city,day,t] = agent.orthogonal_arm_len[city, day, t, aligned_path]
                    agent.orthogonal_path_aligned_arm_len[city,day,t] = agent.aligned_arm_len[city, day, t, orthogonal_path]
                    agent.orthogonal_path_orthogonal_arm_len[city,day,t] = agent.orthogonal_arm_len[city, day, t, orthogonal_path]

                    ## per-path actual successes and failures
                    agent.aligned_path_actual_failures[city,day,t] = agent.actual_failures[city, day, t, aligned_path]
                    agent.aligned_path_actual_successes[city,day,t]  = agent.actual_successes[city, day, t, aligned_path]
                    agent.aligned_path_actual_net_successes[city,day,t] = agent.actual_net_successes[city, day, t, aligned_path]
                    agent.orthogonal_path_actual_failures[city,day,t] = agent.actual_failures[city, day, t, orthogonal_path]
                    agent.orthogonal_path_actual_successes[city,day,t]  = agent.actual_successes[city, day, t, orthogonal_path]
                    agent.orthogonal_path_actual_net_successes[city,day,t] = agent.actual_net_successes[city, day, t, orthogonal_path]
                    agent.aligned_path_aligned_arm_actual_failures[city,day,t] = agent.aligned_arm_actual_failures[city, day, t, aligned_path]
                    agent.aligned_path_aligned_arm_actual_successes[city,day,t]  = agent.aligned_arm_actual_successes[city, day, t, aligned_path]
                    agent.aligned_path_aligned_arm_actual_net_successes[city,day,t]  = agent.aligned_arm_actual_net_successes[city, day, t, aligned_path]
                    agent.aligned_path_orthogonal_arm_actual_failures[city,day,t] = agent.orthogonal_arm_actual_failures[city, day, t, aligned_path]
                    agent.aligned_path_orthogonal_arm_actual_successes[city,day,t]  = agent.orthogonal_arm_actual_successes[city, day, t, aligned_path]
                    agent.aligned_path_orthogonal_arm_actual_net_successes[city,day,t]  = agent.orthogonal_arm_actual_net_successes[city, day, t, aligned_path]
                    agent.orthogonal_path_aligned_arm_actual_failures[city,day,t] = agent.aligned_arm_actual_failures[city, day, t, orthogonal_path]
                    agent.orthogonal_path_aligned_arm_actual_successes[city,day,t]  = agent.aligned_arm_actual_successes[city, day, t, orthogonal_path]
                    agent.orthogonal_path_aligned_arm_actual_net_successes[city,day,t]  = agent.aligned_arm_actual_net_successes[city, day, t, orthogonal_path]
                    agent.orthogonal_path_orthogonal_arm_actual_failures[city,day,t] = agent.orthogonal_arm_actual_failures[city, day, t, orthogonal_path]
                    agent.orthogonal_path_orthogonal_arm_actual_successes[city,day,t]  = agent.orthogonal_arm_actual_successes[city, day, t, orthogonal_path]
                    agent.orthogonal_path_orthogonal_arm_actual_net_successes[city,day,t]  = agent.orthogonal_arm_actual_net_successes[city, day, t, orthogonal_path]


                    ## per-path CE values on aligned/orthogonal arm of aligned/orthogonal path
                    agent.aligned_path_aligned_arm_CE_vals[city,day,t] = agent.aligned_arm_CE_vals[city, day, t, aligned_path]
                    agent.aligned_path_orthogonal_arm_CE_vals[city,day,t] = agent.orthogonal_arm_CE_vals[city, day, t, aligned_path]
                    agent.orthogonal_path_aligned_arm_CE_vals[city,day,t] = agent.aligned_arm_CE_vals[city, day, t, orthogonal_path]
                    agent.orthogonal_path_orthogonal_arm_CE_vals[city,day,t] = agent.orthogonal_arm_CE_vals[city, day, t, orthogonal_path]

                    ## and whole path CE values
                    agent.aligned_path_CE_vals[city,day,t] = agent.CE_vals[city, day, t][aligned_path]
                    agent.orthogonal_path_CE_vals[city,day,t] = agent.CE_vals[city, day, t][orthogonal_path]

                    ## diffs (orthogonal - aligned)
                    agent.aligned_arm_len_diff[city,day,t] = (
                        agent.orthogonal_path_aligned_arm_len[city,day,t]
                        - agent.aligned_path_aligned_arm_len[city,day,t]
                    )
                    agent.orthogonal_arm_len_diff[city,day,t] = (
                        agent.orthogonal_path_orthogonal_arm_len[city,day,t]
                        - agent.aligned_path_orthogonal_arm_len[city,day,t]
                    )
                    agent.actual_failures_diff[city,day,t] = (
                        agent.orthogonal_path_actual_failures[city, day, t]
                        - agent.aligned_path_actual_failures[city, day, t]
                    )
                    agent.actual_successes_diff[city,day,t] = (
                        agent.orthogonal_path_actual_successes[city, day, t]
                        - agent.aligned_path_actual_successes[city, day, t]
                    )
                    agent.actual_net_successes_diff[city,day,t] = (
                        agent.orthogonal_path_actual_net_successes[city, day, t]
                        - agent.aligned_path_actual_net_successes[city, day, t]
                    )
                    
                    agent.aligned_arm_actual_failures_diff[city,day,t] = (
                        agent.orthogonal_path_aligned_arm_actual_failures[city,day,t]
                        - agent.aligned_path_aligned_arm_actual_failures[city,day,t]
                    )
                    agent.aligned_arm_actual_successes_diff[city,day,t] = (
                        agent.orthogonal_path_aligned_arm_actual_successes[city,day,t]
                        - agent.aligned_path_aligned_arm_actual_successes[city,day,t]
                    )
                    agent.aligned_arm_actual_net_successes_diff[city,day,t] = (
                        agent.orthogonal_path_aligned_arm_actual_net_successes[city,day,t]
                        - agent.aligned_path_aligned_arm_actual_net_successes[city,day,t]
                    )
                    agent.orthogonal_arm_actual_failures_diff[city,day,t] = (
                        agent.orthogonal_path_orthogonal_arm_actual_failures[city,day,t]
                        - agent.aligned_path_orthogonal_arm_actual_failures[city,day,t]
                    )
                    agent.orthogonal_arm_actual_successes_diff[city,day,t] = (
                        agent.orthogonal_path_orthogonal_arm_actual_successes[city,day,t]
                        - agent.aligned_path_orthogonal_arm_actual_successes[city,day,t]
                    )
                    agent.orthogonal_arm_actual_net_successes_diff[city,day,t] = (
                        agent.orthogonal_path_orthogonal_arm_actual_net_successes[city,day,t]
                        - agent.aligned_path_orthogonal_arm_actual_net_successes[city,day,t]
                    )

                    agent.aligned_arm_CE_vals_diff[city,day,t] = (
                        agent.orthogonal_path_aligned_arm_CE_vals[city,day,t]
                        - agent.aligned_path_aligned_arm_CE_vals[city,day,t]
                    )
                    agent.orthogonal_arm_CE_vals_diff[city,day,t] = (
                        agent.orthogonal_path_orthogonal_arm_CE_vals[city,day,t]
                        - agent.aligned_path_orthogonal_arm_CE_vals[city,day,t]
                    )
                    agent.path_CE_vals_diff[city,day,t] = (
                        agent.orthogonal_path_CE_vals[city,day,t]
                        - agent.aligned_path_CE_vals[city,day,t]
                    )

                    ## also save future rel overlaps of each path
                    agent.aligned_path_future_rel_overlap[city, day, t] = agent.path_future_rel_overlaps[city, day, t, aligned_path]
                    agent.orthogonal_path_future_rel_overlap[city, day, t] = agent.path_future_rel_overlaps[city, day, t, orthogonal_path]
                    agent.future_rel_overlap_diff[city, day, t] = agent.orthogonal_path_future_rel_overlap[city, day, t] - agent.aligned_path_future_rel_overlap[city, day, t]

                else:
                    agent.p_chose_orthogonal[city, day, t] = np.nan
                    agent.aligned_path_aligned_arm_len[city,day,t] = np.nan
                    agent.aligned_path_orthogonal_arm_len[city,day,t] = np.nan
                    agent.orthogonal_path_aligned_arm_len[city,day,t] = np.nan
                    agent.orthogonal_path_orthogonal_arm_len[city,day,t] = np.nan
                    agent.aligned_path_actual_failures[city,day,t] = np.nan
                    agent.aligned_path_actual_successes[city,day,t] = np.nan
                    agent.aligned_path_actual_net_successes[city,day,t] = np.nan
                    agent.orthogonal_path_actual_failures[city,day,t] = np.nan
                    agent.orthogonal_path_actual_successes[city,day,t] = np.nan
                    agent.orthogonal_path_actual_net_successes[city,day,t] = np.nan
                    agent.aligned_path_aligned_arm_actual_failures[city,day,t] = np.nan
                    agent.aligned_path_aligned_arm_actual_successes[city,day,t] = np.nan
                    agent.aligned_path_aligned_arm_actual_net_successes[city,day,t] = np.nan
                    agent.aligned_path_orthogonal_arm_actual_failures[city,day,t] = np.nan
                    agent.aligned_path_orthogonal_arm_actual_successes[city,day,t] = np.nan
                    agent.aligned_path_orthogonal_arm_actual_net_successes[city,day,t] = np.nan
                    agent.orthogonal_path_aligned_arm_actual_failures[city,day,t] = np.nan
                    agent.orthogonal_path_aligned_arm_actual_successes[city,day,t] = np.nan
                    agent.orthogonal_path_aligned_arm_actual_net_successes[city,day,t] = np.nan
                    agent.orthogonal_path_orthogonal_arm_actual_failures[city,day,t] = np.nan
                    agent.orthogonal_path_orthogonal_arm_actual_successes[city,day,t] = np.nan
                    agent.orthogonal_path_orthogonal_arm_actual_net_successes[city,day,t] = np.nan  
                    agent.aligned_arm_len_diff[city,day,t] = np.nan
                    agent.orthogonal_arm_len_diff[city,day,t] = np.nan
                    agent.actual_failures_diff[city,day,t] = np.nan
                    agent.actual_successes_diff[city,day,t] = np.nan
                    agent.actual_net_successes_diff[city,day,t] = np.nan
                    agent.aligned_arm_actual_failures_diff[city,day,t] = np.nan
                    agent.aligned_arm_actual_successes_diff[city,day,t] = np.nan
                    agent.aligned_arm_actual_net_successes_diff[city,day,t] = np.nan
                    agent.orthogonal_arm_actual_failures_diff[city,day,t] = np.nan
                    agent.orthogonal_arm_actual_successes_diff[city,day,t] = np.nan
                    agent.orthogonal_arm_actual_net_successes_diff[city,day,t] = np.nan
                    agent.aligned_path_aligned_arm_CE_vals[city,day,t] = np.nan
                    agent.aligned_path_orthogonal_arm_CE_vals[city,day,t] = np.nan
                    agent.orthogonal_path_aligned_arm_CE_vals[city,day,t] = np.nan
                    agent.orthogonal_path_orthogonal_arm_CE_vals[city,day,t] = np.nan
                    agent.aligned_path_CE_vals[city,day,t] = np.nan
                    agent.orthogonal_path_CE_vals[city,day,t] = np.nan
                    agent.aligned_arm_CE_vals_diff[city,day,t] = np.nan
                    agent.orthogonal_arm_CE_vals_diff[city,day,t] = np.nan
                    agent.path_CE_vals_diff[city,day,t] = np.nan


                ### take ppt's action if we are extracting behavioural measures by yoking to ppt's choices
                missed=False
                if yoked:

                    ## first check if the participant has made a choice
                    try:
                        missed = pd.isna(df_trials.loc[(df_trials['city'] == city+1) & (df_trials['day'] == day+1) & (df_trials['trial'] == t+1), 'path_chosen'].values[0])
                    except:
                        missed = True

                    ## if the participant has made a choice, then we use their action (rather than the model's)
                    if not missed:
                        action = df_trials.loc[(df_trials['city'] == city+1) & (df_trials['day'] == day+1) & (df_trials['trial'] == t+1), 'path_chosen'].values[0]=='b'
                        assert np.isclose(df_trials.loc[(df_trials['city'] == city+1) & (df_trials['day'] == day+1) & (df_trials['trial'] == t+1), 'path_A_expected_value'].values[0], env_copy.path_expected_values[t][0], rtol=1e-5), 'expected value does not match ppt data\n env: {}, ppt: {}'.format(env_copy.path_expected_values[t][0], df_trials.loc[(df_trials['city'] == city+1) & (df_trials['day'] == day+1) & (df_trials['trial'] == t+1), 'path_A_expected_value'].values[0])

                    else:
                        agent.p_choice[city, day, t] = np.nan
                        agent.p_correct[city, day, t] = np.nan
                        if env_copy.objective == 'costs':
                            agent.objective[city, day, t] = -1
                        elif env_copy.objective == 'rewards':
                            agent.objective[city, day, t] = 1
                        agent.p_chose_more_future_rel_overlap[city, day, t] = np.nan
                        agent.p_chose_orthogonal[city, day, t] = np.nan
                        agent.Q_vals[city, day, t] = np.nan
                        agent.actions[city, day, t] = np.nan
                        agent.context_priors[city, day, t] = np.nan
                        agent.context_posteriors[city, day, t] = np.nan
                        agent.leaf_visits[city, day, t] = np.nan
                        agent.trial_values[city, day, t] = np.nan

                ## only interact with the environment if participant made a choice
                if not missed:
                    env_copy.set_sim(False)
                    _, reward, _, _, _ = env_copy.step(action)
                    agent.trial_values[city, day, t] = reward
                    day_terminated = t == (n_trials-1)
                    if not np.isnan(agent.orthogonal_path_idx[city, day, t]):
                        agent.chose_orthogonal[city, day, t] = float(int(action) == int(agent.orthogonal_path_idx[city, day, t]))


                ## else, skip to next trial??
                else:
                    # env_copy._trial += 1
                    env_copy.increment_trial()


                ## update MCTS tree
                if (not missed) and (not day_terminated):
                    tree_reset = agent.update_tree(env_copy, action)
                else:
                    tree_reset = True

                ## update the sampler with the new observations
                agent.sampler.set_obs(env_copy.obs)

                ## get the context prior - i.e. the probability with which samples were drawn
                context_prior = agent.context_prior

                ## update the context prior for the next trial
                context_posterior = agent.sampler.update_context_posterior(start_of_day_context_prior)
                agent.context_prior = context_posterior
                agent.context_priors[city, day, t] = context_prior
                agent.context_posteriors[city, day, t] = context_posterior

                ## carry over the context prob to the next run, if on the final trial of the day
                if t == (n_trials-1):
                    start_of_day_context_prior = context_posterior

                    ## also need to clear sampler
                    agent.sampler = None

                ## update progress bar
                if progress:
                    pbar.update(1)
        agent.true_context.append(env_copy.context)
    if progress:
        pbar.close()


    ## if we are running our own simulations, give the simulation output
    if df_trials is None:
        sim_out = defaultdict(list)
        for c in range(n_cities):
            for d in range(n_days):
                for t in range(n_trials):
                    sim_out['participant'].append(envs['participant'])
                    sim_out['agent'].append(agent_name)
                    sim_out['city'].append(c+1)
                    sim_out['day'].append(d+1)
                    sim_out['trial'].append(t+1)
                    sim_out['objective'].append(agent.objective[c][d][t])
                    sim_out['actions'].append(agent.actions[c][d][t])
                    sim_out['CE_actions'].append(agent.CE_actions[c][d][t])
                    sim_out['trial_values'].append(agent.trial_values[c][d][t])
                    sim_out['distr_diff'].append(agent.distr_diff[c][d][t])
                    sim_out['context'].append(agent.true_context[c])
                    sim_out['p_correct'].append(agent.p_correct[c][d][t])
                    sim_out['p_chose_more_future_rel_overlap'].append(agent.p_chose_more_future_rel_overlap[c][d][t])
                    sim_out['p_chose_orthogonal'].append(agent.p_chose_orthogonal[c][d][t])
                    sim_out['chose_orthogonal'].append(agent.chose_orthogonal[c][d][t])
                    sim_out['p_choice_A'].append(agent.p_choice[c][d][t][0])
                    sim_out['p_choice_B'].append(agent.p_choice[c][d][t][1])
                    sim_out['Q_a'].append(agent.Q_vals[c][d][t][0])
                    sim_out['Q_b'].append(agent.Q_vals[c][d][t][1])
                    sim_out['leaf_visits_a'].append(agent.leaf_visits[c][d][t][0])
                    sim_out['leaf_visits_b'].append(agent.leaf_visits[c][d][t][1])
                    sim_out['CE_p_correct'].append(agent.CE_p_correct[c][d][t])
                    sim_out['CE_p_choice_A'].append(agent.CE_p_choice[c][d][t][0])
                    sim_out['CE_p_choice_B'].append(agent.CE_p_choice[c][d][t][1])
                    sim_out['CE_Q_a'].append(agent.CE_Q_vals[c][d][t][0])
                    sim_out['CE_Q_b'].append(agent.CE_Q_vals[c][d][t][1])
                    sim_out['aligned_path_aligned_arm_len'].append(agent.aligned_path_aligned_arm_len[c][d][t])
                    sim_out['aligned_path_orthogonal_arm_len'].append(agent.aligned_path_orthogonal_arm_len[c][d][t])
                    sim_out['orthogonal_path_aligned_arm_len'].append(agent.orthogonal_path_aligned_arm_len[c][d][t])
                    sim_out['orthogonal_path_orthogonal_arm_len'].append(agent.orthogonal_path_orthogonal_arm_len[c][d][t])
                    
                    sim_out['aligned_path_actual_failures'].append(agent.aligned_path_actual_failures[c][d][t])
                    sim_out['aligned_path_actual_successes'].append(agent.aligned_path_actual_successes[c][d][t])
                    sim_out['aligned_path_actual_net_successes'].append(agent.aligned_path_actual_net_successes[c][d][t])
                    sim_out['orthogonal_path_actual_failures'].append(agent.orthogonal_path_actual_failures[c][d][t])
                    sim_out['orthogonal_path_actual_successes'].append(agent.orthogonal_path_actual_successes[c][d][t])
                    sim_out['orthogonal_path_actual_net_successes'].append(agent.orthogonal_path_actual_net_successes[c][d][t])
                    sim_out['aligned_path_aligned_arm_actual_failures'].append(agent.aligned_path_aligned_arm_actual_failures[c][d][t])
                    sim_out['aligned_path_aligned_arm_actual_successes'].append(agent.aligned_path_aligned_arm_actual_successes[c][d][t])
                    sim_out['aligned_path_aligned_arm_actual_net_successes'].append(agent.aligned_path_aligned_arm_actual_net_successes[c][d][t])
                    sim_out['aligned_path_orthogonal_arm_actual_failures'].append(agent.aligned_path_orthogonal_arm_actual_failures[c][d][t])
                    sim_out['aligned_path_orthogonal_arm_actual_successes'].append(agent.aligned_path_orthogonal_arm_actual_successes[c][d][t])
                    sim_out['aligned_path_orthogonal_arm_actual_net_successes'].append(agent.aligned_path_orthogonal_arm_actual_net_successes[c][d][t])
                    sim_out['orthogonal_path_aligned_arm_actual_failures'].append(agent.orthogonal_path_aligned_arm_actual_failures[c][d][t])
                    sim_out['orthogonal_path_aligned_arm_actual_successes'].append(agent.orthogonal_path_aligned_arm_actual_successes[c][d][t])
                    sim_out['orthogonal_path_aligned_arm_actual_net_successes'].append(agent.orthogonal_path_aligned_arm_actual_net_successes[c][d][t])
                    sim_out['orthogonal_path_orthogonal_arm_actual_failures'].append(agent.orthogonal_path_orthogonal_arm_actual_failures[c][d][t])
                    sim_out['orthogonal_path_orthogonal_arm_actual_successes'].append(agent.orthogonal_path_orthogonal_arm_actual_successes[c][d][t])
                    sim_out['orthogonal_path_orthogonal_arm_actual_net_successes'].append(agent.orthogonal_path_orthogonal_arm_actual_net_successes[c][d][t])

                    sim_out['aligned_arm_len_diff'].append(agent.aligned_arm_len_diff[c][d][t])
                    sim_out['orthogonal_arm_len_diff'].append(agent.orthogonal_arm_len_diff[c][d][t])
                    
                    sim_out['actual_failures_diff'].append(agent.actual_failures_diff[c][d][t])
                    sim_out['actual_successes_diff'].append(agent.actual_successes_diff[c][d][t])
                    sim_out['actual_net_successes_diff'].append(agent.actual_net_successes_diff[c][d][t])
                    sim_out['aligned_arm_actual_failures_diff'].append(agent.aligned_arm_actual_failures_diff[c][d][t])
                    sim_out['aligned_arm_actual_successes_diff'].append(agent.aligned_arm_actual_successes_diff[c][d][t])
                    sim_out['aligned_arm_actual_net_successes_diff'].append(agent.aligned_arm_actual_net_successes_diff[c][d][t])
                    sim_out['orthogonal_arm_actual_failures_diff'].append(agent.orthogonal_arm_actual_failures_diff[c][d][t])
                    sim_out['orthogonal_arm_actual_successes_diff'].append(agent.orthogonal_arm_actual_successes_diff[c][d][t])
                    sim_out['orthogonal_arm_actual_net_successes_diff'].append(agent.orthogonal_arm_actual_net_successes_diff[c][d][t])
                    

                    sim_out['aligned_path_aligned_arm_CE_vals'].append(agent.aligned_path_aligned_arm_CE_vals[c][d][t])
                    sim_out['aligned_path_orthogonal_arm_CE_vals'].append(agent.aligned_path_orthogonal_arm_CE_vals[c][d][t])
                    sim_out['orthogonal_path_aligned_arm_CE_vals'].append(agent.orthogonal_path_aligned_arm_CE_vals[c][d][t])
                    sim_out['orthogonal_path_orthogonal_arm_CE_vals'].append(agent.orthogonal_path_orthogonal_arm_CE_vals[c][d][t])
                    sim_out['aligned_path_CE_vals'].append(agent.aligned_path_CE_vals[c][d][t])
                    sim_out['orthogonal_path_CE_vals'].append(agent.orthogonal_path_CE_vals[c][d][t])
                    sim_out['aligned_arm_CE_vals_diff'].append(agent.aligned_arm_CE_vals_diff[c][d][t])
                    sim_out['orthogonal_arm_CE_vals_diff'].append(agent.orthogonal_arm_CE_vals_diff[c][d][t])
                    sim_out['path_CE_vals_diff'].append(agent.path_CE_vals_diff[c][d][t])
                    
                    sim_out['aligned_path_future_rel_overlap'].append(agent.aligned_path_future_rel_overlap[c][d][t])
                    sim_out['orthogonal_path_future_rel_overlap'].append(agent.orthogonal_path_future_rel_overlap[c][d][t])
                    sim_out['future_rel_overlap_diff'].append(agent.future_rel_overlap_diff[c][d][t])
                    sim_out['temp'].append(agent.temp)
                    sim_out['lapse'].append(agent.lapse)
                    sim_out['aligned_weight'].append(agent.aligned_weight)
                    sim_out['orthogonal_weight'].append(agent.orthogonal_weight)
                    sim_out['reward_weight'].append(agent.reward_weight)
                    sim_out['cost_weight'].append(agent.cost_weight)
                    sim_out['horizon'].append(agent.horizon)

                    if agent.n_afc==3:
                        sim_out['p_choice_C'].append(agent.p_choice[c][d][t][2])
                        sim_out['leaf_visits_c'].append(agent.leaf_visits[c][d][t][2])
                        sim_out['Q_c'].append(agent.Q_vals[c][d][t][2])
                        sim_out['CE_p_choice_C'].append(agent.CE_p_choice[c][d][t][2])
                        sim_out['CE_Q_c'].append(agent.CE_Q_vals[c][d][t][2])
                    else:
                        sim_out['p_choice_C'].append(np.nan)
                        sim_out['leaf_visits_c'].append(np.nan)
                        sim_out['Q_c'].append(np.nan)
                        sim_out['CE_p_choice_C'].append(np.nan)
                        sim_out['CE_Q_c'].append(np.nan)
        return sim_out


def run_bandit(agent, env, greedy=False, verbose=True):
    """Run an agent on the bandit task for n_trials, returning trial-by-trial data."""
    n_trials = env.n_trials
    n_arms = env.n_afc

    Q_history = np.zeros((n_trials, n_arms))
    p_choice_history = np.zeros((n_trials, n_arms))
    actions = np.zeros(n_trials, dtype=int)
    rewards = np.zeros(n_trials)
    chose_optimal = np.zeros(n_trials, dtype=bool)
    bayes_regret = np.zeros(n_trials)
    post_probs = np.zeros((n_trials, n_arms))

    ## CE tracking — what would the CE agent have chosen with the same info?
    CE_Q_history = np.zeros((n_trials, n_arms))
    CE_actions = np.zeros(n_trials, dtype=int)
    CE_chose_optimal = np.zeros(n_trials, dtype=bool)
    CE_bayes_regret = np.zeros(n_trials)

    optimal_arm = np.argmax(env.p_dist)

    env.reset()

    for t in range(n_trials):
        env_copy = copy.deepcopy(env)
        env_copy.set_sim(True)

        Q = agent.compute_Q(env_copy)
        probs = agent.softmax(Q)
        mean_probs = agent.sampler.mean_probs()

        ## CE Q values under the same posterior
        CE_Q = agent.compute_CE_Q(env_copy)
        CE_action = int(np.argmax(CE_Q))

        Q_history[t] = Q
        p_choice_history[t] = probs
        post_probs[t] = mean_probs
        CE_Q_history[t] = CE_Q
        CE_actions[t] = CE_action
        CE_chose_optimal[t] = (CE_action == optimal_arm)
        CE_bayes_regret[t] = env.p_dist[optimal_arm] - env.p_dist[CE_action]

        if greedy:
            max_Q = np.nanmax(Q)
            best_arms = np.where(Q == max_Q)[0]
            action = int(np.random.choice(best_arms))

            # debugging
            if action != CE_action:
                if verbose:
                    print(f"Trial {t+1}: Greedy action {action} differs from CE action {CE_action} with Q values {Q} and CE Q values {CE_Q}")
        else:
            max_Q = np.nanmax(Q)
            best_arms = np.where(Q == max_Q)[0]
            if len(best_arms) > 1:
                action = int(np.random.choice(best_arms))
            else:
                action = int(best_arms[0])

        env.set_sim(False)
        _, reward, terminated, truncated, _ = env.step(action)

        actions[t] = action
        rewards[t] = reward
        chose_optimal[t] = (action == optimal_arm)
        bayes_regret[t] = env.p_dist[optimal_arm] - env.p_dist[action]

        agent.init_sampler(env)

        if verbose:
            print(f"  trial {t+1:>3}/{n_trials}  \n Q={np.round(Q, 3)}  CE_Q={np.round(CE_Q, 3)}"
                  f"p={np.round(probs, 3)} \n pulled arm {action} with reward {reward:.0f}")

        if terminated:
            break

    return {
        'Q': Q_history,
        'p_choice': p_choice_history,
        'actions': actions,
        'rewards': rewards,
        'cumulative_reward': np.cumsum(rewards),
        'chose_optimal': chose_optimal,
        'true_probs': env.p_dist.copy(),
        'optimal_arm': optimal_arm,
        'bayes_regret': bayes_regret,
        'post_probs': post_probs,
        'CE_Q': CE_Q_history,
        'CE_actions': CE_actions,
        'CE_chose_optimal': CE_chose_optimal,
        'CE_bayes_regret': CE_bayes_regret,
    }

