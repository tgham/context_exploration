from enum import Enum
import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register, registry
import numpy as np
from MCTS import MonteCarloTreeSearch_AFC
from plotter import *
import matplotlib.pyplot as plt
from matplotlib import animation
import seaborn as sns
import scipy
from scipy.spatial.distance import cdist
from scipy.special import softmax
import warnings
import heapq
from collections import defaultdict
from IPython.display import display, clear_output
import uuid
import random
from collections import deque
import ast
import cProfile
import pstats
import subprocess
import time
from numba import jit, njit
import pickle 
import pandas as pd
import json
import os
from tqdm.auto import tqdm
import copy
from scipy.stats import wasserstein_distance # Tool for OT/Wasserstein

## monkeypatch pandas describe() to include 'sem' and 95% CI rows for numeric columns
import pandas.core.methods.describe as _pd_describe
from scipy.stats import t as _t_dist

if not getattr(_pd_describe.describe_numeric_1d, '_is_sem_ci_patched', False):
    _original_describe_numeric_1d = _pd_describe.describe_numeric_1d

    def _describe_numeric_1d_with_sem(series, percentiles, _orig=_original_describe_numeric_1d):
        d = _orig(series, percentiles)
        n = series.count()
        sem_val = series.sem()
        tcrit = _t_dist.ppf(0.975, df=n - 1) if n > 1 else np.nan
        extra = pd.Series(
            [sem_val, d['mean'] - tcrit * sem_val, d['mean'] + tcrit * sem_val],
            index=['sem', 'ci95_lower', 'ci95_upper'],
            name=d.name,
        )
        pos = d.index.get_loc('std') + 1
        return pd.concat([d.iloc[:pos], extra, d.iloc[pos:]])

    _describe_numeric_1d_with_sem._is_sem_ci_patched = True
    _pd_describe.describe_numeric_1d = _describe_numeric_1d_with_sem


## create a grid environment
def make_env(N, n_trials, expt_info, beta_params, seed=None):

    ## register env
    
    # Unregister the environment if it's already registered
    env_id = "grids/GridEnv-v0"
    if env_id in registry:
        del registry[env_id]

    # Re-register the updated environment
    register(
        id=env_id,
        entry_point='grids.envs:GridEnv',
    )    
    env = gym.make("grids/GridEnv-v0", N=N, n_trials=n_trials, expt_info=expt_info, beta_params=beta_params, seed=seed)
    
    return env

## create a bandit environment
def make_bandit_env(n_arms=2, n_trials=20, alpha=1, beta=1, seed=None):
    """
    Create a BanditEnvWrapper (MCTS-compatible multi-armed bandit).

    Args:
        n_arms:   Number of arms.
        n_trials: Number of trials the agent will play.
        alpha:    Alpha parameter of the Beta prior from which arm probabilities are drawn.
        beta:     Beta parameter of the Beta prior from which arm probabilities are drawn.
        seed:     Optional random seed (set before arm probabilities are sampled).

    Returns:
        A BanditEnvWrapper instance ready for use with BAMCP / MCTS.
    """
    import importlib.util as _ilu

    # Import directly from the file to bypass the broken gym_bandits __init__.py
    _spec = _ilu.spec_from_file_location(
        "bandit", "gym_bandits/bandit.py")
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)

    if seed is not None:
        np.random.seed(seed)

    env = _mod.BanditEnvWrapper(n_arms=n_arms, alpha=alpha, beta=beta, n_trials=n_trials)
    return env


## create a gittins bandit environment
def make_gittins_bandit_env(n_arms=2, n_trials=20, alpha=1, beta=1, gam=0.4737, lam=0.7029, seed=None):
    """
    Create a BanditEnvWrapper (MCTS-compatible multi-armed bandit).

    Args:
        n_arms:   Number of arms.
        n_trials: Number of trials the agent will play.
        alpha:    Alpha parameter of the Beta prior from which arm probabilities are drawn.
        beta:     Beta parameter of the Beta prior from which arm probabilities are drawn.
        seed:     Optional random seed (set before arm probabilities are sampled).

    Returns:
        A BanditEnvWrapper instance ready for use with BAMCP / MCTS.
    """
    import importlib.util as _ilu

    # Import directly from the file to bypass the broken gym_bandits __init__.py
    _spec = _ilu.spec_from_file_location(
        "bandit", "gym_bandits/bandit.py")
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)

    if seed is not None:
        np.random.seed(seed)

    env = _mod.GittinsBanditWrapper(n_arms=n_arms, alpha=alpha, beta=beta, n_trials=n_trials, gam=gam, lam=lam)
    return env


### misc utils


## parse strings to lists
def parse_lists(df):
    cols = df.columns[2:]
    for key in cols:
        try:
            df[key] = df[key].apply(lambda x: np.array(ast.literal_eval(x)))
        except:
            pass
    return df

def parse_np(df):
    cols = df.columns[2:]
    for key in cols:
        try:
            df[key] = df[key].apply(lambda x: eval(x, {"array": np.array}))
        except:
            pass
    return df



## profiling
def profile_func(func, *args, **kwargs):

    ## check first of all if a profiler is active, in which case disable it
    if cProfile.Profile().disable() is not None:
        cProfile.Profile().disable()

    ## profile the function
    profiler = cProfile.Profile()
    profiler.enable()
    func(*args, **kwargs)
    profiler.disable()

    ## save profiling report
    func_name = func.__name__
    profile_file = f'{func_name}_profile.pstats'
    profiler.dump_stats(profile_file)
    with open(f'{func_name}_profile.txt', 'w') as f:
        p = pstats.Stats(profiler, stream=f)
        p.sort_stats('cumulative').print_stats(50)

    ## convert to dot file
    dot_file = f'{func_name}_profile.dot'
    subprocess.run(['gprof2dot', '-f', 'pstats', profile_file, '-o', dot_file], check=True)

    ## generate PNG visualization
    png_file = f'{func_name}_profile.png'
    subprocess.run(['dot', '-Tpng', dot_file, '-o', png_file], check=True)

    print(f"Profiling complete. Visualization saved as {png_file}")


## func for generating a single participant
def generate_ppt_sequence(p, n_cities, n_days, n_trials, expt_info, beta_params, n_afc, N, save_path=None):


    ## if real ppt sequences, ensure even split of contexts, otherwise if we're generating practice sequences, these are pre-determined
    if n_cities > 1:
        np.random.seed(p + 1000)
        
        ## if generating practice seqs, sometimes we want to hold the context constant
        # contexts = [expt_info['context']]*n_cities
        
        # Repeat each pairing n_reps times
        n_reps = int(n_cities / 4)
        context_objective_pairs = [
            ('row', 'rewards'),
            ('row', 'costs'),
            ('column', 'rewards'),
            ('column', 'costs')
        ]
        all_pairs = context_objective_pairs * n_reps
        
        # Shuffle the list of pairs
        np.random.shuffle(all_pairs)
        
        # Unpack into separate lists
        contexts = [pair[0] for pair in all_pairs]
        objectives = [pair[1] for pair in all_pairs]

    else:
        contexts = [expt_info['context']]*n_cities
        objectives = [expt_info['objective']]*n_cities
    env_objects = {}
    env_costs = {}
    df_expt = pd.DataFrame()

    for c in range(n_cities):
        expt_info['context'] = contexts[c]
        expt_info['objective'] = objectives[c]

        ## generate envs for this city
        envs = [make_env(N, n_trials, expt_info, beta_params) for _ in range(n_days)]

        ## save expt info
        for i, env in enumerate(envs):
            for e in range(n_trials):
                row = {
                    'participant': p,
                    'city': int(c+1),
                    'context': expt_info['context'],
                    'objective': expt_info['objective'],
                    'grid': int(i+1),
                    'trial': int(e+1),
                    'start_A': env.path_states[e][0][0],
                    'start_B': env.path_states[e][1][0],
                    'goal_A': env.path_states[e][0][-1],
                    'goal_B': env.path_states[e][1][-1],
                    'path_A': env.path_states[e][0],
                    'path_B': env.path_states[e][1],
                    'path_A_actions': env.path_actions[e][0],
                    'path_B_actions': env.path_actions[e][1],
                    'path_A_actual_cost': env.path_actual_costs[e][0],
                    'path_B_actual_cost': env.path_actual_costs[e][1],
                    'path_A_expected_cost': env.path_expected_costs[e][0],
                    'path_B_expected_cost': env.path_expected_costs[e][1],
                    'path_A_future_overlap': env.path_future_overlaps[e][0],
                    'path_B_future_overlap': env.path_future_overlaps[e][1],
                    'abstract_sequence_A': [env.sampled_abstract_sequences[e][0]],
                    'abstract_sequence_B': [env.sampled_abstract_sequences[e][1]],
                    'dominant_axis_A': env.dominant_axis_A[e],
                    'dominant_axis_B': env.dominant_axis_B[e],
                    'path_A_future_row_overlap': env.path_future_row_overlaps[e][0], 'path_B_future_row_overlap': env.path_future_row_overlaps[e][1],
                    'path_A_future_col_overlap': env.path_future_col_overlaps[e][0], 'path_B_future_col_overlap': env.path_future_col_overlaps[e][1],
                    'path_A_future_row_and_col_overlap': env.path_future_row_and_col_overlaps[e][0], 'path_B_future_row_and_col_overlap': env.path_future_row_and_col_overlaps[e][1],
                    'path_A_future_rel_overlap': env.path_future_rel_overlaps[e][0], 'path_B_future_rel_overlap': env.path_future_rel_overlaps[e][1],
                    'path_A_future_irrel_overlap': env.path_future_irrel_overlaps[e][0], 'path_B_future_irrel_overlap': env.path_future_irrel_overlaps[e][1],

                }

                # add extra row depending on n_afc
                if n_afc == 2:
                    row['better_path'] = ['a','b'][np.argmax(env.path_actual_costs[e])]
                elif n_afc == 3:
                    row_c = {
                        'start_C': env.path_states[e][2][0],
                        'goal_C': env.path_states[e][2][-1],
                        'path_C': env.path_states[e][2],
                        'path_C_actions': env.path_actions[e][2],
                        'path_C_actual_cost': env.path_actual_costs[e][2],
                        'path_C_expected_cost': env.path_expected_costs[e][2],
                        'path_C_future_overlap': env.path_future_overlaps[e][2],
                        'abstract_sequence_C': [env.sampled_abstract_sequences[e][2]],
                        'dominant_axis_C': env.dominant_axis_C[e],
                        'path_C_future_row_overlap': env.path_future_row_overlaps[e][2], 'path_C_future_col_overlap': env.path_future_col_overlaps[e][2],
                        'path_C_future_rel_overlap': env.path_future_rel_overlaps[e][2], 'path_C_future_irrel_overlap': env.path_future_irrel_overlaps[e][2],
                        'path_C_future_row_and_col_overlap': env.path_future_row_and_col_overlaps[e][2],
                        'better_path': ['a','b','c'][np.argmax(env.path_actual_costs[e])],
                    }
                    row.update(row_c)
                df_expt = pd.concat([df_expt, pd.DataFrame([row])], ignore_index=True)
            env_key = f'city_{c+1}_grid_{i+1}'
            env_costs[env_key] = env.costs.tolist()
            env_objects[env_key + '_env_object'] = [env]
        env_objects['participant'] = p
        env_costs['grid_size'] = N
        env_costs['n_trials'] = n_trials
        env_costs['n_grids'] = n_days
        env_costs['n_cities'] = n_cities


    ## save per-participant env object, depending on purpose
    
    # i.e. just expt optimisation
    if save_path is None:
        save_path = 'useful_saves/expt_optimisation/simulated_envs/expt_3'


    ## combine info to single dict and save with json
    expt_dict = {
        'trial_info': df_expt.to_dict('records'),
        'env_costs': env_costs
    }
    path_1 = save_path + '/expt_info/expt_3_info_' + str(p) + '.json'
    with open(path_1, 'w') as f:
        json.dump(expt_dict, f, indent=4)

    ## save env objects
    path_2 = save_path + '/env_objects/expt_3_env_objects_' + str(p) + '.pkl'
    with open(path_2, 'wb') as f:
        pickle.dump(env_objects, f)

    
    return df_expt




def load_data(path, ppc = False):
    from agents import BAMCP, CE ## for later simulation
    from runners import run_grid
    fieldnames = [
        "pid", 
        "trial", "city", "path_chosen", "button_pressed", "reaction_time_ms", 
        "context", "grid", "path_A_expected_cost", "path_B_expected_cost", 
        "path_A_actual_cost", "path_B_actual_cost", 
        "path_A", "path_B",
        "path_A_future_overlap", "path_B_future_overlap", 
        "path_A_future_row_overlap", "path_B_future_row_overlap",
        "path_A_future_col_overlap", "path_B_future_col_overlap",
        "path_A_future_row_and_col_overlap", "path_B_future_row_and_col_overlap",
        "path_A_future_rel_overlap", "path_B_future_rel_overlap",
        "path_A_future_irrel_overlap", "path_B_future_irrel_overlap",
        "abstract_sequence_A", "abstract_sequence_B", 
        "dominant_axis_A", "dominant_axis_B", "better_path", "chose_better_path",
        "bonusAchieved",
        'expt_info_filename',
        'city_guess',
        'practice',
        'final_zoom_factor',
        'objective',
    ]
    df_all = pd.DataFrame(columns=fieldnames)

    ## get expt from path name e.g. 'expt/data/complete/expt_2'
    expt = path.split('/')[-1]

    # Load id mapping (for later simulation)
    # with open('expt/assets/trial_sequences/' + expt + '/id_mapping_' + expt + '.pkl', 'rb') as f:
    with open('expt/data/complete/' + expt + '/id_mapping_' + expt + '.pkl', 'rb') as f:
        id_mapping = pickle.load(f)
    all_expt_info_ids = []

    # Initialize questionnaire dictionary
    questionnaire = {
        "pid": [],
    }
    for q in range(1, 18+1):
        questionnaire['NFC'+str(q)] = []
    questionnaire['screener'] = []

    ## save data on context guesses
    df_context_all = pd.DataFrame(columns=['pid','city','day','true_context','inferred_context','correct'])

    ## save freetext responses
    df_freetext = pd.DataFrame(columns=['pid','question','response'])

    
    for file in os.listdir(path):
        if not file.endswith('.json'):
            continue
        filename = os.path.join(path, file)
        pid = file[:-5]

        ## hacky exclusion of participants we know need to be excluded
        skip_pids = [
            'ibu9dew2ibrma8ze5x62tqvw', ## completed task twice
            '2zuzodx5p3okbernt42fixu3', ## display too zoomed in
        ]
        if pid in skip_pids:
            print(f"Skipping participant {pid} due to known issues.")
            continue

        # Load and decode JSON (double decoding)
        with open(filename, 'r', encoding='utf-8') as f:
            try:
                raw = f.read()
                first_pass = json.loads(raw)
                data = json.loads(first_pass)
            except Exception as e:
                print(f"Decoding error in file {file}: {e}")
                continue

        ## bonus?
        # bonus = [trial.get('bonusAchieved', 0) for trial in data if 'bonusAchieved' in trial]
        # if bonus:
        #     print('Bonus for participant', pid, ':', bonus[0])

        

        # Filter for relevant trials
        trial_data = [
            trial for trial in data
            if trial.get('trial_type') == 'html-keyboard-response' and trial.get('choice')
        ]

        if not trial_data:
            continue

        
        ### get context guesses

        ## first, find the trials where city_guess is present, and then see how many trials back we need to go to find a trial with trial==4
        # guess_trials_indices = [i for i, trial in enumerate(data) if trial.get('trial_type') == 'html-keyboard-response' and 'city_guess' in trial]
        # for idx in guess_trials_indices:
            
        #     # look backwards to find the most recent trial with trial==4
        #     for j in range(idx-1, -1, -1):
        #         trial = data[j]
        #         if trial.get('trial_type') == 'html-keyboard-response' and trial.get('trial') == 4:
        #             print('Found matching trial 4 for city_guess at index', idx, 'by looking back to index', j)
        #             city = trial.get('city')
        #             day = trial.get('grid')
        #             true_context = trial.get('context')
        #             next_trial = data[idx]
        #             inferred_context = next_trial.get('city_guess')
        #             correct = (inferred_context == true_context)
        #             df_context_all = pd.concat([df_context_all, pd.DataFrame([{
        #                 'pid': pid,
        #                 'city': city,
        #                 'day': day,
        #                 'true_context': true_context,
        #                 'inferred_context': inferred_context,
        #                 'correct': correct
        #             }])], ignore_index=True)
        #             break

        ## (the above code tells us that the context guess is always 2 trial indices after the trial with trial==4, so let's just filter out the t4 trials)
        if expt in ['expt_2', 'expt_2_rewards']:
            for i, trial in enumerate(data):
                if trial.get('trial_type') == 'html-keyboard-response' and trial.get('trial') == 4:
                    city = trial.get('city')
                    day = trial.get('grid')
                    true_context = trial.get('context')
                    # look two trials ahead for the city_guess
                    if i + 2 < len(data):
                        next_trial = data[i + 2]
                        if next_trial.get('trial_type') == 'html-keyboard-response' and 'city_guess' in next_trial:
                            inferred_context = next_trial.get('city_guess')
                            # correct = (inferred_context == true_context)
                            df_context_all = pd.concat([df_context_all, pd.DataFrame([{
                                'pid': pid,
                                'city': city,
                                'day': day,
                                'true_context': true_context,
                                'inferred_context': inferred_context,
                                # 'correct': correct
                            }])], ignore_index=True)
            df_context_all.loc[df_context_all['inferred_context'] == 'r', 'inferred_context'] = 'row'
            df_context_all.loc[df_context_all['inferred_context'] == 'c', 'inferred_context'] = 'column'
            df_context_all['correct'] = df_context_all['true_context'] == df_context_all['inferred_context']

        ## save questionnaire data
        questionnaire['pid'].append(pid)
        nfc_data = [entry for entry in data if entry.get("task") == "NFC"]
        nfc_data_flat = [
            item for sublist in nfc_data for item in sublist['response'].items()
        ]
        nfc_data_flat = dict(nfc_data_flat)
        keep_keys = []
        for key in list(nfc_data_flat.keys()):  # Iterate over a copy of the keys
            if key[-1] == '.':
                nfc_data_flat[key[:-1]] = nfc_data_flat[key]
                keep_keys.append(key[:-1])
            else:
                keep_keys.append(key)
        for key in questionnaire.keys():
            if key in nfc_data_flat.keys():
                questionnaire[key].append(nfc_data_flat[key])
            elif key != 'pid':
                questionnaire[key].append(np.nan)

        ## save freetext, i.e. all trials where type is survey-text
        freetext_trials = [trial for trial in data if trial.get('trial_type') == 'survey-text']
        for trial in freetext_trials:
            question = list(trial['response'].keys())[0]
            response = trial['response'][question]
            df_freetext = pd.concat([df_freetext, pd.DataFrame([{
                'pid': pid,
                'question': question,
                'response': response
            }])], ignore_index=True)

        df_tmp = pd.DataFrame([{key: trial.get(key, '') for key in fieldnames} for trial in trial_data])

        # Check for completeness (8 cities)
        n_cities = df_tmp['city'].nunique()
        if expt == 'expt_1':
            n_cities_expected = 8
        elif (expt == 'expt_2') or (expt == 'expt_2_rewards'):
            n_cities_expected = 6
        elif expt == 'expt_3':
            n_cities_expected = 32
        if n_cities < n_cities_expected:
            print('Incomplete dataset for participant:', file,'. Found only', n_cities, 'cities.')
            continue

        # Skip empty lines
        df_tmp = df_tmp[df_tmp['trial'] != ''].reset_index(drop=True)


        ### skip practice trials
        n_practice = df_tmp[df_tmp['practice'] == True].shape[0]
        df_tmp = df_tmp[df_tmp['practice'] != True].reset_index(drop=True)

        # or hacky: check how many trials have city==1, and then skip the first few until we have n_days * n_trials
        # n_city_1 = df_tmp[df_tmp['city'] == 1].shape[0]
        # n_city_1_expected = 20
        # if n_city_1 > n_city_1_expected:
        #     n_practice_trials = n_city_1 - n_city_1_expected
        #     df_tmp = df_tmp.iloc[n_practice_trials:].reset_index(drop=True)
        # assert (df_tmp.iloc[0]['city'] == 1) & (df_tmp.iloc[0]['trial'] == 1) \
        #     and (df_tmp.iloc[0]['grid'] == 1), 'First trial should be city 1, grid 1, trial 1. Instead got: ' \
        #     + str(df_tmp.iloc[0]['city']) + ', ' + str(df_tmp.iloc[0]['grid']) + ', ' + str(df_tmp.iloc[0]['trial'])
        
        ## (above, but hacky for expt 1)
        # n_city_1 = df_tmp[df_tmp['city'] == 1].shape[0]
        # if n_city_1==28:
        #     df_tmp = df_tmp.iloc[8:].reset_index(drop=True)
        # elif n_city_1==36:
        #     df_tmp = df_tmp.iloc[16:].reset_index(drop=True)
        # else:
        #     print('city 1 trials:',n_city_1)
        
        ## check how many trials
        n_total_trials = len(df_tmp)
        if expt == 'expt_1':
            expected_trials = 160
        elif (expt == 'expt_2') or (expt == 'expt_2_rewards'):
            expected_trials = 120
        elif expt == 'expt_3':
            expected_trials = 128
        if n_total_trials != expected_trials:
            print(f'Expected {expected_trials} trials, but found:', n_total_trials, 'for participant:', pid)
            display(df_tmp.tail())

            ## hacky fix for 'e248nl43jdfwg8bisl7sjezc' who is missing the final day of the final city: add four more trials with nans
            if pid == 'e248nl43jdfwg8bisl7sjezc' and n_total_trials == 156:
                print('Applying hacky fix for participant', pid, 'by adding four empty trials for the missing final day of the final city')
                last_city = df_tmp['city'].max()
                last_trial = df_tmp[df_tmp['city'] == last_city]['trial'].max()
                last_day = df_tmp[df_tmp['city'] == last_city]['grid'].max()
                for i in range(1, 5):
                    new_row = {
                        'pid': pid,
                        'trial': i,
                        'city': 8,
                        'path_chosen': np.nan,
                        'button_pressed': np.nan,
                        'reaction_time_ms': np.nan,
                        'context': np.nan,
                        'grid': 5,
                        'path_A': np.nan,
                        'path_B': np.nan,
                        'path_A_expected_cost': np.nan,
                        'path_B_expected_cost': np.nan,
                        'path_A_actual_cost': np.nan,
                        'path_B_actual_cost': np.nan,
                        'path_A_future_overlap': np.nan,
                        'path_B_future_overlap': np.nan,
                        'path_A_future_row_overlap': np.nan,
                        'path_B_future_row_overlap': np.nan,
                        'path_A_future_col_overlap': np.nan,
                        'path_B_future_col_overlap': np.nan,
                        'path_A_future_row_and_col_overlap': np.nan,
                        'path_B_future_row_and_col_overlap': np.nan,
                        'path_A_future_rel_overlap': np.nan,
                        'path_B_future_rel_overlap': np.nan,
                        'path_A_future_irrel_overlap': np.nan,
                        'path_B_future_irrel_overlap': np.nan,
                        'abstract_sequence_A': np.nan,
                        'abstract_sequence_B': np.nan,
                        'dominant_axis_A': np.nan,
                        'dominant_axis_B': np.nan,
                        'better_path': np.nan,
                        'chose_better_path': np.nan,
                        'bonusAchieved': np.nan,
                        # 'expt_info_filename': id_mapping.get(pid, '')
                        'expt_info_filename': np.nan,
                    }
                    df_tmp = pd.concat([df_tmp, pd.DataFrame([new_row])], ignore_index=True)
                print('New total trials after fix:', len(df_tmp))
            
            ## else just fill in with nans up to expected_trials
            else:
                n_missing = expected_trials - n_total_trials
                last_city = df_tmp['city'].max()
                
                ## loop through every day and trial of last city. if there is no such trial in df_tmp, add a row with nans
                if expt in ['expt_1', 'expt_2', 'expt_2_rewards']:
                    n_days = 5
                elif expt == 'expt_3':
                    n_days = 1
                for day in range(1, n_days + 1):
                    for trial in range(1, 5):
                        if not ((df_tmp['city'] == last_city) & (df_tmp['grid'] == day) & (df_tmp['trial'] == trial)).any():
                            new_row = {
                                'pid': pid,
                                'trial': trial,
                                'city': last_city,
                                'path_chosen': np.nan,
                                'button_pressed': np.nan,
                                'reaction_time_ms': np.nan,
                                'context': np.nan,
                                'grid': day,
                                'path_A': np.nan,
                                'path_B': np.nan,
                                'path_A_expected_cost': np.nan,
                                'path_B_expected_cost': np.nan,
                                'path_A_actual_cost': np.nan,
                                'path_B_actual_cost': np.nan,
                                'path_A_future_overlap': np.nan,
                                'path_B_future_overlap': np.nan,
                                'path_A_future_row_overlap': np.nan,
                                'path_B_future_row_overlap': np.nan,
                                'path_A_future_col_overlap': np.nan,
                                'path_B_future_col_overlap': np.nan,
                                'path_A_future_row_and_col_overlap': np.nan,
                                'path_B_future_row_and_col_overlap': np.nan,
                                'path_A_future_rel_overlap': np.nan,
                                'path_B_future_rel_overlap': np.nan,
                                'path_A_future_irrel_overlap': np.nan,
                                'path_B_future_irrel_overlap': np.nan,
                                'abstract_sequence_A': np.nan,
                                'abstract_sequence_B': np.nan,
                                'dominant_axis_A': np.nan,
                                'dominant_axis_B': np.nan,
                                'better_path': np.nan,
                                'chose_better_path': np.nan,
                                'bonusAchieved': np.nan,
                                # 'expt_info_filename': id_mapping.get(pid, '')
                                'expt_info_filename': np.nan,
                            }
                            df_tmp = pd.concat([df_tmp, pd.DataFrame([new_row])], ignore_index=True)
                            n_missing -= 1
                    #         if n_missing == 0:
                    #             break
                    # if n_missing == 0:
                    #     break
                    assert n_missing >= 0, 'Added more trials than expected!'
                
            # continue ## skip


        # rename a few cols, e.g. 'grid' to 'day', 'reaction_time_ms' to 'RT'
        df_tmp['pid'] = pid
        df_tmp.rename(columns={'grid': 'day'
                                 , 'reaction_time_ms': 'RT',
                               }, inplace=True)
        
        ## check for duplicated trial sequences
        try:
            id = id_mapping[pid][10:]
        except KeyError:
            raise KeyError(f'No id mapping for participant {pid}')
        if id in all_expt_info_ids:
            print('Warning: id already in list:', id)

            ## remove
            # df_all = df_all[df_all['pid'] != pid]

            ## tweak id
            # id = id + '_dup'

            ## do nothing
            continue
        
        try:
            df_tmp.loc[df_tmp['pid'] == pid, 'expt_info_filename'] = str(int(id))
        except:
            df_tmp.loc[df_tmp['pid'] == pid, 'expt_info_filename'] = str(id)
        all_expt_info_ids.append(id)
        df_all = pd.concat([df_all, df_tmp], ignore_index=True)

    # Cleaning
    df_all = df_all.replace('', np.nan)
    df_all = df_all.replace('nan', np.nan)
    df_all = df_all.replace('NaN', np.nan)
    df_all = df_all.replace('none', np.nan)
    df_all = df_all.replace('None', np.nan)
    for col in fieldnames:
        try:
            df_all[col] = df_all[col].astype(float)
        except ValueError:
            pass

    # count number of nan trials per participant - i.e. nan in path_chosen
    df_all['path_chosen'] = df_all['path_chosen'].replace('nan', np.nan)
    df_all['path_chosen'] = df_all['path_chosen'].replace('none', np.nan)
    df_all.loc[df_all['path_chosen'].isna(), 'chose_better_path'] = np.nan
    for p in df_all['pid'].unique():
        n_nan = df_all.loc[df_all['pid'] == p, 'path_chosen'].isna().sum()
        # if n_nan > 0:
        #     print('n_nan for participant', p, ':', n_nan)

    # Label path IDs and aligned path info
    df_all['colour_chosen'] = df_all['path_chosen']
    df_all['path_chosen'] = df_all['path_chosen'].map({'blue': 'a', 'green': 'b'})
    df_all = df_all[df_all['trial'].notna()]
    df_all['chose_aligned'] = np.nan
    df_all['aligned_path'] = np.nan
    df_all['orthogonal_path'] = np.nan
    df_all['chose_vertical'] = np.nan # so we have a consistent reference frame
    df_all['more_future_rel_overlap'] = np.nan
    df_all['more_future_irrel_overlap'] = np.nan
    df_all['chose_more_future_rel_overlap'] = np.nan
    df_all['chose_more_future_irrel_overlap'] = np.nan


    df_all.loc[(df_all['context'] == 'column') & (df_all['dominant_axis_A'] == 'vertical'), 'aligned_path'] = 'a'
    df_all.loc[(df_all['context'] == 'column') & (df_all['dominant_axis_B'] == 'vertical'), 'aligned_path'] = 'b'
    df_all.loc[(df_all['context'] == 'row') & (df_all['dominant_axis_A'] == 'horizontal'), 'aligned_path'] = 'a'
    df_all.loc[(df_all['context'] == 'row') & (df_all['dominant_axis_B'] == 'horizontal'), 'aligned_path'] = 'b'
    df_all.loc[df_all['aligned_path'] == 'a', 'orthogonal_path'] = 'b'
    df_all.loc[df_all['aligned_path'] == 'b', 'orthogonal_path'] = 'a'

    df_all.loc[df_all['path_chosen'] == df_all['aligned_path'], 'chose_aligned'] = True
    df_all.loc[df_all['path_chosen'] == df_all['orthogonal_path'], 'chose_aligned'] = False
    df_all.loc[df_all['path_chosen'] == df_all['orthogonal_path'], 'chose_orthogonal'] = True
    df_all.loc[df_all['path_chosen'] == df_all['aligned_path'], 'chose_orthogonal'] = False
    df_all.loc[(df_all['context'] == 'column') & (df_all['chose_aligned'] == True), 'chose_vertical'] = True
    df_all.loc[(df_all['context'] == 'column') & (df_all['chose_aligned'] == False), 'chose_vertical'] = False
    df_all.loc[(df_all['context'] == 'row') & (df_all['chose_aligned'] == True), 'chose_vertical'] = False
    df_all.loc[(df_all['context'] == 'row') & (df_all['chose_aligned'] == False), 'chose_vertical'] = True

    df_all.loc[df_all['path_A_future_rel_overlap'] > df_all['path_B_future_rel_overlap'], 'more_future_rel_overlap'] = 'a'
    df_all.loc[df_all['path_A_future_rel_overlap'] < df_all['path_B_future_rel_overlap'], 'more_future_rel_overlap'] = 'b'
    df_all.loc[df_all['path_A_future_irrel_overlap'] > df_all['path_B_future_irrel_overlap'], 'more_future_irrel_overlap'] = 'a'
    df_all.loc[df_all['path_A_future_irrel_overlap'] < df_all['path_B_future_irrel_overlap'], 'more_future_irrel_overlap'] = 'b'
    df_all.loc[df_all['path_chosen'] == df_all['more_future_rel_overlap'], 'chose_more_future_rel_overlap'] = True
    df_all.loc[df_all['path_chosen'] != df_all['more_future_rel_overlap'], 'chose_more_future_rel_overlap'] = False
    df_all.loc[df_all['path_chosen'] == df_all['more_future_irrel_overlap'], 'chose_more_future_irrel_overlap'] = True
    df_all.loc[df_all['path_chosen'] != df_all['more_future_irrel_overlap'], 'chose_more_future_irrel_overlap'] = False

    ## for now, let's force t1 paths with more future rel overlap to be orthogonal too
    df_all.loc[(df_all['trial']==1) & (df_all['more_future_rel_overlap'] == 'a'), 'orthogonal_path'] = 'a'
    df_all.loc[(df_all['trial']==1) & (df_all['more_future_rel_overlap'] == 'b'), 'orthogonal_path'] = 'b'
    df_all.loc[(df_all['trial']==1) & (df_all['more_future_rel_overlap'] == 'a'), 'aligned_path'] = 'b'
    df_all.loc[(df_all['trial']==1) & (df_all['more_future_rel_overlap'] == 'b'), 'aligned_path'] = 'a'
    df_all.loc[(df_all['trial']==1) & (df_all['chose_more_future_rel_overlap'] == True), 'chose_orthogonal'] = True
    df_all.loc[(df_all['trial']==1) & (df_all['chose_more_future_rel_overlap'] == True), 'chose_aligned'] = False
    df_all.loc[(df_all['trial']==1) & (df_all['chose_more_future_rel_overlap'] == False), 'chose_orthogonal'] = False
    df_all.loc[(df_all['trial']==1) & (df_all['chose_more_future_rel_overlap'] == False), 'chose_aligned'] = True


    ### get some additional data
    df_all['CE_action'] = np.nan
    df_all['CE_Q_A'] = np.nan
    df_all['CE_Q_B'] = np.nan
    df_all['CE_chose_vertical'] = np.nan
    df_all['CE_chose_aligned'] = np.nan
    df_all['CE_chose_orthogonal'] = np.nan
    df_all['first_path'] = np.nan
    df_all['second_path'] = np.nan
    df_all['third_path'] = np.nan
    df_all['first_path_orthogonal'] = np.nan
    df_all['second_path_orthogonal'] = np.nan
    df_all['third_path_orthogonal'] = np.nan 
    df_all['first_path_more_future_rel_overlap'] = np.nan
    df_all['first_path_more_future_irrel_overlap'] = np.nan
    df_all['second_path_more_future_rel_overlap'] = np.nan
    df_all['second_path_more_future_irrel_overlap'] = np.nan
    df_all['third_path_more_future_rel_overlap'] = np.nan
    df_all['third_path_more_future_irrel_overlap'] = np.nan
    df_all['prev_chose_orthogonal'] = np.nan
    df_all['prev_chose_aligned'] = np.nan
    df_all['prev_chose_vertical'] = np.nan
    df_all['prev_chose_more_future_rel_overlap'] = np.nan
    df_all['prev_chose_more_future_irrel_overlap'] = np.nan
    df_all['prev_day_chose_aligned'] = np.nan ## i.e. for the same trial of the previous day
    df_all['prev_day_chose_orthogonal'] = np.nan
    df_all['prev_day_chose_vertical'] = np.nan
    df_all['path_A_past_overlaps'] = np.nan
    df_all['path_B_past_overlaps'] = np.nan
    df_all['path_A_future_overlaps'] = np.nan
    df_all['path_B_future_overlaps'] = np.nan
    df_all['path_A_future_rel_overlaps'] = np.nan
    df_all['path_B_future_rel_overlaps'] = np.nan
    df_all['path_A_future_irrel_overlaps'] = np.nan
    df_all['path_B_future_irrel_overlaps'] = np.nan
    df_all['path_A_actual_high_costs'] = np.nan
    df_all['path_B_actual_high_costs'] = np.nan
    df_all['path_A_actual_low_costs'] = np.nan
    df_all['path_B_actual_low_costs'] = np.nan

    df_all['path_A_aligned_arm_len'] = np.nan
    df_all['path_B_aligned_arm_len'] = np.nan
    df_all['path_A_orthogonal_arm_len'] = np.nan
    df_all['path_B_orthogonal_arm_len'] = np.nan
    
    
    df_all['path_A_aligned_arm_actual_high_costs'] = np.nan
    df_all['path_B_aligned_arm_actual_high_costs'] = np.nan
    df_all['path_A_aligned_arm_actual_low_costs'] = np.nan
    df_all['path_B_aligned_arm_actual_low_costs'] = np.nan
    df_all['path_A_orthogonal_arm_actual_high_costs'] = np.nan
    df_all['path_B_orthogonal_arm_actual_high_costs'] = np.nan
    df_all['path_A_orthogonal_arm_actual_low_costs'] = np.nan
    df_all['path_B_orthogonal_arm_actual_low_costs'] = np.nan

    df_all['path_A_aligned_arm_CE_vals'] = np.nan
    df_all['path_B_aligned_arm_CE_vals'] = np.nan
    df_all['path_A_orthogonal_arm_CE_vals'] = np.nan
    df_all['path_B_orthogonal_arm_CE_vals'] = np.nan

    df_all['total_past_overlaps'] = np.nan
    df_all['observed_cost'] = np.nan
    df_all['prev_observed_cost'] = np.nan
    df_all['path_quality'] = np.nan
    df_all['prev_path_quality'] = np.nan
    df_all['day_cost'] = np.nan
    df_all['path_len'] = np.nan
    df_all['switched_axis'] = np.nan
    
    ## diffs, where this is always defined as vertical - horizontal
    df_all['past_overlaps_diff'] = np.nan 
    df_all['actual_high_costs_diff'] = np.nan 
    df_all['actual_low_costs_diff'] = np.nan
    df_all['net_observed_diff'] = np.nan
    df_all['distr_diff'] = np.nan
    
    ## accuracy as a function of first-trial choice - i.e. what is the trial-wise accuracy, conditional on having chosen path a or b first
    for p in tqdm(range(len(df_all['pid'].unique())), total=len(df_all['pid'].unique()), desc='Extracting participant trial info'):
        pid = df_all['pid'].unique()[p]
        for city in df_all['city'].unique():
            prev_day_chose_aligned = np.nan
            prev_day_chose_orthogonal = np.nan
            prev_day_chose_vertical = np.nan
            for day in df_all['day'].unique():
                try:
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'first_path'] = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'path_chosen'].iloc[0]
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'first_path_orthogonal'] = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'chose_orthogonal'].iloc[0]
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'first_path_more_future_rel_overlap'] = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'chose_more_future_rel_overlap'].iloc[0]
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'second_path'] = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'path_chosen'].iloc[1]
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'second_path_orthogonal'] = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'chose_orthogonal'].iloc[1]
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'second_path_more_future_rel_overlap'] = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'chose_more_future_rel_overlap'].iloc[1]
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'third_path'] = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'path_chosen'].iloc[2]
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'third_path_orthogonal'] = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'chose_orthogonal'].iloc[2]
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'third_path_more_future_rel_overlap'] = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['pid'] == pid), 'chose_more_future_rel_overlap'].iloc[2]

                    ## save previous day choice (only interested in t=1)
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['trial']==1) & (df_all['pid'] == pid), 'prev_day_chose_aligned'] = prev_day_chose_aligned
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['trial']==1) & (df_all['pid'] == pid), 'prev_day_chose_orthogonal'] = prev_day_chose_orthogonal
                    df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['trial']==1) & (df_all['pid'] == pid), 'prev_day_chose_vertical'] = prev_day_chose_vertical


                    ## save day choice for subsequent day...
                    prev_day_chose_aligned = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['trial']==1) & (df_all['pid'] == pid), 'chose_aligned'].iloc[0]
                    prev_day_chose_orthogonal = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['trial']==1) & (df_all['pid'] == pid), 'chose_orthogonal'].iloc[0]
                    prev_day_chose_vertical = df_all.loc[(df_all['city'] == city) & (df_all['day'] == day) & (df_all['trial']==1) & (df_all['pid'] == pid), 'chose_vertical'].iloc[0]

                except:
                    pass
        
        ## iterate through each participant's dataset and set the previous choice
        prev_choice = None
        prev_choice_aligned = None
        prev_choice_orthogonal = None
        prev_choice_vertical = None
        prev_choice_more_future_rel_overlap = None
        prev_choice_more_future_irrel_overlap = None
        for i, row in df_all.loc[df_all['pid'] == pid].iterrows():
            if pd.isna(row['path_chosen']): 
                continue
            if prev_choice is None: 
                df_all.at[i, 'prev_chose_aligned'] = np.nan
                df_all.at[i, 'prev_chose_orthogonal'] = np.nan
                df_all.at[i, 'prev_chose_vertical'] = np.nan
                df_all.at[i, 'switched_axis'] = np.nan
                df_all.at[i, 'prev_chose_more_future_rel_overlap'] = np.nan
                df_all.at[i, 'prev_chose_more_future_irrel_overlap'] = np.nan
            else:
                df_all.at[i, 'prev_chose_vertical'] = prev_choice_vertical
                df_all.at[i, 'prev_chose_aligned'] = prev_choice_aligned
                df_all.at[i, 'prev_chose_orthogonal'] = prev_choice_orthogonal
                df_all.at[i, 'prev_chose_more_future_rel_overlap'] = prev_choice_more_future_rel_overlap
                df_all.at[i, 'prev_chose_more_future_irrel_overlap'] = prev_choice_more_future_irrel_overlap
                df_all.at[i, 'switched_axis'] = (prev_choice_aligned != row['chose_aligned']) or (prev_choice_orthogonal != row['chose_orthogonal'])
            prev_choice = row['path_chosen']
            prev_choice_aligned = row['chose_aligned']
            prev_choice_orthogonal = row['chose_orthogonal']
            prev_choice_vertical = row['chose_vertical']
            prev_choice_more_future_rel_overlap = row['chose_more_future_rel_overlap']
            prev_choice_more_future_irrel_overlap = row['chose_more_future_irrel_overlap']
        
        ### simulate each participant's choices to extract the missing trial info

        ## get envs
        try:
            id = id_mapping[pid][12:]

        except KeyError:
            raise KeyError(f'No id mapping for participant {pid}')
        try:
            base_path = 'expt/assets/trial_sequences/'+ expt
            if (expt == 'expt_2') or (expt == 'expt_2_rewards'):
                # path = base_path + '/env_objects/'+ expt + '_env_objects_{}.pkl'.format(id)
                path = base_path + '/env_objects/expt_2_env_objects_{}.pkl'.format(id)
            elif expt == 'expt_3':
                path = base_path + '/env_objects/expt_3_env_objects_{}.pkl'.format(id)
            elif expt == 'expt_1':
                path = base_path + '/env_objects/env_objects_{}.pkl'.format(id)
            with open(path, 'rb') as f:
                envs = pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f'No env objects found for participant {pid} with id {id}')
        
        ## simulate using CE
        if expt == 'expt_1':
            N=8
            context_prior=0.5
            known_context = False
        elif (expt == 'expt_2') or (expt == 'expt_2_rewards'):
            N=9
            context_prior=0.5
            known_context = False
        elif (expt == 'expt_3'):
            N=9
            context_prior=None
            known_context = True
        # agent = CE(context_prior=context_prior, known_context=known_context)
        agent = CE(mcts_class=MonteCarloTreeSearch_AFC, run_fn=run_grid, ) ## known context if expt 3
        agent.run(hyperparams=None, agent_name='human', df_trials=df_all.loc[df_all['pid'] == pid], envs=envs, fit=False, yoked=True)

        ## extract cost info
        df_all.loc[df_all['pid'] == pid, 'observed_cost'] = agent.total_costs.flatten()
        df_all.loc[df_all['pid'] == pid, 'prev_observed_cost'] = df_all.loc[df_all['pid'] == pid, 'observed_cost'].shift(1)
        df_all.loc[df_all['pid'] == pid, 'day_cost'] = agent.day_costs.flatten()
        df_all.loc[df_all['pid'] == pid, 'path_len'] = agent.path_len.flatten()
        df_all.loc[df_all['pid'] == pid, 'path_quality'] = agent.path_quality.flatten()
        df_all.loc[df_all['pid'] == pid, 'prev_path_quality'] = df_all.loc[df_all['pid'] == pid, 'path_quality'].shift(1)
        
        ## first trial of each day should have no previous trial info?
        # df_all.loc[(df_all['pid'] == pid) & (df_all['trial'] == 1), 'prev_observed_cost'] = np.nan
        # df_all.loc[(df_all['pid'] == pid) & (df_all['trial'] == 1), 'prev_path_quality'] = np.nan
        # df_all.loc[(df_all['pid'] == pid) & (df_all['trial'] == 1), 'prev_chose_aligned'] = np.nan
        # df_all.loc[(df_all['pid'] == pid) & (df_all['trial'] == 1), 'prev_chose_orthogonal'] = np.nan
        # df_all.loc[(df_all['pid'] == pid) & (df_all['trial'] == 1), 'prev_chose_vertical'] = np.nan
        
        ## extract overlap info
        df_all.loc[df_all['pid'] == pid, 'path_A_past_overlaps'] = agent.path_past_overlaps[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_past_overlaps'] = agent.path_past_overlaps[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_future_overlaps'] = agent.path_future_overlaps[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_future_overlaps'] = agent.path_future_overlaps[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'total_past_overlaps'] = agent.path_past_overlaps[:,:,:,0].flatten() + agent.path_past_overlaps[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_actual_high_costs'] = agent.actual_high_costs[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_actual_high_costs'] = agent.actual_high_costs[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_actual_low_costs'] = agent.actual_low_costs[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_actual_low_costs'] = agent.actual_low_costs[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_future_rel_overlaps'] = agent.path_future_rel_overlaps[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_future_rel_overlaps'] = agent.path_future_rel_overlaps[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_future_irrel_overlaps'] = agent.path_future_irrel_overlaps[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_future_irrel_overlaps'] = agent.path_future_irrel_overlaps[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_aligned_arm_len'] = agent.aligned_arm_len[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_aligned_arm_len'] = agent.aligned_arm_len[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_orthogonal_arm_len'] = agent.orthogonal_arm_len[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_orthogonal_arm_len'] = agent.orthogonal_arm_len[:,:,:,1].flatten()

        df_all.loc[df_all['pid'] == pid, 'path_A_aligned_arm_CE_vals'] = agent.aligned_arm_CE_vals[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_aligned_arm_CE_vals'] = agent.aligned_arm_CE_vals[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_orthogonal_arm_CE_vals'] = agent.orthogonal_arm_CE_vals[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_orthogonal_arm_CE_vals'] = agent.orthogonal_arm_CE_vals[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_aligned_arm_actual_high_costs'] = agent.aligned_arm_actual_high_costs[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_aligned_arm_actual_high_costs'] = agent.aligned_arm_actual_high_costs[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_aligned_arm_actual_low_costs'] = agent.aligned_arm_actual_low_costs[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_aligned_arm_actual_low_costs'] = agent.aligned_arm_actual_low_costs[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_aligned_arm_actual_net_costs'] = agent.aligned_arm_actual_net_costs[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_aligned_arm_actual_net_costs'] = agent.aligned_arm_actual_net_costs[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_orthogonal_arm_actual_high_costs'] = agent.orthogonal_arm_actual_high_costs[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_orthogonal_arm_actual_high_costs'] = agent.orthogonal_arm_actual_high_costs[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_orthogonal_arm_actual_low_costs'] = agent.orthogonal_arm_actual_low_costs[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_orthogonal_arm_actual_low_costs'] = agent.orthogonal_arm_actual_low_costs[:,:,:,1].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_A_orthogonal_arm_actual_net_costs'] = agent.orthogonal_arm_actual_net_costs[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'path_B_orthogonal_arm_actual_net_costs'] = agent.orthogonal_arm_actual_net_costs[:,:,:,1].flatten()
        
        df_all.loc[df_all['pid'] == pid, 'aligned_path_aligned_arm_len'] = agent.aligned_path_aligned_arm_len[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_path_orthogonal_arm_len'] = agent.aligned_path_orthogonal_arm_len[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_aligned_arm_len'] = agent.orthogonal_path_aligned_arm_len[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_orthogonal_arm_len'] = agent.orthogonal_path_orthogonal_arm_len[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_arm_len_diff'] = agent.aligned_arm_len_diff[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_arm_len_diff'] = agent.orthogonal_arm_len_diff[:,:,:].flatten()


        df_all.loc[df_all['pid'] == pid, 'aligned_path_aligned_arm_actual_high_costs'] = agent.aligned_path_aligned_arm_actual_high_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_path_orthogonal_arm_actual_high_costs'] = agent.aligned_path_orthogonal_arm_actual_high_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_aligned_arm_actual_high_costs'] = agent.orthogonal_path_aligned_arm_actual_high_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_orthogonal_arm_actual_high_costs'] = agent.orthogonal_path_orthogonal_arm_actual_high_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_path_aligned_arm_actual_low_costs'] = agent.aligned_path_aligned_arm_actual_low_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_path_orthogonal_arm_actual_low_costs'] = agent.aligned_path_orthogonal_arm_actual_low_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_aligned_arm_actual_low_costs'] = agent.orthogonal_path_aligned_arm_actual_low_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_orthogonal_arm_actual_low_costs'] = agent.orthogonal_path_orthogonal_arm_actual_low_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_path_aligned_arm_actual_net_costs'] = agent.aligned_path_aligned_arm_actual_net_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_path_orthogonal_arm_actual_net_costs'] = agent.aligned_path_orthogonal_arm_actual_net_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_aligned_arm_actual_net_costs'] = agent.orthogonal_path_aligned_arm_actual_net_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_orthogonal_arm_actual_net_costs'] = agent.orthogonal_path_orthogonal_arm_actual_net_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_arm_actual_high_costs_diff'] = agent.aligned_arm_actual_high_costs_diff[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_arm_actual_low_costs_diff'] = agent.aligned_arm_actual_low_costs_diff[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_arm_actual_net_costs_diff'] = agent.aligned_arm_actual_net_costs_diff[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_arm_actual_high_costs_diff'] = agent.orthogonal_arm_actual_high_costs_diff[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_arm_actual_low_costs_diff'] = agent.orthogonal_arm_actual_low_costs_diff[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_arm_actual_net_costs_diff'] = agent.orthogonal_arm_actual_net_costs_diff[:,:,:].flatten()

        df_all.loc[df_all['pid'] == pid, 'aligned_path_aligned_arm_CE_vals'] = agent.aligned_path_aligned_arm_CE_vals[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_path_orthogonal_arm_CE_vals'] = agent.aligned_path_orthogonal_arm_CE_vals[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_aligned_arm_CE_vals'] = agent.orthogonal_path_aligned_arm_CE_vals[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_orthogonal_arm_CE_vals'] = agent.orthogonal_path_orthogonal_arm_CE_vals[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_arm_CE_vals_diff'] = agent.aligned_arm_CE_vals_diff[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_arm_CE_vals_diff'] = agent.orthogonal_arm_CE_vals_diff[:,:,:].flatten()
        
        df_all.loc[df_all['pid'] == pid, 'aligned_path_actual_high_costs'] = agent.aligned_path_actual_high_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_path_actual_low_costs'] = agent.aligned_path_actual_low_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'aligned_path_actual_net_costs'] = agent.aligned_path_actual_net_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_actual_high_costs'] = agent.orthogonal_path_actual_high_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_actual_low_costs'] = agent.orthogonal_path_actual_low_costs[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'orthogonal_path_actual_net_costs'] = agent.orthogonal_path_actual_net_costs[:,:,:].flatten()
        
        df_all.loc[df_all['pid'] == pid, 'actual_high_costs_diff'] = agent.actual_high_costs_diff[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'actual_low_costs_diff'] = agent.actual_low_costs_diff[:,:,:].flatten()
        df_all.loc[df_all['pid'] == pid, 'actual_net_costs_diff'] = agent.actual_net_costs_diff[:,:,:].flatten()

        
        ## extract CE choices
        df_all.loc[df_all['pid'] == pid, 'CE_action'] = agent.CE_actions.flatten()
        df_all.loc[df_all['pid'] == pid, 'CE_Q_A'] = agent.CE_Q_vals[:,:,:,0].flatten()
        df_all.loc[df_all['pid'] == pid, 'CE_Q_B'] = agent.CE_Q_vals[:,:,:,1].flatten()

        ## extract distr diffs
        df_all.loc[df_all['pid'] == pid, 'distr_diff'] = agent.distr_diff.flatten()
    df_all['CE_action'] = df_all['CE_action'].replace({1: 'b', 0: 'a'})
    df_all['CE_action'] = df_all['CE_action'].astype(str)
    df_all['CE_chose_aligned'] = (df_all['CE_action'] == df_all['aligned_path']).astype(bool)
    df_all['CE_chose_orthogonal'] = (df_all['CE_action'] != df_all['aligned_path']).astype(bool)
    df_all.loc[(df_all['context'] == 'column') & (df_all['CE_chose_aligned'] == True), 'CE_chose_vertical'] = True
    df_all.loc[(df_all['context'] == 'column') & (df_all['CE_chose_aligned'] == False), 'CE_chose_vertical'] = False
    df_all.loc[(df_all['context'] == 'row') & (df_all['CE_chose_aligned'] == True), 'CE_chose_vertical'] = False
    df_all.loc[(df_all['context'] == 'row') & (df_all['CE_chose_aligned'] == False), 'CE_chose_vertical'] = True
    df_all['CE_human_consistent'] = (df_all['CE_action'] == df_all['path_chosen']).astype(bool)


    ## diffs (orthogonal - aligned)
    df_all.loc[(df_all['aligned_path'] == 'b')
                , 'past_overlaps_diff'] = df_all.loc[(df_all['aligned_path'] == 'b'), 'path_A_past_overlaps'] - df_all.loc[(df_all['aligned_path'] == 'b'), 'path_B_past_overlaps']
    df_all.loc[(df_all['aligned_path'] == 'a')
                    , 'past_overlaps_diff'] = df_all.loc[(df_all['aligned_path'] == 'a'), 'path_B_past_overlaps'] - df_all.loc[(df_all['aligned_path'] == 'a'), 'path_A_past_overlaps']
    df_all.loc[(df_all['aligned_path'] == 'b')
                    & (df_all['aligned_path'] == 'b')
                    , 'actual_high_costs_diff'] = df_all.loc[(df_all['aligned_path'] == 'b'), 'path_A_actual_high_costs'] - df_all.loc[(df_all['aligned_path'] == 'b'), 'path_B_actual_high_costs']
    df_all.loc[(df_all['aligned_path'] == 'a')
                    & (df_all['aligned_path'] == 'a')
                    , 'actual_high_costs_diff'] = df_all.loc[(df_all['aligned_path'] == 'a'), 'path_B_actual_high_costs'] - df_all.loc[(df_all['aligned_path'] == 'a'), 'path_A_actual_high_costs']
    df_all.loc[(df_all['aligned_path'] == 'b')
                    , 'actual_low_costs_diff'] = df_all.loc[(df_all['aligned_path'] == 'b'), 'path_A_actual_low_costs'] - df_all.loc[(df_all['aligned_path'] == 'b'), 'path_B_actual_low_costs']
    df_all.loc[(df_all['aligned_path'] == 'a')
                    , 'actual_low_costs_diff'] = df_all.loc[(df_all['aligned_path'] == 'a'), 'path_B_actual_low_costs'] - df_all.loc[(df_all['aligned_path'] == 'a'), 'path_A_actual_low_costs']
    df_all['actual_high_costs_total'] = df_all['path_A_actual_high_costs'] + df_all['path_B_actual_high_costs']
    df_all['actual_low_costs_total'] = df_all['path_A_actual_low_costs'] + df_all['path_B_actual_low_costs']

    
    ## sanity check: total past overlaps should be the sum of path A and B past overlaps
    assert np.all(df_all['total_past_overlaps'] == df_all['path_A_past_overlaps'] + df_all['path_B_past_overlaps']), \
        'Total past overlaps should be the sum of path A and B past overlaps for participant ' + pid
    
    ## get lens of the arms
    df_all['aligned_path_aligned_arm_len'] = df_all.apply(
            lambda row: row['path_A_aligned_arm_len'] if row['aligned_path'] == 'a' else row['path_B_aligned_arm_len'] if row['aligned_path'] == 'b' else np.nan,
            axis=1
        )
    df_all['aligned_path_orthogonal_arm_len'] = df_all.apply(
        lambda row: row['path_A_orthogonal_arm_len'] if row['aligned_path'] == 'a' else row['path_B_orthogonal_arm_len'] if row['aligned_path'] == 'b' else np.nan,
        axis=1
    )
    df_all['orthogonal_path_aligned_arm_len'] = df_all.apply(
        lambda row: row['path_A_aligned_arm_len'] if row['orthogonal_path'] == 'a' else row['path_B_aligned_arm_len'] if row['orthogonal_path'] == 'b' else np.nan,
        axis=1
    )
    df_all['orthogonal_path_orthogonal_arm_len'] = df_all.apply(
        lambda row: row['path_A_orthogonal_arm_len'] if row['orthogonal_path'] == 'a' else row['path_B_orthogonal_arm_len'] if row['orthogonal_path'] == 'b' else np.nan,
        axis=1
    )
    
    ## get obs on the aligned/orthogonal arm 
    df_all['aligned_path_aligned_arm_actual_high_costs'] = df_all.apply(
            lambda row: row['path_A_aligned_arm_actual_high_costs'] if row['aligned_path'] == 'a' else row['path_B_aligned_arm_actual_high_costs'] if row['aligned_path'] == 'b' else np.nan,
            axis=1
        )
    df_all['aligned_path_aligned_arm_actual_low_costs'] = df_all.apply(
        lambda row: row['path_A_aligned_arm_actual_low_costs'] if row['aligned_path'] == 'a' else row['path_B_aligned_arm_actual_low_costs'] if row['aligned_path'] == 'b' else np.nan,
        axis=1
    )
    df_all['orthogonal_path_aligned_arm_actual_high_costs'] = df_all.apply(
        lambda row: row['path_A_aligned_arm_actual_high_costs'] if row['orthogonal_path'] == 'a' else row['path_B_aligned_arm_actual_high_costs'] if row['orthogonal_path'] == 'b' else np.nan,
        axis=1
    )
    df_all['orthogonal_path_aligned_arm_actual_low_costs'] = df_all.apply(
        lambda row: row['path_A_aligned_arm_actual_low_costs'] if row['orthogonal_path'] == 'a' else row['path_B_aligned_arm_actual_low_costs'] if row['orthogonal_path'] == 'b' else np.nan,
        axis=1
    )
    df_all['aligned_path_orthogonal_arm_actual_high_costs'] = df_all.apply(
        lambda row: row['path_A_orthogonal_arm_actual_high_costs'] if row['aligned_path'] == 'a' else row['path_B_orthogonal_arm_actual_high_costs'] if row['aligned_path'] == 'b' else np.nan,
        axis=1
    )
    df_all['aligned_path_orthogonal_arm_actual_low_costs'] = df_all.apply(
        lambda row: row['path_A_orthogonal_arm_actual_low_costs'] if row['aligned_path'] == 'a' else row['path_B_orthogonal_arm_actual_low_costs'] if row['aligned_path'] == 'b' else np.nan,
        axis=1
    )
    df_all['orthogonal_path_orthogonal_arm_actual_high_costs'] = df_all.apply(
        lambda row: row['path_A_orthogonal_arm_actual_high_costs'] if row['orthogonal_path'] == 'a' else row['path_B_orthogonal_arm_actual_high_costs'] if row['orthogonal_path'] == 'b' else np.nan,
        axis=1
    )
    df_all['orthogonal_path_orthogonal_arm_actual_low_costs'] = df_all.apply(
        lambda row: row['path_A_orthogonal_arm_actual_low_costs'] if row['orthogonal_path'] == 'a' else row['path_B_orthogonal_arm_actual_low_costs'] if row['orthogonal_path'] == 'b' else np.nan,
        axis=1
    )
    

    ## get future rel/irrel overlaps on the aligned/orthogonal path
    df_all['aligned_path_future_rel_overlaps'] = df_all.apply(
        lambda row: row['path_A_future_rel_overlaps'] if row['aligned_path'] == 'a' else row['path_B_future_rel_overlaps'] if row['aligned_path'] == 'b' else np.nan,
        axis=1
    )
    df_all['aligned_path_future_irrel_overlaps'] = df_all.apply(
        lambda row: row['path_A_future_irrel_overlaps'] if row['aligned_path'] == 'a' else row['path_B_future_irrel_overlaps'] if row['aligned_path'] == 'b' else np.nan,
        axis=1
    )
    df_all['orthogonal_path_future_rel_overlaps'] = df_all.apply(
        lambda row: row['path_A_future_rel_overlaps'] if row['orthogonal_path'] == 'a' else row['path_B_future_rel_overlaps'] if row['orthogonal_path'] == 'b' else np.nan,
        axis=1
    )
    df_all['orthogonal_path_future_irrel_overlaps'] = df_all.apply(
        lambda row: row['path_A_future_irrel_overlaps'] if row['orthogonal_path'] == 'a' else row['path_B_future_irrel_overlaps'] if row['orthogonal_path'] == 'b' else np.nan,
        axis=1
    )


    ## diffs (orthogonal - aligned)
    assert np.allclose(df_all['aligned_arm_CE_vals_diff'], df_all['orthogonal_path_aligned_arm_CE_vals'] - df_all['aligned_path_aligned_arm_CE_vals'], equal_nan=True), 'Mismatch in aligned arm CE vals diff'
    assert np.allclose(df_all['orthogonal_arm_CE_vals_diff'], df_all['orthogonal_path_orthogonal_arm_CE_vals'] - df_all['aligned_path_orthogonal_arm_CE_vals'], equal_nan=True), 'Mismatch in orthogonal arm CE vals diff'
    df_all['future_rel_overlaps_diff'] = df_all['orthogonal_path_future_rel_overlaps'] - df_all['aligned_path_future_rel_overlaps']
    df_all['future_irrel_overlaps_diff'] = df_all['orthogonal_path_future_irrel_overlaps'] - df_all['aligned_path_future_irrel_overlaps']

    ## and totals...
    df_all['aligned_arm_actual_high_costs_total'] = df_all['orthogonal_path_aligned_arm_actual_high_costs'] + df_all['aligned_path_aligned_arm_actual_high_costs']
    df_all['aligned_arm_actual_low_costs_total'] = df_all['orthogonal_path_aligned_arm_actual_low_costs'] + df_all['aligned_path_aligned_arm_actual_low_costs']
    df_all['orthogonal_arm_actual_high_costs_total'] = df_all['orthogonal_path_orthogonal_arm_actual_high_costs'] + df_all['aligned_path_orthogonal_arm_actual_high_costs']
    df_all['orthogonal_arm_actual_low_costs_total'] = df_all['orthogonal_path_orthogonal_arm_actual_low_costs'] + df_all['aligned_path_orthogonal_arm_actual_low_costs']
    df_all['aligned_arm_CE_vals_total'] = df_all['orthogonal_path_aligned_arm_CE_vals'] + df_all['aligned_path_aligned_arm_CE_vals']
    df_all['orthogonal_arm_CE_vals_total'] = df_all['orthogonal_path_orthogonal_arm_CE_vals'] + df_all['aligned_path_orthogonal_arm_CE_vals']

    ## and net obs
    df_all['aligned_path_aligned_arm_actual_net_costs'] = df_all['aligned_path_aligned_arm_actual_high_costs'] - df_all['aligned_path_aligned_arm_actual_low_costs']
    df_all['aligned_path_orthogonal_arm_actual_net_costs'] = df_all['aligned_path_orthogonal_arm_actual_high_costs'] - df_all['aligned_path_orthogonal_arm_actual_low_costs']
    df_all['orthogonal_path_aligned_arm_actual_net_costs'] = df_all['orthogonal_path_aligned_arm_actual_high_costs'] - df_all['orthogonal_path_aligned_arm_actual_low_costs']
    df_all['orthogonal_path_orthogonal_arm_actual_net_costs'] = df_all['orthogonal_path_orthogonal_arm_actual_high_costs'] - df_all['orthogonal_path_orthogonal_arm_actual_low_costs']
    df_all['aligned_arm_actual_net_costs_diff'] = df_all['orthogonal_path_aligned_arm_actual_net_costs'] - df_all['aligned_path_aligned_arm_actual_net_costs']
    df_all['orthogonal_arm_actual_net_costs_diff'] = df_all['orthogonal_path_orthogonal_arm_actual_net_costs'] - df_all['aligned_path_orthogonal_arm_actual_net_costs']


    ## remove all non-choices?
    # df_all = df_all[df_all['path_chosen'].notna()]

    ## flip accuracy for expt 2 rewards
    if expt == 'expt_2_rewards':
        # df_all['chose_better_path'] = df_all.apply(
        #     lambda row: 1 if row['chose_better_path'] == 0 else 0 if row['chose_better_path'] == 1 else np.nan,
        #     axis=1
        # )
        df_all['better_path'] = df_all.apply(
            lambda row: 'a' if row['better_path'] == 'b' else 'b' if row['better_path'] == 'a' else np.nan,
            axis=1
        )
        assert len(df_all.loc[(df_all['path_chosen']==df_all['better_path']) & (df_all['chose_better_path']==0)]) == 0, 'Inconsistency in flipping better path accuracy'
        df_all['chose_better_path'] = df_all.apply(
            lambda row: 1 if row['path_chosen'] == row['better_path'] 
            else 0 if row['path_chosen'] != row['better_path']
            else np.nan,
            axis=1
        )
        df_all['CE_human_consistent'] = ~df_all['CE_human_consistent']

        df_all['task'] = 'rewards'
    else:
        df_all['task'] = 'costs'

    
    
    ### make observed_cost meaningful 

    ## how many no-cost squares did P choose?
    df_all['points'] = np.zeros_like(df_all['observed_cost']) + np.nan
    if expt == 'expt_2':
        df_all['points'] = N + df_all['observed_cost']

    ## how many costs (i.e. tips) did P earn?
    elif expt == 'expt_2_rewards':
        df_all['points'] = -df_all['observed_cost']

    ## regret
    df_all['regret'] = np.nan
    if expt == 'expt_2':
        df_all['regret'] = df_all.apply(
            lambda row: (N + row['path_A_actual_cost'] if (row['better_path']=='a') else
                 N + row['path_B_actual_cost'] if (row['better_path']=='b') else
                    np.nan) - row['points'], axis=1
        )
    elif expt == 'expt_2_rewards':
        df_all['regret'] = df_all.apply(
            lambda row: (-row['path_A_actual_cost'] if (row['better_path']=='a') else
                 -row['path_B_actual_cost'] if (row['better_path']=='b') else
                    np.nan) - row['points'], axis=1
        )


    ## last bit of cleaning of questionnaire data
    df_q = pd.DataFrame.from_dict(questionnaire)
    answers = ["extremely uncharacteristic of me", "somewhat uncharacteristic of me", "uncertain", "somewhat characteristic of me", "extremely characteristic of me"];
    for q in range(1, 18+1):
        df_q['NFC'+str(q)] = df_q['NFC'+str(q)].replace(answers, [1, 2, 3, 4, 5])
    df_q = df_q.replace('', np.nan)
    df_q = df_q.replace('nan', np.nan)
    df_q = df_q.replace('NaN', np.nan)
    df_q = df_q.replace('none', np.nan)
    df_q = df_q.replace('None', np.nan)
    reverse_items = [3, 4, 5, 7, 8, 9, 12, 16, 17]  # 1-indexed
    for i in reverse_items:
        col = f"NFC{i}"
        df_q[col] = 6 - df_q[col]  # reverse-score
    df_q['NFC_total'] = df_q[[f"NFC{i}" for i in range(1, 19)]].sum(axis=1)
    
    
    if expt =='expt_1':
        return df_all, df_q
    elif (expt =='expt_2') or (expt == 'expt_2_rewards'):
        return df_all, df_q, df_context_all, df_freetext
    elif expt =='expt_3':
        return df_all, df_q, df_freetext


## Assigns performance groups based on Leave-One-Out Cross-Validation.
def loocv_split(df, iv='city'):

    # List to store the processed chunks
    processed_chunks = []

    for held_out_var in df[iv].unique():
        
        # 1. Define Training Data )
        train_data = df[df[iv] != held_out_var]
        
        # 2. Calculate Mean Accuracy per Subject in the Training Set
        subject_performance = train_data.groupby('pid')['chose_better_path'].mean()
        
        # 3. Determine the Median Threshold from Training Data
        median_threshold = subject_performance.median()
        
        # 4. Identify 'Good' and 'Bad' subjects based on this threshold
        # Using >= ensures we handle the exact median case
        good_subjects = subject_performance[subject_performance >= median_threshold].index.tolist()
        
        # 5. Apply labels to the Test Data (The hold_out_city)
        # We create a copy of the slice to avoid SettingWithCopy warnings
        test_chunk = df[df[iv] == held_out_var].copy()
        
        # Create the dynamic group label
        test_chunk['loocv_split'] = np.where(
            test_chunk['pid'].isin(good_subjects), 
            'high', 
            'low'
        )
        
        # Store the threshold for reporting/checking later if needed
        test_chunk['cv_threshold'] = median_threshold
        
        processed_chunks.append(test_chunk)

    # Reassemble the dataframe
    full_df_labeled = pd.concat(processed_chunks).sort_values(['pid', 'city', 
                                                            #    'day',  ## uncomment this if expts 1-2
                                                               'trial'])
    
    return full_df_labeled



## get the difference between the distributions over total costs for the two paths, given raw samples
def path_distr_diff(samples_A, samples_B, metric='OT', one_sided=None):
    
    ### calculate metrics from samples
    
    ## Wasserstein/Optimal Transport Distance
    if metric == 'OT': 
        dist = wasserstein_distance(samples_A, samples_B)

    elif metric == 'p_sup':

        # Probability that A > B (with tie handling)
        diff = samples_B[None, :] - samples_A[:, None] ## reversed because negative values
        p_A_wins = np.mean(diff > 0)
        p_tie   = np.mean(diff == 0)    
        dist = p_A_wins + 0.5 * p_tie
        if one_sided == 1:  # Return P(B > A)
            dist = 1 - dist
    
    else:
        raise ValueError(f"Unknown metric: {metric}")

    return dist


## data-saving/dict stuff
data_keys = [
    'agent',
    'day',
    'grid',
    'trial',
    'start',
    'goal',
    'costs',
    'path_A',
    'path_B',
    'path_A_expected_cost',
    'path_B_expected_cost',
    'path_A_actual_cost',
    'path_B_actual_cost',
    'abstract_sequence_A',
    'abstract_sequence_B',
    'path_A_future_overlap',
    'path_B_future_overlap',
    'context_prior',
    'context_posterior',
    'optimal_costs',
    'actions',
    'CE_actions',
    'distr_diff',
    'optimal_actions',
    'total_cost',
    'total_optimal_cost',
    'action_score',
    'cost_ratio',
    'n_steps',
    'actual_trajectory',
    'optimal_trajectory',
    'observations',
    'discounted_costs',
    'total_discounted_cost',
    'discounted_optimal_costs',
    'total_discounted_optimal_cost',
    'expected_LD',
    'expected_KL',
    'Q_values',
    'choice_probs',
    'leaf_visits',
    'CE_Q_values',
]

## misc grid keys
grid_keys = [
    # 'grid',
    # 'env',
    'p_costs',
    'path_states',
    'path_actions',
    'starts',
    'goals',
    'context',
    'p0_overlaps'
]