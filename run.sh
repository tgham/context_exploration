#!/bin/bash -l

#SBATCH -J context_exploration
#SBATCH -D /home/tgraham/context_exploration/

#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --partition=compute
#SBATCH --mail-type=ALL
#SBATCH --mail-user=thomas.graham@tuebingen.mpg.de


# micromamba activate chickpeas
# srun python -u ./expt_optimisation.py 
# srun python -u ./generate_seqs.py 
# srun python -u ./bandit_expt.py 
# srun python -u ./gittins_expt.py --n_sims 100 --n_workers 50 --n_alphas 20 --n_samples 500000
# srun python -u ./bandit_single_search.py --n_sims 100 --n_workers 100 --max_beta 8 --n_samples 1000000 --exploration_constant 3.01

## 2step
# micromamba activate sbi_env
# srun python -u ./SBI/hpc/tesbi.py --stage all --density nsf --n_samples 30000 --n1_pre 50000 --n2 0
# srun python -u ./SBI/hpc/tesbi.py --stage pretrain --n_samples 10000 --n1_pre 30000 --n2 0
# srun python -u ./SBI/hpc/tesbi.py --stage snpe --density nsf --n_samples 10000 --n1_pre 30000 --n2 0
# srun python -u ./SBI/hpc/tesbi.py --stage recover --density nsf --n_samples 10000 --n1_pre 30000 --n2 0
# srun python -u ./SBI/hpc/tesbi.py --stage posterior --n_samples 10001 --n1_pre 30000 --n2 0
# srun python -u ./SBI/hpc/tesbi.py --stage ppc --n_samples 10001 --n1_pre 30000 --n2 0

## e2e
micromamba activate sbi_env
srun python -u ./SBI/hpc/tesbi_e2e.py --stage all --n_sims 50000 --n_samples 40000 --extend_from 25000
# srun python -u ./SBI/hpc/tesbi_e2e.py --stage train --n_sims   50000 --n_samples 15000
# srun python -u ./SBI/hpc/tesbi_e2e.py --stage recover --n_sims 50000 --n_samples 15000
# srun python -u ./SBI/hpc/tesbi_e2e.py --stage posterior --n_sims 50000 --n_samples 15000
# srun python -u ./SBI/hpc/tesbi_e2e.py --stage ppc --n_sims 50000 --n_samples 15000