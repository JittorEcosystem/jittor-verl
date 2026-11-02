"""Fixed VERL component scenarios; these do not claim full trainer coverage."""
from _ecosystem_verl_cases import ppo_gae_vanilla, distillation_k3
CASES = {'verl_ppo_gae_vanilla': (ppo_gae_vanilla, ('verl','numpy','transformers','ray','tensordict')),
         'verl_distillation_k3': (distillation_k3, ('verl','numpy','transformers','ray','tensordict'))}
