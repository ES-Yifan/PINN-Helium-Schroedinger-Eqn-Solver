import torch
from experiment import quick_start, run_experiment
from loss_functions import LossSystem
from configs import Config

#import os
#os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
#torch.use_deterministic_algorithms(True)

torch.set_default_dtype(torch.float64)



if __name__ == "__main__":

    #run_experiment(Config(state_cfg = ("He", "1", "s", "^1"), steps = 2000))
    #run_experiment(Config(state_cfg = ("He", "2", "p", "^1"), steps = 2000))
    #run_experiment(Config(state_cfg = ("He", "3", "d", "^3"), steps = 800, loss_function=LossSystem.rayleigh_loss, core_prob= 0.5))
    #run_experiment(Config(state_cfg = ("He", "2", "s", "^1"), steps = 800, loss_function=LossSystem.rayleigh_loss, core_prob= 0.5))
    """    quick_start(state_cfg = ("He", "6", "f", "^1"), 
                steps = 1600, 
                init_E_adaptivity = True,
                ortho_puni_adaptivity=0.05, core_prob=0.5, 
                save_plot=True, 
                show_plot=False)"""
    quick_start(state_cfg = ("He", "5", "d", "^3"), 
            steps = 1600, 
            init_E_adaptivity = False,
            ortho_puni_adaptivity=False, core_prob=0.5, 
            save_plot=True, 
            show_plot=False)
    quick_start(state_cfg = ("He", "3", "s", "^1"), 
                steps = 1600, 
                init_E_adaptivity = False,
                ortho_puni_adaptivity=True, core_prob=0.5, 
                save_plot=True, 
                show_plot=False)
    quick_start(state_cfg = ("He", "3", "s", "^3"), 
                steps = 1600, 
                init_E_adaptivity = False,
                ortho_puni_adaptivity=False, 
                core_prob=0.5, 
                save_plot=True, 
                show_plot=False)
    quick_start(state_cfg = ("He", "4", "p", "^1"), 
                steps = 1600, 
                init_E_adaptivity = False,
                ortho_puni_adaptivity=False, 
                core_prob=0.5, 
                save_plot=True, 
                show_plot=False)
