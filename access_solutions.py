import numpy as np
from clustering_pipeline import *
from solution_plotting import *
import pandas as pd
import os
import warnings
warnings.filterwarnings("ignore", category=FutureWarning) 

# select here which dataset to use (1 line needs to be commented)
datasetName = "snack"
#datasetName = "care75"
myEnv = "/HMM/myHMMenv/code"

# Variable specifies the number of the solution that needs to be shown
nSolution = 0

pp=os.listdir("/Users/maricruz/Code/HMM/myHMMenv/code/raw_data/snack/solutions/solution_indiv")
    

# Variable specifies folder where data is
root_folder = os.path.join(os.getcwd() + myEnv + "/raw_data/" + datasetName)

# Variable specifies which solution folder will be used (SNACk, Care75+ or else)
solution_folder= os.path.join(root_folder + "/solutions", "solution_indiv")

# data is the dataset timepoints????
#data = "raw_folder\\" + datasetName + "\\data"
data = os.path.join(root_folder, "data")

# extra is deaths and exits information
#extra = "raw_folder\\" + datasetName + "\\extra"
extra = os.path.join(root_folder, "extra")

# output folder where this solution will be 'output'
output_folder = root_folder


# LOADS THE DATA AND OUTPUTS THE SANKEYS AND OTHER PLOTS
print("Loading solution folder ", solution_folder)
dataset = load_solution_folder(solution_folder)

# for i in range(len(dataset) - 1):
#     print("Starting generation of plots (Sankeys and rest) for solution ", i, " name: ", str(dataset.iloc[i].name))
#     plot_sanks_and_rest(dataset.iloc[i], data, extra, output_folder + "_" + str(dataset.iloc[i].name), ver=2)
#     print("Finalised generation of plots (Sankeys and rest) for solution ", i, " name: ", str(dataset.iloc[i].name))

# double-check what happens with solution 1826  (did it finish when MC stopped this script?)

print(dataset.iloc[i].name)

for i in range(1827, len(dataset) - 1):
    print("Starting generation of plots (Sankeys and rest) for solution ", i, " name: ", str(dataset.iloc[i].name))
    plot_sanks_and_rest(dataset.iloc[i], data, extra, output_folder + "_" + str(dataset.iloc[i].name), ver=2)
    print("Finalised generation of plots (Sankeys and rest) for solution ", i, " name: ", str(dataset.iloc[i].name))
