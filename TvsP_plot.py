import numpy as np
from utils.segmentationTools import *
import matplotlib.pyplot as plt
import os
from ploting.ploting import *
import pandas as pd
import os
from simulation.optimization import calc_p_tumor
from simulation.optimization import objfun
from scipy.optimize import minimize_scalar

def calc_p_tumor(p, q, N): ### recursive solution starting from the smallest elementos and growing setting the previous solution
    return np.log((1-p)) + (N-1) * np.log(q + (1-q)*(1-p))

def objfun(p, noTumorProb, q, N):
    return (calc_p_tumor(p, q, N) - np.log(noTumorProb))**2

numberOfVoxels = 75735

metrics = ['relativeVolume']
df_model = pd.DataFrame([], columns=['voxelVolume', 'numberOfVoxels', 'q', 'p'])

T_sampled = np.logspace(np.log10(2/numberOfVoxels), np.log10(1e4), 30)
ax, fig = plt.subplots()
p_shellList = 1-np.logspace(np.log10(1e-3),np.log10(1-1e-3),4)

for p_shell in p_shellList:
    voxelProb = []
    q_list=[]
    for T in T_sampled:
        q = 1 - 1/(T*numberOfVoxels)
        q_list.append(q)
        print('Correlation', q)
        df = pd.DataFrame()
        opt = minimize_scalar(objfun,args= ((1 - p_shell), q, numberOfVoxels),tol=1e-10)
        p = opt.x
        voxelProb.append(p)
    minp = 1-(1-p_shell)**(1/numberOfVoxels)
    maxp = 1-(1-p_shell)
    plt.plot(T_sampled, (np.array(voxelProb)-minp)/(maxp-minp), 'o-', label='$P_0 = '+f'{1-p_shell:.3}'+'$')

    
    
plt.ylabel('$p_{norm}$', fontdict={'size': 16})
plt.xlabel('T(q,N)', fontdict={'size': 16})
plt.text(1e-4, 0.05, 'Uncorrelated', ha='center',fontdict={'size': 16})
plt.text(1e3, 0.9, 'Correlated', ha='center',fontdict={'size': 16})
plt.xscale('log')
plt.legend()
plt.savefig(os.path.join('plots', 'TvsP_normalized.png'), bbox_inches='tight', pad_inches=0.1)
    