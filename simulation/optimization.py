import numpy as np
import matplotlib.pyplot as plt
import random
import math
from scipy.optimize import minimize_scalar
from utils.segmentationTools import *
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os
import copy as cp
from scipy.optimize import fsolve
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from ploting.ploting import *
from models.shellsModel import Gaussian
import SimpleITK as sitk
from utils.image_utils import SaveImage
import scipy.ndimage as ndi
import pandas as pd
from skimage import measure
import itertools
import ctypes
import time
import sys
import os
from scipy.interpolate import LinearNDInterpolator
from scipy.interpolate import interp1d


def iterativeSolution(p_shell0, q, N):
    guess = p_shell0
    for n in range(1, N+1):
        guess = fsolve(func, guess, args = (p_shell0, q, n))
    # print(func(guess, p_shell0, q, N))
    return guess

def func(p, p_shell0, q, N):
    return calc_p_tumor(p, q, N) - p_shell0

def calc_p_tumor(p, q, N): ### recursive solution starting from the smallest elementos and growing setting the previous solution
    return np.log((1-p)) + (N-1) * np.log(q + (1-q)*(1-p))

def objfun(p, noTumorProb, q, N):
    return (calc_p_tumor(p, q, N) - np.log(noTumorProb))**2


def findVoxelWiseProbability(shellModel, q, discretizationSteps):
    p_shell = np.linspace(0, np.max(shellModel[shellModel<1]), discretizationSteps + 1)
    voxelWiseProbability = np.zeros(shellModel.shape)
    p = []
    for i in range(len(p_shell)-1):
        shell = np.logical_and(shellModel > p_shell[i], shellModel <= p_shell[i+1])
        p.append(iterativeSolution((1 - p_shell[i+1]) / (1 - p_shell[i]), q, np.sum(shell))[0])
        voxelWiseProbability[shell] = p[-1] 
    return voxelWiseProbability, p , p_shell

def findVoxelWiseProbabilityOpt(p_shell_volume, F, discretizationSteps, tolerance = 1e-3):
    p_shell = np.linspace(0, np.max(p_shell_volume[p_shell_volume<1]), discretizationSteps + 1)
    voxelWiseProbability = np.zeros(p_shell_volume.shape)
    voxelWiseProbability[p_shell_volume==1] = 1
    p = []
    q = []
    for i in range(len(p_shell)-1):
        shell = np.logical_and(p_shell_volume > p_shell[i], p_shell_volume <= p_shell[i+1])
        # print(f"Number of voxels in shell {i}", np.sum(shell))
        nElements = np.sum(shell)
        q_estimated = 1 - 1 / (nElements*F) if 1 - 1 / (nElements*F) > 0 else 0
        q.append(q_estimated)
        # q.append(1 )
        p.append(minimize_scalar(objfun,args= ((1 - p_shell[i+1]) / (1 - p_shell[i]), q[-1], nElements),tol=1e-10).x)
        voxelWiseProbability[shell] = p[-1]
        calculatedPShell = 1 - np.exp(calc_p_tumor(p[-1],q[-1],np.sum(shell))) 
        assert (np.abs(calculatedPShell - p_shell[i+1]) < tolerance, 'Error in finding p. The value of the calculated p_shell does not match the real value')
    return voxelWiseProbability, p, q, p_shell


def findMarginalProbabilityDifferentRadius(distances_volume, p_shell, F, discretizationSteps = 30):
    distances = np.linspace(np.quantile(distances_volume[distances_volume!=0], 0.05), np.max(distances_volume), discretizationSteps + 1)
    p = []
    q_list = []
    for i in range(len(distances)):
        space = np.logical_and(distances_volume > 0, distances_volume <= distances[i])
        nElements = np.sum(space)
        q = (1 - 1 / (nElements*F))
        p.append(minimize_scalar(objfun,args= (1 - p_shell, q, nElements),tol=1e-10).x)
        q_list.append(q)
    q_list = np.array(q_list)  
    if len(q_list>0) == 0:
        print('No q values positive found')
        sys.exit()
    minDist = np.min(distances[q_list>0]) if len(distances[q_list<0]) > 0 else 0
    p = np.array(p)
    return interp1d(distances[q_list > 0], p[q_list > 0], kind='linear', fill_value='extrapolate'), minDist
    # return CubicSpline(distances, p, extrapolate = True)