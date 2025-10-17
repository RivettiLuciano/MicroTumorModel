from skopt import gp_minimize
import numpy as np
from simulation.generateSamples import sample_P_shell_Cu
from scipy.stats import rv_histogram
import matplotlib.pyplot as plt
import pandas as pd
from skopt.callbacks import VerboseCallback
from skopt.utils import use_named_args
import copy

class Optimizer():
    def __init__(self, q, distance, numberOfsamples, numberOfLayers, p_shellInterpolated, upperOptBound = 1e-4, algorithm = 'sampleKernelNotBack', upperBound = None, lowerBound = None):
        self.q = q
        self.distance = distance
        self.numberOfsamples = numberOfsamples
        self.numberOfLayers = numberOfLayers
        self.p_shellInterpolated = p_shellInterpolated
        maxSimDist = np.max(distance)
        self.getLayers(maxSimDist)
        self.calculateBounds()
        self.algorithm = algorithm  
        self.upperOptBound = upperOptBound
        if upperBound is not None:
            self.bounds[:,1] = upperBound
        if lowerBound is not None:
            self.bounds[:,0] = lowerBound
        
    def getLayers(self, maxDistance):
        dist = np.linspace(0, maxDistance, 100)
        p_shell = self.p_shellInterpolated(dist)
        prob_bounds = np.linspace(np.min(p_shell), np.max(p_shell), self.numberOfLayers + 1)
        self.dist_to_shells = np.interp(prob_bounds, p_shell[::-1], dist[::-1])[::-1] + 1e-6
        self.layers = -1 * np.ones(self.distance.shape)
        self.voxelsInLayer = np.zeros(self.numberOfLayers)
        # Assign averaged layer values
        init_p = []
        for i in range(self.numberOfLayers):
            # Mask for the current layer
            mask = (self.distance >= self.dist_to_shells[i]) & (self.distance < self.dist_to_shells[i + 1])
            self.voxelsInLayer[i] = np.sum(mask)
            self.layers[mask] = i
            init_p.append(np.mean(p_shell[(dist>=self.dist_to_shells[i]) & (dist<self.dist_to_shells[i+1])]))
        self.p = init_p
    
    def calculateBounds(self):
        self.bounds = []
        layers = np.arange(self.numberOfLayers)[::-1]
        for i in layers:
            sizeLayer = np.sum(self.layers==i)
            base = (1 - self.p_shellInterpolated(self.dist_to_shells[i])) / (1 - self.p_shellInterpolated(self.dist_to_shells[i+1]))
            base = max(base, 0)
            if sizeLayer == 0:
                self.bounds.append((0, 0))
            else:
                min_shu = 1 - base ** (1 / sizeLayer)
                self.bounds.append((min_shu, self.p_shellInterpolated(self.dist_to_shells[i])))
        self.bounds = np.array(self.bounds)[::-1]
    
    # def parametrizeP(self,param, index, min_p):
    #     return self.bounds[index,1] * param + (1 - param) * max(self.bounds[index,0],min_p)
    
    # def parametrizeP(self,param, index, min_p):
        # return max(self.bounds[index,1] * param + (1 - param) * self.bounds[index,0], min_p)
    
    def parametrizeP(self,param, index, min_p):
        return self.bounds[index,1] * param + (1 - param) * self.bounds[index,0]
    
    def calculateProb(self, params):
        if len(params) == 1:
            params = params*self.numberOfLayers

        p = [self.parametrizeP(params[-1], -1, 0)]
        for i in range(1,len(params)):
            index = -1 * (i+1)
            p.append(self.parametrizeP(params[index], index, p[i-1]))
        return np.array(p)[::-1]
        
    def inverseCalculateProb(self, prob):
        prob = prob[::-1]  # Reverse order to match original params
        num_layers = len(prob)
        params = np.zeros(num_layers)
        
        for i in range(num_layers):
            index = -1 * (i + 1)  # Match how params were indexed in calculateProb
            
            denom = self.bounds[index,1] - self.bounds[index,0]
            if denom == 0:
                params[i] = 0  # Avoid division by zero
            else:
                params[i] = (prob[i] - self.bounds[index,0]) / denom
                params[i] = max(0, min(1, params[i]))  # Keep within [0,1]

        return params[::-1]  # Reverse order to match original params    
        
    def simulateDistribution(self, p):
        p_array = self.init_p_array(p)
        distance_sample = sample_P_shell_Cu(p_array, self.q, self.distance, self.numberOfsamples, self.algorithm)
        x, predDist = self.getCumulativeDistribution(distance_sample)
        return x, predDist
    

    def plotInfiltrationDistribution(self, params, path, prob = False):
        # Get default color cycle
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

        # Assign the first two colors to variables
        blue = colors[0]   # Default blue
        orange = colors[1] # Default orange
        
        fig, ax = plt.subplots()
        if prob:
            p = params
        else:
            p = self.calculateProb(params)
        x, ccdf = self.simulateDistribution(p)
        # Default scatter size in Matplotlib
        default_scatter_size = plt.rcParams['lines.markersize'] ** 2

        ax.plot(x, ccdf, '.-', label='$\mu_i$', color=blue, markersize = 2 * default_scatter_size ** 0.5)
        ax.scatter(x, self.p_shellInterpolated(x), color=orange, label = '$w_i$', s = default_scatter_size)
        x_spaced = np.linspace(0, self.dist_to_shells[-1], 100)
        ax.plot(x_spaced, self.p_shellInterpolated(x_spaced), color=orange, label = '$w(r)$')

        # Compute cost function for title
        cost = self.function(ccdf - self.p_shellInterpolated(x))
        print(f'Cost function: {cost:.5f}')
        # ax.set_title(f'Cost function: {cost:.5f}')
        ax.set_ylabel('Probability')
        ax.set_xlabel('Distance to GTV (mm)')
        colors = ['#E8F5E9', '#FFEBEE']  # Light green & light red (you can modify these)
        for i in range(len(self.dist_to_shells) - 1):
            ax.axvspan(self.dist_to_shells[i], self.dist_to_shells[i+1], color=colors[i % 2], alpha=0.5)

        ax.legend()
        fig.savefig(path, bbox_inches='tight', pad_inches=0)
        plt.clf()

    def calculateDifference(self, params):
        p = self.calculateProb(params)
        x, predDist = self.simulateDistribution(p)
        goldstdDist = self.p_shellInterpolated(x)
        return x, predDist - goldstdDist
    
    def function(self,diff):
        return 1/2*(np.max((diff)**2) + np.mean((diff)**2))
        
    def costFunction(self, params):
        _, diff = self.calculateDifference(params)
        result = self.function(diff)
        # print("Cost function value:", result)
        # print("Params: {} Cost function value: {}".format(params,result))
        return result
    
    def stop_early(self, res):
        min_fval = min(res.func_vals)  # Get the best function value so far
        # print(f"parameters: {res.x_iters[-1]}")
        if min_fval < self.upperOptBound:  # Change this threshold as needed
            print(f"Stopping early: minimum function value {min_fval} reached.")
            return True
        return False
    
    # def verbose(self, res):
        # res.iter
    
    def optimize(self, calls, singleParameter = False, x0 = None, y0 = None):
        bounds = [(0.0,1.0)] * self.numberOfLayers # It is important to set good bounds to get a proper solution
        
        if singleParameter:
            bounds = [(0.0,1.0)]
        
        res = gp_minimize(self.costFunction, bounds, acq_func="gp_hedge", n_calls=calls, x0=x0, callback=[self.stop_early, VerboseCallback(10)])
        return res
    
    def updateParams(self, params, diff, bool):
        grad = np.zeros(len(params))
        for i in range(len(params)):
            if bool[i]:
                continue
            
            if diff[i] > 0:
                params[i] = params[i]/2.0
            if diff[i] < 0:
                params[i] = min(params[i] * 2.0, 1)
        return params
        
    
    def optimizeWithGrad(self, iterations):
        paramsList = []
        costValuesList = []
        params = np.array([1.0] * self.numberOfLayers)
        previousDiff= np.zeros(self.numberOfLayers)
        previousParams=np.zeros(self.numberOfLayers)
        for i in range(iterations):
            x, diff = self.calculateDifference(params)
            p = self.calculateProb(params)
            # self.plotopt(x, diff + self.p_shellInterpolated(x), p, f'/home/luciano/ResearchData/DataSets/TumorInfiltration/Simulations/Breast/opt/iteration_{i+1}.png')
            diff = diff[:-1]
            bool = np.logical_and(diff * previousDiff < 0, (params - previousParams)!=0) ### Changed sign
            buffPreviousParams = copy.deepcopy(params)
            if np.sum(bool) > 0:
                grad = diff[bool] / (diff[bool] - previousDiff[bool])
                params[bool] -= (params - previousParams)[bool] * grad
            costValuesList.append(self.function(diff))
            
            # print(f'Iteration {i+1} Cost function: {costValuesList[-1]}')
            # if costFunction < bestCostFunction:
            #     bestCostFunction = costFunction
            #     bestParams = params
            # if costFunction < 1e-5:
            #     break
            
            previousDiff = copy.deepcopy(diff)
            previousParams = copy.deepcopy(params)
            previousParams[bool] = copy.deepcopy(buffPreviousParams[bool])
            paramsList.append(copy.deepcopy(params))
            params = self.updateParams(params, diff, bool)
        
        args = np.argsort(costValuesList)
        paramsList = [list(paramsList[i]) for i in args]
        costValuesList = [float(costValuesList[i]) for i in args]
        return paramsList, costValuesList
    
    def plotopt(self, x, ccdf, p, path):
        fig, ax = plt.subplots()
        ax.plot(x, ccdf, '.-', label='Simulated CCDF')
        ax.scatter(x, self.p_shellInterpolated(x), label='Interpolated Data')
        x_spaced = np.linspace(0, self.dist_to_shells[-1], 100)
        ax.plot(x_spaced, self.p_shellInterpolated(x_spaced), label='Interpolated Curve')
        ax.set_xlabel(str(p))
        # Compute cost function for title
        cost = self.function(ccdf - self.p_shellInterpolated(x))
        ax.set_title(f'Cost function: {cost:.5f}')

        colors = ['#E8F5E9', '#FFEBEE']  # Light green & light red (you can modify these)
        for i in range(len(self.dist_to_shells) - 1):
            ax.axvspan(self.dist_to_shells[i], self.dist_to_shells[i+1], color=colors[i % 2], alpha=0.5)

        fig.savefig(path, bbox_inches='tight', pad_inches=0)
        plt.clf()
    
    
    def init_p_array(self,params):
        p_array = np.zeros(self.distance.shape)
        for i in range(len(params)):
            p_array[self.layers==i] = params[i]
        return p_array
    
    def getCumulativeDistribution(self, data):
        bin_edges = np.linspace(0, self.dist_to_shells[-1], 100)
        hist, _ = np.histogram(data[data!=0], bins=bin_edges, density=True)
        P0 = np.sum(data==0)/len(data)
        pdf = rv_histogram((hist, bin_edges))
        cdf = pdf.cdf(self.dist_to_shells)
        P_x_gt_r = 1 - cdf
        return self.dist_to_shells, P_x_gt_r * (1-P0)
    
    

class OptimizeMultiple_q(Optimizer):
    def __init__(self, q_list, distance, numberOfsamples, numberOfLayers, p_shellInterpolated, upperOptBound, algorithm = 'sampleKernelNotBack', upperBound=None, lowerBound=None):
        super().__init__(q_list[0], distance, numberOfsamples, numberOfLayers, p_shellInterpolated, upperOptBound, algorithm, upperBound, lowerBound)
        self.q_list = np.sort(q_list)[::-1]
        self.df_opt = None
        self.x0 = None
    
    def initializeBoundsAndX0(self, calls, fracFirstSearch):
        # if self.algorithm == 'sampleKernelNotBack':
        #     self.calculateMinBoundsq1()
        # else:
        res = self.optimize(calls, singleParameter=True)
        p = self.calculateProb(res.x)
        self.bounds[:,1] = ((self.bounds[:,1] - p) * fracFirstSearch) + p
        self.x0 = [res.x[0]]*self.numberOfLayers
        
    def initializeBoundsAndX0WithProb(self, prob):
        self.bounds[:,1] = prob
        self.x0 = [0.99]*self.numberOfLayers
        
    def optimizeMultiple_q(self, calls):
        self.opt_p = []
        self.costValues = []
        q_list = self.q_list.tolist()
        if 0 in self.q_list:
            q_list.remove(0)
            
        for i, q in enumerate(q_list):
            print(f'Optimizing for q = {q}\n')
            self.q = q
            self.calculateBounds()
            print('Initializing x0...')
            x0, y0 = self.optimizeWithGrad(calls//3)
            
            bool = np.array(y0)<9.9e-3
            if np.sum(bool) == 0:
                print('All points are above the threshold')
                continue
            
            p0 = [self.calculateProb(x0[i]) for i in range(len(x0)) if bool[i]]
            # print(p0, y0)
            
            p_max = np.max(p0, axis=0)
            p_min = np.min(p0, axis=0)
            
            self.bounds[:,1] = p_max
            self.bounds[:,0] = p_min
            
            new_x0 = [list(self.inverseCalculateProb(p)) for p in p0]
            y0 = [y0[i] for i in range(len(y0)) if bool[i]]
            # print('new p0:', [self.calculateProb(p) for p in new_x0])
            print(self.bounds)
            print(y0)
            # self.initializeBoundsAndX0WithProb(p)
            # print(self.bounds)
            res = self.optimize(calls, x0=new_x0, y0=y0)
            p = self.calculateProb(res.x)
            self.opt_p.append(p)
            self.costValues.append(res.fun)
            print('p_opt:', p)
            print('The cost function value is:', res.fun)
            print()
        
        if 0 in self.q_list:
            self.calculateBounds()
            self.opt_p.append(self.bounds[:,0])
            self.costValues.append(self.costFunction([0]*self.numberOfLayers))
        
        return self.opt_p, self.costValues
    
    def getOptDataFrame(self):
        columns = np.arange(1, self.numberOfLayers+1)
        self.df_opt = pd.DataFrame(self.opt_p, columns=columns, index=self.q_list)
        return self.df_opt
    
    def saveOptDataFrame(self, path):
        if self.df_opt is None:
            self.getOptDataFrame()
        self.df_opt.to_csv(path)
        
    def plotProb(self, path):
        fig, ax = plt.subplots()
        for i in range(self.numberOfLayers):
            values = self.df_opt.iloc[:,i]
            num = '{'+str(i+1)+'}'
            ax.plot(1 - self.q_list, values, '.-',label=f'$p_{num}$')
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax.set_xscale('log')
        ax.invert_xaxis()
        ax.set_xlabel('q')
        ax.set_ylabel('Marginal probability')
        ax.set_xticklabels([f'{1 - tick}' for tick in ax.get_xticks()])
        ax.set_yscale('log')
        fig.savefig(path, bbox_inches='tight', pad_inches=0)
        plt.clf()    
    
# def getCumulativeDistribution(data, binSize):
# # Step 1: Create a histogram to estimate the PDF
# bin_edges = np.linspace(0, np.max(data), binSize)
# hist, _ = np.histogram(data[data!=0], bins=bin_edges, density=True)
# P0 = np.sum(data==0)/len(data)
# # Step 2: Create a PDF from the histogram
# pdf = rv_histogram((hist, bin_edges))

# # Step 3: Compute the CDF
# cdf = pdf.cdf(bin_edges)

# # Step 4: Calculate P(x > r) for every r
# P_x_gt_r = 1 - cdf
# return bin_edges, P_x_gt_r * (1-P0)

# def plot(array,interpolatedFunction, binSize, path):
# fig, ax = plt.subplots()

# x, ccdf = getCumulativeDistribution(array, binSize)

# ax.plot(x, ccdf)

# x_spaced = np.linspace(0, np.max(x), 100)
# ax.plot(x_spaced, interpolatedFunction(x_spaced))

# fig.savefig(path, bbox_inches='tight', pad_inches=0)
# plt.clf()
