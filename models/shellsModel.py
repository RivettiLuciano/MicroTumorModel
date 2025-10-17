from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial import cKDTree
from scipy import special
from scipy.optimize import fsolve
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
import numpy as np
import scipy.stats as stats
import copy
import SimpleITK as sitk
from skimage.morphology import disk
import matplotlib.pyplot as plt
from scipy.optimize import minimize



def truncatedGaussianPDF(x, mu, sigma):
    return np.sqrt(2/np.pi) * 1 / (sigma * (special.erf(mu / (np.sqrt(2) * sigma)) + 1)) * np.exp(-0.5 * ((x-mu) / sigma)**2) if x>=0 else 0

def calculateTruncatedGaussianPDF(x, mu, sigma):
    if isinstance(x, (int, float)):
        return truncatedGaussianPDF(x, mu, sigma)
    elif isinstance(x, np.ndarray) or isinstance(x, list):
        return np.array([truncatedGaussianPDF(xi, mu, sigma) for xi in x])

def calculateP_shellTruncatedGaussian(x, mu, sigma):
    if isinstance(x, (int, float)):
        return quad(calculateTruncatedGaussianPDF, x, np.inf, args=(mu,sigma))[0]
    elif isinstance(x, np.ndarray) or isinstance(x, list):
        return np.array([quad(calculateTruncatedGaussianPDF, xi, np.inf, args=(mu,sigma))[0] for xi in x])    


class ShellModel():
    def __init__(self, extention_mm, mode = 'all') -> None:
        self.extention_mm = extention_mm
        self.mode = mode
        
    def pdf(self):
        return None
    
    def sample(self):
        return None

    def initializeProbabilityFunction(self, normalize = 1):
        maxSample = self.extention_mm
        samples = np.linspace(0,maxSample, 100)
        probability = np.array([quad(self.pdf, x, np.inf)[0] for x in samples]) * normalize
        self.probabilityInterpolated = CubicSpline(np.ravel(samples), probability)
    
    def calculateMarginalProbabilityFunction(self, radialMarginal):
        maxSample = self.extention_mm
        radius = np.linspace(0,maxSample, 100)
        marginalP = np.array([quad(lambda x: self.pdf(x) * radialMarginal(x), x, self.extention_mm * 2)[0] for x in radius]) ### Avoid integrating to infinity because of radialMarginal function
        self.marginalProbability = CubicSpline(np.ravel(radius), marginalP)
    
    def initializeProbabilityFunctionWithFunction(self, function):
        self.probabilityInterpolated = function
        
    def probability(self,d_mm):
        prob = self.probabilityInterpolated(d_mm)
        return prob

    def plotPshellProbability(self,outputDir):
        d_mm = np.linspace(0, self.extention_mm, 100)
        prob = self.probabilityInterpolated(d_mm)
        plt.plot(d_mm, prob)
        plt.xlabel('Distance (mm)')
        plt.ylabel('$P_{shell}$')
        plt.savefig(f'{outputDir}/p_shell.png')
        plt.close()

    def plotMarginalProbability(self,outputDir):
        d_mm = np.linspace(0, self.extention_mm, 100)
        prob = self.marginalProbability(d_mm)
        plt.plot(d_mm, prob)
        plt.xlabel('Distance (mm)')
        plt.ylabel('Marginal Probability p')
        plt.savefig(f'{outputDir}/p_marginal.png')
        plt.close()

    def plotPDF(self,outputDir):
        d_mm = np.linspace(0, self.extention_mm, 100)
        prob = [self.pdf(x) for x in d_mm]
        plt.plot(d_mm, prob)
        plt.xlabel('Distance (mm)')
        plt.ylabel('PDF of the distance to lesions')
        plt.savefig(f'{outputDir}/pdf.png')
        plt.close()

    def __call__(self, image, space = None):
        dim = len(image.GetSize())
        imageArray = np.transpose(sitk.GetArrayFromImage(image))
        segmentationArray = copy.deepcopy(imageArray)
        distance = np.zeros(imageArray.shape)
        spacing_mm = image.GetSpacing()
        normFactor = quad(self.pdf, min(spacing_mm), np.inf)[0] ### Makes the closest voxel to have probability 1
        segmentationArray = segmentationArray.astype(float)
        iterations = self.extention_mm / np.min(spacing_mm) ### Decrease for speed
        # kernel = disk(iterations)
        kernel = np.ones([3]*dim)
        erosion = binary_erosion(segmentationArray)
        # dilation = binary_dilation(segmentationArray, structure = kernel)
        surface = erosion - segmentationArray
        if space is None:
            dilation = binary_dilation(segmentationArray, structure = kernel, iterations = int(np.ceil(iterations)))
            space = dilation - segmentationArray
        surface_coordinates = np.argwhere(surface)
        kdtree = cKDTree(surface_coordinates)
        for voxel_index in np.argwhere(space):
            d, nearest_neighbor_index = kdtree.query(voxel_index, workers = 5)
            d_mm = np.linalg.norm((voxel_index - surface_coordinates[nearest_neighbor_index]) * spacing_mm)
            segmentationArray[tuple(voxel_index)] = self.probability(d_mm) / normFactor
            distance[tuple(voxel_index)] = d_mm
        if self.mode == 'infiltration':
            segmentationArray -= imageArray
        
        distance[distance > self.extention_mm] = 0
        # segmentationArray[distance==0] = 0
        return segmentationArray, distance

class Gaussian(ShellModel):
    def __init__(self, mean_mm, distanceToConfidence_mm, confidence, extention_mm, normalize = 1, mode = 'all') -> None:
        super().__init__(extention_mm, mode)
        self.distance_mm = distanceToConfidence_mm
        self.confidence = confidence
        self.mean_mm = mean_mm
        self.findSigma()
        self.initializeProbabilityFunction(normalize)
    
    def boundaryCondition(self, sigma):
        term1 = special.erf(self.mean_mm / (np.sqrt(2) * sigma))
        term2 = special.erf((self.distance_mm - self.mean_mm) / (np.sqrt(2) * sigma))
        return self.confidence * (term1 + 1) - term1 - term2

    def findSigma(self):
        sigma0 = (self.distance_mm - self.mean_mm) / 2
        self.std_mm = fsolve(self.boundaryCondition, sigma0)

    def pdf(self,x):
        return truncatedGaussianPDF(x, self.mean_mm, self.std_mm)

    def sample(self):
        a = (0 - self.mean_mm) / self.std_mm
        b = np.inf
        samples = 1
        return stats.truncnorm.rvs(a, b, loc=self.mean_mm, scale=self.std_mm, size=samples)[0]

def objectiveFunction(params, distances, p_shell):
    mu, sigma = params
    pShellEstimated = np.array([calculateP_shellTruncatedGaussian(x, mu, sigma) for x in distances])
    return np.linalg.norm(pShellEstimated - p_shell)

class GaussianFromP_shell(ShellModel):
    def __init__(self, distances, p_shell, mu_guess= None, sigma_guess = None, mode = 'all') -> None:
        super().__init__(np.max(distances), mode)
        
        if not mu_guess:
            mu_guess = 0
        if not sigma_guess:
            sigma_guess = np.max(distances) / 3
            
        initial_guess = [mu_guess, sigma_guess]
        result = minimize(objectiveFunction, initial_guess, args=(distances,p_shell))
        self.mean_mm = result.x[0]
        self.std_mm = result.x[1]
        self.reportedDistance = distances
        self.reportedP_shell = p_shell
        self.initializeProbabilityFunction()
        print('Estimated mean:', self.mean_mm, 'Estimated sigma:', self.std_mm)
        
    def pdf(self,x):
        return calculateTruncatedGaussianPDF(x, self.mean_mm, self.std_mm)
    
    def sample(self):
        a = (0 - self.mean_mm) / self.std_mm
        b = np.inf
        samples = 1
        return stats.truncnorm.rvs(a, b, loc=self.mean_mm, scale=self.std_mm, size=samples)[0]

    def plotP_shellFit(self,outputDir):
        d_mm = np.linspace(0, np.max(self.reportedDistance), 100)
        prob = calculateP_shellTruncatedGaussian(d_mm, self.mean_mm, self.std_mm)
        plt.plot(d_mm, prob, label = 'Estimated')
        plt.plot(self.reportedDistance, self.reportedP_shell, 'o', label = 'Reported')
        plt.xlabel('Distance (mm)')
        plt.ylabel('$P_{shell}$')
        plt.legend()
        plt.savefig(f'{outputDir}/p_shellEstimated.png')
        plt.close()

class Uniform(ShellModel):
    def __init__(self, distanceToConfidence_mm, confidence, extention_mm) -> None:
        super().__init__(extention_mm)
        self.distance_mm = distanceToConfidence_mm
        self.confidence = confidence
        self.d_mm = self.distance_mm / self.confidence 
        self.initializeProbabilityFunction()

    def pdf(self,x):
        return 1 / self.d_mm if x>=0 and x < self.d_mm else 0
    
    def sample(self):
        return np.random.uniform(0, self.d_mm, 1)


def getDistanceToPShell(p_shell, maxInfiltrationDistance_mm, model):
    d_mm = np.linspace(0, maxInfiltrationDistance_mm, 100)
    prob = model.probabilityInterpolated(d_mm)
    d_shell = [d_mm[np.argmin(np.abs(prob - pModel))] for pModel in p_shell]
    d_shell[-1] = 0
    return d_shell


def transitionF(q,N):
    return 1/(N*(1-q))