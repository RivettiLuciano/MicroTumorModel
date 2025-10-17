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
import os
from simulation.generateSamples import sampleArrayFromShells, sampleArrayFromShellsCpp, sampleArrayCpp, reSampleArrayCpp, sampleArrayCu
from typing import List

def getSample(array,sitkImg):
    sampledImage = sitk.GetImageFromArray(np.transpose(array))
    sampledImage.CopyInformation(sitkImg)
    sampledImage = sitk.Cast(sampledImage, sitk.sitkUInt8)
    return Sample(sampledImage)

class Sample():
    def __init__(self, sampleImage):
        self.image = sampleImage
        self.array = np.transpose(sitk.GetArrayFromImage(sampleImage))
        self.spacing_mm = sampleImage.GetSpacing()
        self.findIslets()
        
    def findIslets(self):
        sum = np.sum(self.array)
        if  sum <= 0:
            self.numOfIslets = 0
            self.volumes_mm = np.array([])
        elif sum == 1:
            self.numOfIslets = 1
            self.volumes_mm = np.array([1]) * np.prod(self.spacing_mm)
            self.labeled_sampleImage = self.array
        else:
            labeled_image = sitk.ConnectedComponent(self.image)
            self.labeled_sampleImage = np.transpose(sitk.GetArrayFromImage(labeled_image))
            unique_labels, counts = np.unique(self.labeled_sampleImage[self.labeled_sampleImage!=0], return_counts=True)
            self.volumes_mm = counts[unique_labels!=0] * np.prod(self.spacing_mm)
            self.numOfIslets = np.sum(unique_labels!=0)
            
            

    def calculateIsletAverageDistanceFromGTV(self, distance_volume):
        self.AverageDistanceDistanceFromGTV = []
        for label in range(1, self.numOfIslets + 1):
            self.AverageDistanceDistanceFromGTV.append(distance_volume[self.labeled_sampleImage == label].mean())
    
    def findMaximumTumorInfiltration(self, distance_volume):
        if self.numOfIslets == 0:
            self.maximumTumorInfiltration = 0
        else:
            bool = self.array == 1
            if np.sum(bool) == 0:
                self.maximumTumorInfiltration = 0
                print('here', np.unique(self.array))
            else:
                self.maximumTumorInfiltration = distance_volume[self.array == 1].max()
    
    def calculateRelativeVolume(self, space):
        self.relVolume = self.volumes_mm / (np.sum(space) * np.prod(self.spacing_mm)) * 100
        return self.relVolume
    
    def plot(self, samplingSpace, GTV, path, title = '', index = None, plotSpace = False, horientation = 1):
        makeDir(os.path.dirname(path))
        if len(self.array.shape) == 2:
            plot2D(self.array,samplingSpace, GTV, path, title, index)
        elif len(self.array.shape) == 3:
            # dilatedImage = sitk.BinaryDilate(self.image, (1,1,0))
            resampledImage = sitk.Resample(self.image, GTV, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0, GTV.GetPixelID())
            plot3D_surface(resampledImage,samplingSpace,GTV, path, plotSpace = plotSpace, horientation = horientation)
    
    def getDataFrame(self, metrics):
        dict = {'totalVolume_mm3': np.sum(self.volumes_mm), 'numberOfIslets': self.numOfIslets}
        if 'maximumTumorInfiltration' in metrics:
            dict['maximumTumorInfiltration_mm'] = self.maximumTumorInfiltration
        for islet in range(self.numOfIslets):
            dict[f'{islet}_volume_mm^3'] = self.volumes_mm[islet]
            if 'relativeVolume' in metrics:
                dict[f'{islet}_relativeVolume%'] = self.relVolume[islet]
            if 'isletDistance' in metrics:
                dict[f'{islet}_distance_mm^3'] = self.AverageDistanceDistanceFromGTV[islet]
        return pd.DataFrame(dict, index = [0])
    
    def getTumorBooleanInlayers(self, p_voxel_layers, voxelWiseProb):
        results = []
        voxelWiseProbNonZeroBool = voxelWiseProb > 0
        for p_layer in p_voxel_layers:
            results.append((np.sum(self.array[np.logical_and(voxelWiseProb <= p_layer, voxelWiseProbNonZeroBool)])>0) * 1)
            if results[-1] == 1:
                results += [1] * (len(p_voxel_layers) - len(results))
                break
        return pd.DataFrame(results, index = p_voxel_layers).transpose()
        
            
        
    def save(self, path):
        SaveImage(self.image, path)


class SampleGenerator_CMP():
    def __init__(self, p, q, distanceImage, gtv_sitk, cpp = False):
        self.sample = None
        probLayers = np.unique(p)
        probLayers = np.sort(probLayers)
        self.probLayers = probLayers[np.logical_and(probLayers != 0, probLayers != 1)]
        self.space = p>0
        self.distance = distanceImage
        self.gtv = sitk.Cast(gtv_sitk, sitk.sitkUInt8)
        self.p = p
        self.q = q
        self.cpp = cpp
        self.surfaceCoordinates = None
        self.getSurfaceCoordinates()
        
        
    def generateSample(self):
        if self.cpp:
            array = sampleArrayFromShellsCpp(self.p, self.q, self.probLayers, self.surfaceCoordinates) #### Put this function within the class
        else:
            array = sampleArrayFromShells(self.p, self.q, self.probLayers)
        self.sample = getSample(array, self.gtv)
        return self.sample
    
    def getDataFrame(self, metrics):
        data = pd.DataFrame()
            
        if 'relativeVolume' in metrics:
            self.sample.calculateRelativeVolume(self.space)
        if 'isletDistance' in metrics:
            self.sample.calculateIsletAverageDistanceFromGTV(self.distance)
        if 'maximumTumorInfiltration' in metrics:
            self.sample.findMaximumTumorInfiltration(self.distance)
        data = pd.concat([data, self.sample.getDataFrame(metrics)], ignore_index= True)
        return data
    
    def getSurfaceCoordinates(self):
        if len(self.probLayers) <= 1:
            return
        dim = len(self.p.shape)
        kernel = np.ones([3]*dim)
        self.surfaceCoordinates = {}
        for i, probVoxel in enumerate(self.probLayers[1:]):
            fullLayer = self.p == probVoxel
            dilation = binary_dilation(fullLayer, structure = kernel, iterations = 1)
            ring = dilation * 1 - fullLayer * 1
            self.surfaceCoordinates[probVoxel] = np.argwhere(ring)
        
class SampleGenerator_VMP():
    def __init__(self, p_matrix, distance, corr_param, gtv_sitk, algorithm = 'sampleKernel', modality = 'cpp', randomSeed = 0):
        self.samples = []
        self.gtv = gtv_sitk
        self.corr_param = corr_param
        self.modality = modality
        self.space = p_matrix > 0
        self.distance = distance
        self.lastSample = None
        self.p_matrix = p_matrix 
        self.algorithm = algorithm
        self.randomSeed = randomSeed
        
    def generateSamples_Array(self, numberSamples = 1):
        p_matrix = cp.deepcopy(self.p_matrix)
        p_matrix[p_matrix == 1] = -2
        if self.modality == 'cpp':
            samples = sampleArrayCpp(p_matrix, self.corr_param) #### self.corr_param should be F
        if self.modality == 'cu': 
            samples, self.margProb = sampleArrayCu(p_matrix, self.corr_param, numberSamples, self.algorithm, randomSeed=self.randomSeed) #### self.corr_param should be q
        else:
            pass
        return samples
    
    def generateSamples(self, numberSamples = 1):
        samples_array = self.generateSamples_Array(numberSamples)
        self.samples: List[Sample] = []
        for i in range(numberSamples):
            samples_array[i][samples_array[i]<0] = 0 
            self.samples.append(getSample(samples_array[i], self.gtv))
        return self.samples
    
    def getDataFrame(self, metrics):
        data = pd.DataFrame()
        for sample in self.samples:
            if 'relativeVolume' in metrics:
                sample.calculateRelativeVolume(self.space)
            if 'isletDistance' in metrics:
                sample.calculateIsletAverageDistanceFromGTV(self.distance)
            if 'maximumTumorInfiltration' in metrics:
                sample.findMaximumTumorInfiltration(self.distance)
            data = pd.concat([data, sample.getDataFrame(metrics)], ignore_index= True)
        return data
    
    def plotSamples(self, path, gtv_sitk, samplingSpace_sitk, numOfSamples = None, plotSpace=False, horientation = 1):
        makeDir(path)
        if numOfSamples is None:
            numOfSamples = len(self.samples)
        
        for i in range(numOfSamples):
            self.samples[i].plot(samplingSpace_sitk, gtv_sitk, f'{path}/sample_{i}', plotSpace=plotSpace, horientation = horientation)
        
    def saveSamples(self, path, numOfSamples = None):
        makeDir(path)
        if numOfSamples is None:
            numOfSamples = len(self.samples)
        
        for i in range(numOfSamples):
            self.samples[i].save(f'{path}/sample_{i}.nrrd')