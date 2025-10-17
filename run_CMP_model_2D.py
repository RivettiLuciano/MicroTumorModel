import numpy as np
from utils.segmentationTools import *
import matplotlib.pyplot as plt
import os
from ploting.ploting import *
from models.shellsModel import Gaussian, getDistanceToPShell
import SimpleITK as sitk
from utils.image_utils import SaveImage
import pandas as pd
from simulation.optimization import findVoxelWiseProbabilityOpt
from simulation.samples import SampleGenerator_CMP
import matplotlib.pyplot as plt

np.random.seed(15)
outputDir = 'simulations/2DSamples_circularGTV'
makeDir(outputDir)
dim = 2
spacing = [0.2]*dim
maxInfiltrationDistance_mm = 12
layerDiscretization = 6
GTV_size_mm = 4
size = np.array([200]*dim)
GTV = np.zeros(size)
mask = np.zeros(size)

GTV = fill_shape(GTV, size//2, int(GTV_size_mm//spacing[0]))   
mask = fill_shape(GTV, size//2, int((GTV_size_mm + maxInfiltrationDistance_mm)//spacing[0]))   

GTV_sitk = sitk.GetImageFromArray(np.transpose(GTV>0).astype(int))
GTV_sitk.SetSpacing(spacing)

model = Gaussian(3, 7, 0.95, maxInfiltrationDistance_mm)
probabilities, distance = model(GTV_sitk)
probabilities[mask==0] = 0
KDTgtv, gtvSurface = getKDTandSurface(GTV)
plotInfiltrationModel(model, outputDir)

T = [1e-5, 1e2]
numberOfSamples = 20
metrics = ['relativeVolume', 'isletDistance']

for layerDisc in range(5, layerDiscretization):
    for f in T:
        print('Correlation', f, 'Layer discretization', layerDisc)
        folder = f'NumLayers={layerDisc}_q={f:.1e}'
        df = pd.DataFrame()
        df_layers = pd.DataFrame()
        makeDir(f'{outputDir}/{folder}')
        voxelWiseProb, p, q, p_shell = findVoxelWiseProbabilityOpt(probabilities, f, layerDisc)
        d_shell = getDistanceToPShell(p_shell, maxInfiltrationDistance_mm, model)
        plotPixelProbabilitiesVsDistance(p, d_shell, f'{outputDir}/{folder}/pixelProbabilities_distance.png')
        plotPixelProbabilitiesVsPShell(p, p_shell, f'{outputDir}/{folder}/pixelProbabilities_pshell.png')
        probabilities_sitk = sitk.GetImageFromArray(voxelWiseProb)
        probabilities_sitk.CopyInformation(GTV_sitk)
        SaveImage(probabilities_sitk, f'{outputDir}/{folder}/voxWiseProb.nii.gz')
        plotLayers(p_shell, probabilities, spacing, f'{outputDir}/{folder}/shells.png', voxelWiseProb)
        generator = SampleGenerator_CMP(voxelWiseProb, q, distance, GTV_sitk, cpp = True)
        gtv= voxelWiseProb==1
        space = voxelWiseProb>0
        for i in range(numberOfSamples):
            print(f'q= {q}, Sampling {i}/{numberOfSamples}...')
            sample = generator.generateSample()
            sample.plot(space, gtv, f'{outputDir}/{folder}/samples/sample_{i}', title=f' q={q}')
            df_layer_sample = sample.getTumorBooleanInlayers(p, voxelWiseProb)
            df_layer_sample.columns = p_shell[1:]
            df_layers = pd.concat([df_layers, df_layer_sample], ignore_index= True)
            df = pd.concat([df, generator.getDataFrame(metrics)], ignore_index= True)
            print(f'Relative volume of islets {sample.relVolume}', f'Number of islets {sample.numOfIslets}')
            
        df.to_csv(f'{outputDir}/{folder}/sampledData.csv')   
        df_layers.to_csv(f'{outputDir}/{folder}/layerBooleans.csv')   
        plotVolumeHistogram(df, f'{outputDir}/{folder}/isletProperties', 3, numberOfSamples)
        plotDistanceHistogram(df, f'{outputDir}/{folder}/isletProperties',3, numberOfSamples)
        plotNumberIsletHistogram( df, f'{outputDir}/{folder}/isletProperties',3, numberOfSamples)