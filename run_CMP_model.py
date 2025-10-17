import numpy as np
from utils.segmentationTools import *
import matplotlib.pyplot as plt
import os
from ploting.ploting import *
import SimpleITK as sitk
from utils.image_utils import SaveImage
import scipy.ndimage as ndi
import pandas as pd
from skimage import measure
import time
import os
from simulation.samples import SampleGenerator_CMP
from simulation.optimization import calc_p_tumor
from simulation.optimization import objfun
from scipy.optimize import minimize_scalar

from utils.image_utils import crop_image, resample, log_sampling, getDistanceImage

def makeDir(path):
    if not os.path.isdir(path):
        os.makedirs(path)

np.random.seed(30)
outputDir = os.path.join('simulations/prostate')
makeDir(outputDir)
segmentationDir = os.path.join('data/prostate_data')
GTV = sitk.ReadImage(f'{segmentationDir}/GTV.nrrd') > 0
CTV = sitk.ReadImage(f'{segmentationDir}/CTV.nrrd') > 0
CTV = crop_image(CTV)
GTV = sitk.Resample(GTV, CTV, sitk.Transform(), sitk.sitkLinear, 0.0, GTV.GetPixelID())

numberOfSamples = 20
p_shell = 0.76
resolutions = [.8]
T=[1e-1, 1e0, 1e-2]

metrics = ['relativeVolume', 'isletDistance']
df_model = pd.DataFrame([], columns=['voxelVolume', 'numberOfVoxels', 'q', 'p'])
count = 0
for i,resolution in enumerate(resolutions):
    print('Resolution', resolution)
    GTV_res = resample(GTV, [resolution] * 3)
    CTV_res = sitk.Resample(CTV, GTV_res, sitk.Transform(), sitk.sitkLinear, 0.0, CTV.GetPixelID())
    space_stik = (CTV_res - GTV_res) == 1
    
    space = np.transpose(sitk.GetArrayFromImage(space_stik))
    gtv_res = np.transpose(sitk.GetArrayFromImage(GTV_res))
    nElements = np.sum(space == 1)
    voxelWiseProb = np.zeros(CTV_res.GetSize())

    for f in T:
        q = 1 - 1 / (nElements*f)
        print('Correlation', q)
        folder = f'res={resolution}mm_T={f}'
        df = pd.DataFrame()
        makeDir(f'{outputDir}/{folder}')
        opt = minimize_scalar(objfun,args= ((1 - p_shell), q, nElements),tol=1e-10)
        p = opt.x
        print('The probability of getting at least one tumor cell is: ', 1 - np.exp(calc_p_tumor(p,q,nElements)))
        voxelWiseProb[space==1] = p
        distances_volume = getDistanceImage(GTV_res, 1000, voxelWiseProb>0)
        generator = SampleGenerator_CMP(voxelWiseProb, [q], distances_volume, GTV_res, cpp = True)
        df_model.loc[count] = [resolution**3, nElements, q, p]
        count+=1
        space = voxelWiseProb>0
        for i in range(numberOfSamples):
            print(f'q= {q}, Sampling {i}/{numberOfSamples}...')
            sample = generator.generateSample()
            sample.plot(CTV, GTV, f'{outputDir}/{folder}/samples/sample_{i}', title=f' q={q}', plotSpace=True)
            df = pd.concat([df, generator.getDataFrame(metrics)], ignore_index= True)
            print(f'Relative volume of islets {sample.relVolume}', f'Number of islets {sample.numOfIslets}')
            
        print('Statistics of none tumor cell realizations', np.sum(df['numberOfIslets'] == 0) / numberOfSamples, 'vs', f'the introduced {1-p_shell}')
        df.to_csv(f'{outputDir}/{folder}/sampledData.csv')   
        plotVolumeHistogram(df, f'{outputDir}/{folder}/isletProperties', 3, numberOfSamples)
        plotDistanceHistogram(df, f'{outputDir}/{folder}/isletProperties',3, numberOfSamples)
        plotNumberIsletHistogram( df, f'{outputDir}/{folder}/isletProperties',3, numberOfSamples)
    df_model.to_csv(f'{outputDir}/ModelParameters.csv', index=False)


