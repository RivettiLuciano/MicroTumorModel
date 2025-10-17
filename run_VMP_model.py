import numpy as np
from utils.segmentationTools import *
import os
from ploting.ploting import *
import SimpleITK as sitk
from utils.image_utils import SaveImage
import pandas as pd
import os
from simulation.samples import SampleGenerator_VMP
import math
from utils.image_utils import crop_image, resample
from models.shellsModel import GaussianFromP_shell
import scipy.interpolate
from optimize.optimize import OptimizeMultiple_q

def optimizeOnce(opt, iterations, pmin,pmax):
    opt.bounds[:,0] = pmin
    opt.bounds[:,1] = pmax
    res = opt.optimize(iterations)
    p = opt.calculateProb(res.x)
    print('Optimal value', res.fun)
    return p

def getOptimalP(q_list, distances_volume, numberOfsamplesOpt, numOfLayers, p_shellInterpolated, upperOptBound, algorithm, path=None):
    opt = OptimizeMultiple_q(q_list, distances_volume, numberOfsamplesOpt, numOfLayers, p_shellInterpolated, upperOptBound = upperOptBound, algorithm=algorithm)
    if path is not None and os.path.isfile(path):
        opt.opt_p = getOptimalPfromFile(path)
        opt.getOptDataFrame()
    else:
        p_opt, costValues = opt.optimizeMultiple_q(iter)
        opt.saveOptDataFrame(f'{outputDir}/p_opt.csv')
        print('Optimal p', p_opt)
        print('Cost values', costValues)
    opt.plotProb(f'{outputDir}/p_opt.png')
    return opt.opt_p, opt

def getOptimalPfromFile(path):
    df = pd.read_csv(path, index_col=0)
    return df.values

randomSeed = 30
np.random.seed(randomSeed)
directory = 'data/breast_data'
outputDir = 'simulations/VMP'
# outputDir = os.path.join(directory, 'test')
makeDir(outputDir)
GTV_org = sitk.ReadImage(f'{directory}/Tumor.nrrd', sitk.sitkUInt8) 
Breast = sitk.ReadImage(f'{directory}/Breast.nrrd', sitk.sitkUInt8)
maxInfiltration_mm = 30
CTV = sitk.BinaryDilate(GTV_org, [math.floor(maxInfiltration_mm/GTV_org.GetSpacing()[0])] * 3)
CTV = sitk.And(CTV, Breast)
# Compute the bounding box

CTV = crop_image(CTV)
GTV = sitk.Resample(GTV_org, CTV, sitk.Transform(), sitk.sitkLinear, 0.0, GTV_org.GetPixelID())

p_shell = [1, 0.7, 0.35, 0.19, 0.07, 0.02, 0]
distance = [0, 5, 10, 15, 20, 25, 30]
model = GaussianFromP_shell(distance, p_shell)
model.plotP_shellFit(outputDir)
model.plotPDF(outputDir)

P0 = 0.28
numOfLayers = 12
numberOfsamplesOpt = 10000
numberOfsamplesPlot = 20
numberOfsamplesToGenerate = numberOfsamplesOpt

iter = 120
upperOptBound = 5e-4
q_list = [0.9999999]
p_shellInterpolated = scipy.interpolate.CubicSpline(
    model.probabilityInterpolated.x,  # Use the same x values (knots)
    model.probabilityInterpolated(model.probabilityInterpolated.x) * (1-P0),  # Scale y values
    extrapolate=model.probabilityInterpolated.extrapolate  # Preserve extrapolation setting
)


resolutions = [2]
spacing = GTV.GetSpacing()
metrics = ['relativeVolume', 'isletDistance', 'maximumTumorInfiltration']

algorithm = 'sampleKernel'


x_d = np.linspace(0, maxInfiltration_mm, 1000)
CTV_prob = 0.95
p_shellInterpolated_array = p_shellInterpolated(x_d)
d_CTV = np.max(x_d[p_shellInterpolated_array > 1-CTV_prob])

for i,resolution in enumerate(resolutions):
    print('Resolution', resolution)
    GTV_res = resample(GTV, [resolution] * 3)
    CTV_res = sitk.Resample(CTV, GTV_res, sitk.Transform(), sitk.sitkLinear, 0.0, CTV.GetPixelID())
    
    space_stik = (CTV_res - GTV_res) == 1
    space = np.transpose(sitk.GetArrayFromImage(space_stik))
    
    p_shell_volume, distances_volume = model(GTV_res, space)
    p_shell_volume = p_shell_volume * P0
    p_shell_volume_sitk = sitk.GetImageFromArray(np.transpose(p_shell_volume))
    p_shell_volume_sitk.CopyInformation(GTV_res)
    SaveImage(p_shell_volume_sitk, f'{outputDir}/p_shell_volume.nii.gz')
    SaveImage(p_shell_volume_sitk > 1 - CTV_prob, f'{outputDir}/CTV_5%.nii.gz')

    p_opt, opt = getOptimalP(q_list, distances_volume, numberOfsamplesOpt, numOfLayers, p_shellInterpolated, upperOptBound, algorithm=algorithm, path=None)#f'{outputDir}/p_opt.csv')
    
    for i,q in enumerate(q_list):
        print('Correlation value', q)
        folder = f'P0={P0}/res={resolution}mm_q={q}'
        df = pd.DataFrame()
        makeDir(f'{outputDir}/{folder}')
        
        marginal_p = p_opt[i]
        opt.q = q    
        opt.plotInfiltrationDistribution(marginal_p, f'{outputDir}/{folder}/infiltrationDist.png', True)
        # continue
        marginal_p_matrix = opt.init_p_array(marginal_p)
    
        generator = SampleGenerator_VMP(marginal_p_matrix, distances_volume, q, GTV_res, modality= 'cu', randomSeed=randomSeed)
        
        samples = generator.generateSamples(numberOfsamplesToGenerate)
        margProb = generator.margProb
        probabilities_sitk = sitk.GetImageFromArray(np.transpose(margProb))
        probabilities_sitk.CopyInformation(GTV_res)
        SaveImage(probabilities_sitk+sitk.Cast(GTV_res,sitk.sitkFloat64), f'{outputDir}/{folder}/marginalProb_simulated.nii.gz')

        probabilities_sitk = sitk.GetImageFromArray(np.transpose(marginal_p_matrix))
        probabilities_sitk.CopyInformation(GTV_res)
        SaveImage(probabilities_sitk+sitk.Cast(GTV_res,sitk.sitkFloat64), f'{outputDir}/{folder}/marginalProb.nii.gz')       
        
        generator.plotSamples(f'{outputDir}/{folder}/samples', GTV_org, Breast, numberOfsamplesPlot, plotSpace=True, horientation = 2)
        generator.saveSamples(f'{outputDir}/{folder}/samplesNrrd')
        df = pd.concat([df, generator.getDataFrame(metrics)], ignore_index= True)
        
        df.to_csv(f'{outputDir}/{folder}/sampledData.csv')   
        plotVolumeHistogram(df, f'{outputDir}/{folder}/isletProperties', 3, numberOfsamplesToGenerate) ##### Make it log scale
        plotDistanceHistogram(df, f'{outputDir}/{folder}/isletProperties',3, numberOfsamplesToGenerate)
        plotNumberIsletHistogram( df, f'{outputDir}/{folder}/isletProperties',3, numberOfsamplesToGenerate)


