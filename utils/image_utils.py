import SimpleITK as sitk
import os
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation, binary_erosion
import copy


def SaveImage(itk_img, path, type = None):
  if type:
    itk_img = sitk.Cast(itk_img, type)
  CreateDir(os.path.dirname(path))
  ifw = sitk.ImageFileWriter()
  ifw.SetFileName(path)
  ifw.SetUseCompression(True)
  ifw.Execute(itk_img)
  

def CreateDir(dir):
  if not os.path.isdir(dir):
    os.makedirs(dir)
    
  
def resample(image, new_spacing):
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    new_size = [
        int(round(original_size[i] * (original_spacing[i] / new_spacing[i])))
        for i in range(len(original_size))
    ]

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(new_spacing)
    resample.SetSize(new_size)
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetDefaultPixelValue(image.GetPixelIDValue())
    resample.SetInterpolator(sitk.sitkLinear)
    resample.SetDefaultPixelValue(0)

    return resample.Execute(image)

def log_sampling(num_samples, a=0.1):
    """
    Generate `num_samples` samples more densely packed closer to 1 using a log scale.
    `a` is a small constant to avoid log(0).
    """
    # Generate uniform samples in the range [a, 1]
    uniform_samples = np.linspace(a, 1, num_samples)
    # Apply the logarithmic transformation
    log_samples = np.log(uniform_samples) / np.log(a)
    return 1 - log_samples

def crop_image(image):
    # Convert to binary if not already binary
    binary_image = sitk.BinaryThreshold(image, lowerThreshold=1, upperThreshold=1, insideValue=1, outsideValue=0)

    # Use LabelShapeStatisticsImageFilter to find the bounding box
    shape_stats = sitk.LabelShapeStatisticsImageFilter()
    shape_stats.Execute(binary_image)

    # Assuming the largest connected component is labeled with 1
    bounding_box = np.array(shape_stats.GetBoundingBox(1))  # Get bounding box of label 1
    bounding_box[:3] = bounding_box[:3] - 1
    bounding_box[3:] = bounding_box[3:] + 1
    
    return image[bounding_box[0]:bounding_box[0]+bounding_box[3], bounding_box[1]:bounding_box[1]+bounding_box[4], bounding_box[2]:bounding_box[2]+bounding_box[5]]
  

def getDistanceImage(image, extention_mm, space = None):
    dim = len(image.GetSize())
    imageArray = np.transpose(sitk.GetArrayFromImage(image))
    segmentationArray = copy.deepcopy(imageArray)
    distance = np.zeros(imageArray.shape)
    spacing_mm = image.GetSpacing()
    segmentationArray = segmentationArray.astype(float)
    iterations = extention_mm / np.min(spacing_mm) ### Decrease for speed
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
        distance[tuple(voxel_index)] = d_mm
    
    distance[distance > extention_mm] = 0
    return distance