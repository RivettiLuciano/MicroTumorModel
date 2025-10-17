import numpy as np
from scipy.ndimage import binary_dilation
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial import cKDTree

def fill_circle(arr_0, i, j, radius):
    arr = np.copy(arr_0)
    x, y = np.ogrid[:arr.shape[0], :arr.shape[1]]
    mask = (x - i)**2 + (y - j)**2 <= radius**2
    arr[mask] = 1
    return arr

def fill_shape(arr_0, center, radius):
    assert(len(arr_0.shape)==len(center))
    arr = np.copy(arr_0)
    center = np.asarray(center)
    if arr.ndim == 2:
        # Generate a grid of coordinates for 2D
        x, y = np.ogrid[:arr.shape[0], :arr.shape[1]]
        # Create a mask for the circle
        mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
    elif arr.ndim == 3:
        # Generate a grid of coordinates for 3D
        x, y, z = np.ogrid[:arr.shape[0], :arr.shape[1], :arr.shape[2]]
        # Create a mask for the sphere
        mask = (x - center[0])**2 + (y - center[1])**2 + (z - center[2])**2 <= radius**2
    else:
        raise ValueError("Input array must be 2D or 3D")

    arr[mask] = 1
    return arr


def dilate_circle(arr, radius):
    struct = np.ones((2 * radius + 1, 2 * radius + 1))
    return binary_dilation(arr, structure=struct)


def getKDTandSurface(GTV):
    erosion = binary_erosion(GTV)
    surface = erosion - GTV
    surface_coordinates = np.argwhere(surface)
    kdtree = cKDTree(surface_coordinates)
    return kdtree, surface_coordinates

def generate_layered_array(probabilities, numOfLayers):
    """
    Generate a new array with averaged layers based on input probabilities.
    The array will have `numOfLayers` unique non-zero values plus zeros for excluded regions.
    
    Parameters:
    probabilities (ndarray): A 2D or 3D array of probabilities (values from 0 to 1).
    numOfLayers (int): The number of layers to generate.
    
    Returns:
    layered_array (ndarray): An array with the averaged layers applied.
    """
    # Initialize the output array
    layered_array = np.zeros_like(probabilities, dtype=np.float32)
    
    # Define the boundaries of each layer
    min_prob = np.min(probabilities[probabilities!=0])
    max_prob = np.max(probabilities[probabilities!=1])
    layer_bounds = np.linspace(min_prob, max_prob, numOfLayers + 1)
    
    # Assign averaged layer values
    for i in range(numOfLayers):
        # Mask for the current layer
        mask = (probabilities >= layer_bounds[i]) & (probabilities < layer_bounds[i + 1])
        
        # Calculate the mean probability for the current layer
        layer_value = np.mean(probabilities[mask]) if np.any(mask) else 0
        
        # Assign the layer value to the masked region
        layered_array[mask] = layer_value
    
    return layered_array