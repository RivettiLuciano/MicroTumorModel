import numpy as np
import matplotlib.pyplot as plt
import random
import math
from scipy.optimize import minimize_scalar
from utils.segmentationTools import *
import matplotlib.pyplot as plt
import os
from scipy.optimize import fsolve
from ploting.ploting import *
from utils.image_utils import SaveImage
from skimage import measure
import itertools
import ctypes
import time
import sys
import os
import json
import sys
import pycuda.autoinit
from pycuda.compiler import SourceModule
import pycuda.driver as cuda


def loadLib():
    opSys = detect_os()
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    main_dir = os.path.abspath(os.path.join(current_file_dir, "..", 'build'))

    if opSys == 'MacOS':
        lib = ctypes.cdll.LoadLibrary(os.path.join(main_dir,'exe/libsampleShell.dylib'))
    if opSys == 'Linux':
        lib = ctypes.cdll.LoadLibrary(os.path.join(main_dir,'exe/libsampleShell.so'))
    if opSys == 'Windows':
        lib = ctypes.cdll.LoadLibrary(os.path.join(main_dir,'exe/libsampleShell.dll'))

    return lib

def convertTo1DIndex(index, shape):
    index = np.array(index)
    
    if index.ndim == 1:
        return np.ravel_multi_index(index, shape)
    else:
        return np.ravel_multi_index(index.T, shape)

def layerTransitionProb(p, q, sample):
    if sample == 1:
        return q + (1 - q) * p 
    if sample == 0:
        return p

def detect_os():
    os_name = sys.platform
    if os_name.startswith('linux'):
        return 'Linux'
    elif os_name.startswith('win'):
        return 'Windows'
    elif os_name.startswith('darwin'):
        return 'MacOS'


def getCoordinatesToRandomVoxelInSurfacePreviousShell(p, probVoxel, kernel):
    fullLayer = p >= probVoxel
    dilation = binary_dilation(fullLayer, structure = kernel, iterations = 1)
    
    rings = dilation * 1 - fullLayer * 1
    labels, num_islets = measure.label(rings, connectivity=2, return_num=True)
    largest_islet_label = np.argmax(np.bincount(labels.flat)[1:]) + 1
    largest_islet = (labels == largest_islet_label).astype(int)
    
    surfaceCoordinatesPreviousShell = np.argwhere(largest_islet)
    randomIndex = int(len(surfaceCoordinatesPreviousShell) * np.random.rand())
    return tuple(surfaceCoordinatesPreviousShell[randomIndex])

def getCoordinatesToRandomVoxelInSurfacePreviousShellFromSurface(surface,p, previousLayerProb):
    
    randomIndex = int(len(surface) * np.random.rand())
    while(previousLayerProb!=p[tuple(surface[randomIndex])]):
        randomIndex = int(len(surface) * np.random.rand())
        
    return tuple(surface[randomIndex])

def neirestSumOfSamples(node, sample, labeledNodes, neirestNeighbors):
    NN_sampled = []
    for NN in neirestNeighbors:
        newNode = tuple(node + NN)
        if isInGrid(newNode, labeledNodes.shape) and labeledNodes[newNode]: ### Correct indexes
            NN_sampled.append(sample[newNode]) ### Correct indexes
    return np.sum(NN_sampled) / len(NN_sampled)

def getNeirestIndexInSpace(node, spaceBool):
    values = [-1, 0, 1]
    combinations = np.array(list(itertools.product(values, repeat=len(spaceBool.shape))))
    for NN in combinations:        
        testNode = tuple(node + NN)
        if spaceBool[testNode] == True:
            return testNode

def isInGrid(node, gridSize):
    if (np.array(node) >= gridSize).any() or (np.array(node) < 0).any():
        return False
    return True

def sampleArrayFromShells(p, q, probLayers):

    gridSize = p.shape
    dim = len(gridSize)
    sample = np.zeros(gridSize)
    kernel = np.ones([3]*dim)
    if dim == 2: ## more elegant way with a for loop? Ask chatGPT
        neirestNeighbors = np.array([[-1,0],[0,1],[1,0],[0,-1]])
    elif dim == 3:
        neirestNeighbors = np.array([[-1,0,0],[0,1,0],[0,-1,0], [1,0,0], [0,0,-1], [0,0,1]])
        
    for i, probVoxel in enumerate(probLayers):
        space = p == probVoxel
        nOfElements = np.sum(space)

        if i == 0:
            start = tuple(np.argwhere(space)[np.random.randint(nOfElements)])
            conditionalSample = 0
        else:
            sampleOfSurfaceCoordinatesPreviousShell = getCoordinatesToRandomVoxelInSurfacePreviousShell(p, probVoxel, kernel)
            conditionalSample = sample[sampleOfSurfaceCoordinatesPreviousShell]
            start = getNeirestIndexInSpace(sampleOfSurfaceCoordinatesPreviousShell, p == probVoxel, neirestNeighbors)
        
        activeNodes = [start]
        labeledNodes = np.full(gridSize,False)
    
        sample[start] = random.random() < layerTransitionProb(p[start], q, conditionalSample)
        labeledNodes[start] = True 
        for k in range(nOfElements):
            Node = activeNodes[0]
                
            for NN in neirestNeighbors:
                newNode = tuple(Node + NN)
                if not space[newNode] or labeledNodes[newNode]: ## Fixe the second term no well selected the indexes
                    continue
                p_samples =  neirestSumOfSamples(newNode, sample, labeledNodes, neirestNeighbors)
                sample[newNode] = random.random() < p_samples * q + (1-q) * p[newNode] ### Correct for indexes
                activeNodes.append(newNode)
                labeledNodes[newNode] = True ### Correct for indexes
            activeNodes.remove(Node)
    return sample

def sampleArrayFromShellsCpp(p, q, probLayers, surfaceCoordinates):
    gridSize = p.shape
    dim = len(gridSize)
    sample = np.zeros(np.prod(gridSize), dtype= np.int32)
    labeledNodes = np.zeros(np.prod(gridSize), dtype= np.int32)
    if dim == 2: ## more elegant way with a for loop? Ask chatGPT
        neirestNeighbors = np.array([[-1,0],[0,1],[1,0],[0,-1]])
    elif dim == 3:
        neirestNeighbors = np.array([[-1,0,0],[0,1,0],[0,-1,0], [1,0,0], [0,0,-1], [0,0,1]])
        
    for i, probVoxel in enumerate(probLayers):
        space = p == probVoxel
        nOfElements = np.sum(space)

        if i == 0:
            start = tuple(np.argwhere(space)[np.random.randint(nOfElements)])
            conditionalSample = 0
        else:
            sampleOfSurfaceCoordinatesPreviousShell = getCoordinatesToRandomVoxelInSurfacePreviousShellFromSurface(surfaceCoordinates[probVoxel], p, probLayers[i-1])
            sampleOfSurfaceCoordinatesPreviousShell1D = convertTo1DIndex(sampleOfSurfaceCoordinatesPreviousShell, gridSize)
            conditionalSample = sample[sampleOfSurfaceCoordinatesPreviousShell1D]
            start = getNeirestIndexInSpace(sampleOfSurfaceCoordinatesPreviousShell, space)
        
        startInt = convertTo1DIndex(start, gridSize)
        sample[startInt] = random.random() < layerTransitionProb(p[start], q[i], conditionalSample)

        lib = loadLib()
        lib.sampleShell.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags='C_CONTIGUOUS'),
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
        ctypes.c_int]
        space = np.array(space, dtype=np.int32).ravel()
        lib.sampleShell(int(dim), int(nOfElements), float(q[i]), sample, labeledNodes, np.array(p, dtype= np.float32).ravel(), int(startInt), space, np.array(gridSize, np.int32), len(space))
        if np.sum(sample) != 0 and np.sum(sample) < np.sum(space):
            a =1
    return sample.reshape(gridSize)  #generation

def randomIndexSelection(probabilities): ################## VALIDATE!!!!!!!!!!!!!!!!!!!!!!!! RE THINK
    probabilities_normalized = probabilities / np.sum(probabilities)  # Normalize to make sure the probabilities sum to 1
    probabilities_normalized_args = np.argwhere(probabilities_normalized > 0)
    flat_probs = probabilities_normalized[tuple(probabilities_normalized_args.T)]
    selected_index = np.random.choice(len(flat_probs), p=flat_probs)
    return tuple(probabilities_normalized_args[selected_index])

def sampleArrayCpp(p, F):
    gridSize = p.shape
    dim = len(gridSize)
    sample = np.zeros(np.prod(gridSize), dtype= np.int32)
    labeledNodes = np.zeros(np.prod(gridSize), dtype= np.int32)
    
    space = p > 0
    nOfElements = np.sum(space)
    q = 1 - 1 / (nOfElements*F)
    if q < 0:
        print('Correlation value "q" is negative')
        sys.exit()
    start = randomIndexSelection(p)
    # start = tuple(np.argwhere(space)[np.random.randint(nOfElements)])
    
    startInt = convertTo1DIndex(start, gridSize)
    sample[startInt] = random.random() < p[start]

    lib = loadLib()
    lib.sampleShell.argtypes = [
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_double,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags='C_CONTIGUOUS'),
    ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
    ctypes.c_int]
    space = np.array(space, dtype=np.int32).ravel()
    lib.sampleShell(int(dim), int(nOfElements), float(q), sample, labeledNodes, np.array(p, dtype= np.float32).ravel(), int(startInt), space, np.array(gridSize, np.int32), len(space))
    return sample.reshape(gridSize)  #generation

def get_nearest_neighbors_1d(sample_size, dim):
    def convert_coord(index, shape, dim):
        if dim == 2:
            return index[0] * shape[1] + index[1]
        elif dim == 3:
            return index[0] * shape[1] * shape[2] + index[1] * shape[2] + index[2]
        return 0

    nearest_neighbors = get_nearest_neighbors(dim)
    nearest_neighbors_1d = []
    for NN in nearest_neighbors:
        nearest_neighbors_1d.append(convert_coord(NN, sample_size, dim))
    
    return nearest_neighbors_1d

def get_nearest_neighbors(dim):
    if dim == 1:
        return [[-1], [1]]
    if dim == 2:
        return [[-1, 0], [0, 1], [1, 0], [0, -1]]
    elif dim == 3:
        return [[-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 0, 0], [0, 0, -1], [0, 0, 1]]
    return []



def generateSamples(algorithm, mod, dim, nOfElements, q, d_sample, d_p, d_NN1D, d_gridSize, curand_states, batchSize, shared_mem_size, d_p_layer, numLayers, threadPerBlock, seed):
    mod.get_function("initCurandStates")(curand_states, np.uint64(seed), np.int32(batchSize), grid=(batchSize,1,1), block=(1,1,1))
    
    if algorithm == 'sampleKernel':
        sampleKernel = mod.get_function("sampleKernel")
        sampleKernel(
            np.int32(dim), np.int32(nOfElements), np.float32(q), d_sample, d_p, d_NN1D, d_gridSize, curand_states, np.int32(batchSize),  np.int32(shared_mem_size),
            grid=(batchSize,1,1),
            block=(1,1,1),
            shared = shared_mem_size)
    if algorithm == 'sampleKernelV2':
        sampleKernel = mod.get_function(algorithm)
        sampleKernel(
            np.int32(dim), np.int32(nOfElements), np.float32(q), d_sample, d_p, d_NN1D, d_gridSize, np.int32(batchSize),  np.int32(shared_mem_size), np.uint64(seed),
            grid=(batchSize,1,1),
            block=(threadPerBlock,1,1),
            shared = shared_mem_size)
        
    if algorithm == 'sampleKernelNotBack':
        sampleKernel = mod.get_function("sampleKernelNotBack")
        sampleKernel(
            np.int32(dim), np.int32(nOfElements), np.float32(q), d_sample, d_p, d_NN1D, d_gridSize, curand_states, np.int32(batchSize),  np.int32(shared_mem_size), d_p_layer, numLayers,
            grid=(batchSize,1,1),
            block=(1,1,1),
            shared = shared_mem_size)         

def load_cuda_module():
    """Loads the CUDA kernel from an external file and compiles it."""
    dir = os.getcwd()
    mainDirIndex = dir.split('/').index('TumorInfiltrationModel')
    mainDir = '/'.join(dir.split('/')[:mainDirIndex+1])

    with open(os.path.join(mainDir, "sampleShell.cu"), "r") as cuda_file:
        kernel_code = cuda_file.read()

    return SourceModule(
        kernel_code,
        options=["--std=c++14", "-x", "cu", "-arch=sm_86"],
        no_extern_c=True,
    )

def allocate_and_copy_to_device(array, dtype=np.float32):
    """Allocates device memory and copies the given NumPy array to the device."""
    array = np.array(array).ravel().astype(dtype)
    d_array = cuda.mem_alloc(array.nbytes)
    cuda.memcpy_htod(d_array, array)
    return d_array

def initialize_sampling(p):
    """Prepares probability layers and sampling space."""
    p_layer = np.sort(np.unique(p))[::-1].astype(np.float32)[:-1]  # Remove zero prob layer
    numLayers = np.int32(len(p_layer))
    
    samplingSpace = (p > 0).ravel()
    sample_encoded = -1 * np.ones(p.size, dtype=np.int32)
    sample_encoded[~samplingSpace] = -2  # Mark non-sampling areas
    
    return allocate_and_copy_to_device(p), allocate_and_copy_to_device(p_layer), numLayers, samplingSpace, sample_encoded

def run_sampling(mod, d_p, q, dim, d_NN1D, gridSize, d_gridSize, numberOfSamples, algorithm, d_p_layer, numLayers, sample_encoded, randomSeed):
    """Runs the CUDA sampling kernel and returns the sampled output."""
    samplingSpace = sample_encoded == -1
    nOfElements = np.sum(samplingSpace)
    n_of_threads = 1024
    batch_size = 1024
    num_batches = (numberOfSamples // batch_size) + 1

    samples = []
    np.random.seed(randomSeed)
    for i in range(num_batches):
        currentBatchSize = min(batch_size, numberOfSamples - i * batch_size)

        d_sample = allocate_and_copy_to_device(np.tile(sample_encoded, currentBatchSize), dtype=np.int32)
        
        curand_states = cuda.mem_alloc(currentBatchSize * np.dtype(np.uintp).itemsize)
        
        shared_mem_size = 48 * 1024
        
        seed = np.random.randint(0, 1000000)
        generateSamples(algorithm, mod, dim, nOfElements, q, d_sample, d_p, d_NN1D, d_gridSize, curand_states, currentBatchSize, shared_mem_size, d_p_layer, numLayers, n_of_threads, seed)

        t0 = time.time()
        sample = np.empty(len(sample_encoded) * currentBatchSize, dtype=np.int32)
        cuda.memcpy_dtoh(sample, d_sample)
        # print(f"Time taken for copying to host: {time.time() - t0} seconds")
        samples.append(sample.reshape([currentBatchSize]+list(gridSize)))
        
        d_sample.free()
        curand_states.free()
    
    concatenated_samples = np.concatenate(samples, axis=0)
    return concatenated_samples


def run_sampling_distance(mod, d_p, q, dim, d_NN1D, gridSize, d_gridSize, numberOfSamples, algorithm, d_p_layer, numLayers, sample_encoded,  d_distance, batch_size = 1024):
    """Runs the CUDA sampling kernel and returns the sampled output."""
    samplingSpace = sample_encoded == -1
    nOfElements = np.sum(samplingSpace)
    n_of_threads = 1024

    num_batches = (numberOfSamples // batch_size) + 1

    d_sample = allocate_and_copy_to_device(np.tile(sample_encoded, batch_size), dtype=np.int32)
    shared_mem_size = 48 * 1024
    sample = np.empty(len(sample_encoded) * batch_size, dtype=np.int32)
    cuda.memcpy_dtoh(sample, d_sample)

    d_maxDistances = allocate_and_copy_to_device(np.zeros(numberOfSamples))
    curand_states = cuda.mem_alloc(batch_size * np.dtype(np.uintp).itemsize)
    t0 = time.time()
    for i in range(num_batches):
        currentBatchSize = min(batch_size, numberOfSamples - i * batch_size)
        t1 = time.time()
        
        seed = np.random.randint(0, 1000000)
        generateSamples(algorithm, mod, dim, nOfElements, q, d_sample, d_p, d_NN1D, d_gridSize, curand_states, currentBatchSize, shared_mem_size, d_p_layer, numLayers, n_of_threads, seed)
        cuda.Context.synchronize()
        # print(f"Time taken for sampleKernel execution: {time.time() - t1} seconds")
        
        t2 = time.time()
        currentIndex = np.int32(i * batch_size)
        
        mod.get_function("max_distance_per_sample")(d_sample, d_distance, d_maxDistances, np.int32(np.prod(gridSize)), np.int32(currentBatchSize), currentIndex, grid=(currentBatchSize,1,1), block=(n_of_threads,1,1), shared= n_of_threads * 4)
        cuda.Context.synchronize()
        # print(f"Time taken for max_distance_per_sample execution: {time.time() - t2} seconds")
        
    maxDistances = np.empty(numberOfSamples, dtype=np.float32)
    cuda.memcpy_dtoh(maxDistances, d_maxDistances)
    d_maxDistances.free()
    d_sample.free()
    curand_states.free()
    return maxDistances


def sampleArrayCu(p, q, numberOfSamples, algorithm='sampleKernelNotBack', randomSeed = 0):
    mod = load_cuda_module()
    d_p, d_p_layer, numLayers, samplingSpace, sample_encoded = initialize_sampling(p)
    
    dim = len(p.shape)
    d_NN1D = allocate_and_copy_to_device(get_nearest_neighbors_1d(p.shape, dim), dtype=np.int32)
    d_gridSize = allocate_and_copy_to_device(np.array(p.shape).ravel(), dtype=np.int32)

    samples = run_sampling(mod, d_p, q,dim, d_NN1D, p.shape, d_gridSize, numberOfSamples, algorithm, d_p_layer, numLayers, sample_encoded, randomSeed)
    
    margProb = np.mean(samples, axis=0)
    margProb[margProb == -2] = 0
    return samples, margProb

def sample_P_shell_Cu(p, q, distance, numberOfSamples, algorithm='sampleKernelNotBack'):
    mod = load_cuda_module()
    d_p, d_p_layer, numLayers, samplingSpace, sample_encoded = initialize_sampling(p)
    
    dim = len(p.shape)
    d_NN1D = allocate_and_copy_to_device(get_nearest_neighbors_1d(p.shape, dim), dtype=np.int32)
    d_gridSize = allocate_and_copy_to_device(np.array(p.shape).ravel(), dtype=np.int32)
    d_distance = allocate_and_copy_to_device(distance)

    maxDistances = run_sampling_distance(mod, d_p, q,dim, d_NN1D, p.shape, d_gridSize, numberOfSamples, algorithm, d_p_layer, numLayers, sample_encoded, d_distance)
    # print(maxDistances)
    return maxDistances



def plot(array,path):
    fig, ax = plt.subplots()
    im = ax.imshow(array, interpolation='none')
    fig.colorbar(im, ax=ax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis('off')  # Turn off the axis
    fig.savefig(path, bbox_inches='tight', pad_inches=0)
    plt.clf()

def reSampleArrayCpp(sample, p, F):
    gridSize = p.shape
    dim = len(gridSize)
    # reSample = copy.deepcopy(sample.ravel())
    labeledNodes = np.zeros(np.prod(gridSize), dtype= np.int32)
    
    space = p > 0
    nOfElements = np.sum(space)
    q = 1 - 1 / (nOfElements*F)
    start = randomIndexSelection(p)
    # start = tuple(np.argwhere(space)[np.random.randint(nOfElements)])
    
    startInt = convertTo1DIndex(start, gridSize)
    # sample[startInt] = random.random() < p[start]
    
    lib = loadLib()
    lib.reSampleShell.argtypes = [
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_double,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags='C_CONTIGUOUS'),
    ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
    ctypes.c_int]
    space = np.array(space, dtype=np.int32).ravel()
    sample = sample.astype(np.int32).ravel()
    # reSample = reSample.astype(np.int32).ravel()
    lib.reSampleShell(int(dim), int(nOfElements), float(q), sample, labeledNodes, np.array(p, dtype= np.float32).ravel(), int(startInt), space, np.array(gridSize, np.int32), len(space))
    return sample.reshape(gridSize)  #generation