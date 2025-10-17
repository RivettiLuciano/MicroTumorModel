#include <curand_kernel.h>
#include <math.h>
#include <stdio.h>


// Kernel to initialize the random number generator states
extern "C" __global__ void initCurandStates(curandState* states, unsigned long seed, int n) {
    int idx = blockIdx.x;  // One thread per block
    if (idx < n) {
        unsigned long uniqueSeed = seed + idx;  // Unique seed per block
        curand_init(uniqueSeed, 0, 0, &states[idx]);
    }
}


__device__ float neighborInteraction(const int newNode, const float* p, const int* sample, int* nearestNeighbors, const int dim, const int gridSize) {
    float NN_interaction = 0.0f;
    int count = 0;

    // Loop through each nearest neighbor
    for (int i = 0; i < 2*dim; ++i) {  // Assuming shape[dim] gives the number of neighbors for this node
        int NN = nearestNeighbors[i];  // Get the offset for the nearest neighbor
        int sampledNode = newNode + NN;

        // Check if the sampledNode is within bounds and the sample is valid
        if (sampledNode >= 0 && sampledNode < gridSize && sample[sampledNode] >= 0) {
            // Calculate the interaction based on the probability values
            if (p[newNode] >= p[sampledNode]) {
                NN_interaction += (p[newNode] - p[sampledNode]) / (1.0f - p[sampledNode]) * (1 - sample[sampledNode]) + sample[sampledNode];
            } else {
                NN_interaction += p[newNode] / p[sampledNode] * sample[sampledNode];
            }
            count++;
        }
    }

    return NN_interaction / count;
}

__device__ int getRandomStartIndexV2(int* sample, int sampleSizeInt, curandStatePhilox4_32_10_t* localState, int sampleIdx)
{
    int startIndex = -1;
    // curandState localState = states[sampleIdx];
    while (startIndex == -1) {
        int randomIndex = curand_uniform(localState) * sampleSizeInt;
        if (sample[randomIndex] == -1) {
            startIndex = randomIndex;
        }
    }
    // states[sampleIdx] = localState;
    return startIndex;
}

__device__ int getRandomStartIndex(int* sample, int sampleSizeInt, curandState* states, int sampleIdx)
{
    int startIndex = -1;
    curandState localState = states[sampleIdx];
    while (startIndex == -1) {
        int randomIndex = curand_uniform(&localState) * sampleSizeInt;
        if (sample[randomIndex] == -1) {
            startIndex = randomIndex;
        }
    }
    states[sampleIdx] = localState;
    return startIndex;
}

// This can be improved by paralellizing in each block with different threads the sampling process. In the 2D case, the first step of the for loop only 4 NN will be sampled in the second step 8 NN will be sampled and so on. The good thing is that the NN sampling are independent of each other. We can sincronize the threads in each step of the for loop.
extern "C" __global__ void sampleKernel(
    int dim, int nOfElements, float q, int* sampleArray, float* p, int* nearestNeighbors1D, 
    int* gridSize, curandState* states, int numSamples, int memoryAllocated) 
{
    int sampleIdx = blockIdx.x;
    if (sampleIdx >= numSamples) return; 

    int sampleSizeInt = 1;
    for (int i = 0; i < dim; ++i) {
        sampleSizeInt *= gridSize[i];
    }

    int* sample = &sampleArray[sampleIdx * sampleSizeInt];
    int maxActiveNodes = int(memoryAllocated/sizeof(int));  // Estimated max nodes

    extern __shared__ int activeNodes[];

    int head = 0;
    int tail = 0;
    int activeNodesCounter = 0;
    int randStart = getRandomStartIndex(sample, sampleSizeInt, states, sampleIdx);

    curandState localState = states[sampleIdx];
    sample[randStart] = curand_uniform(&localState) < p[randStart] ? 1 : 0;
    states[sampleIdx] = localState;

    activeNodes[tail] = randStart;

    tail = (tail + 1) % maxActiveNodes;
    activeNodesCounter++;


    for (int i = 0; i < nOfElements; ++i) {
        if (activeNodesCounter == 0) break;

        int Node = activeNodes[head];

        for (int j = 0; j < dim * 2; ++j) {
            int NN = nearestNeighbors1D[j];
            int newNode = Node + NN;


            if (newNode < 0 || newNode >= sampleSizeInt || sample[newNode] != -1) continue;
            

            float p_samples = neighborInteraction(newNode, p, sample, nearestNeighbors1D, dim, sampleSizeInt);/// check the function

            curandState localState = states[sampleIdx];
            float randomValue = curand_uniform(&localState); 
            states[sampleIdx] = localState;
            sample[newNode] = (randomValue < (p_samples * q + (1.0 - q) * p[newNode])) ? 1 : 0;


            activeNodes[tail] = newNode;
            tail = (tail + 1) % maxActiveNodes;

            ++activeNodesCounter;

        }


        if (activeNodesCounter > 0) {
            head = (head + 1) % maxActiveNodes;
            --activeNodesCounter;
        }

    }
}

__device__ void addNearestNeighbor(int* activeNodes, int node, int* nearestNeighbors1D, int sampleSizeInt, int* sample, int* index, int dim){
    for (int j = 0; j < dim * 2; ++j) {
        int NN = nearestNeighbors1D[j];
        int newNode = node + NN;
        if (newNode < 0 || newNode >= sampleSizeInt || sample[newNode] != -1){
            continue;
        }
        sample[newNode] = -3;
        int pos = atomicAdd(index, 1);
        activeNodes[pos] = newNode;
    }
}

__device__ void sampleNode(int node, int* sample, float* p, int dim, int* nearestNeighbors1D, int sampleSizeInt, curandStatePhilox4_32_10_t* localState, float q, int sampleIdx){
    if (sample[node] != -3)
    {
        return;
    } 
    float p_samples = neighborInteraction(node, p, sample, nearestNeighbors1D, dim, sampleSizeInt);
    float randomValue = curand_uniform(localState); 
    sample[node] = (randomValue < (p_samples * q + (1.0 - q) * p[node])) ? 1 : 0;
}

extern "C" __global__ void sampleKernelV2(
    int dim, int nOfElements, float q, int* sampleArray, float* p, int* nearestNeighbors1D, 
    int* gridSize, int numSamples, int memoryAllocated, long int seed) 
{
    int sampleIdx = blockIdx.x;
    int uniqueIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x >= numSamples) return; 

    int sampleSizeInt = 1;
    for (int i = 0; i < dim; ++i) {
        sampleSizeInt *= gridSize[i];
    }

    int* sample = &sampleArray[blockIdx.x * sampleSizeInt];
    int maxActiveNodes = int(memoryAllocated/sizeof(int)) - 1;  // Estimated max nodes

    // extern __shared__ int activeNodes[];
    extern __shared__ int sharedMemory1[];  // Single shared memory block
    int* activeNodes = (int*)sharedMemory1;
    int* index = (int*)&activeNodes[maxActiveNodes];

    curandStatePhilox4_32_10_t localState;
    curand_init(seed + uniqueIdx, 0, 0, &localState);

    __syncthreads();

    if (threadIdx.x == 0) {
        *index = 0;
        int randStart = getRandomStartIndexV2(sample, sampleSizeInt, &localState, sampleIdx);
        sample[randStart] = curand_uniform(&localState) < p[randStart] ? 1 : 0;
        // states[sampleIdx] = localState;
        addNearestNeighbor(activeNodes, randStart, nearestNeighbors1D, sampleSizeInt, sample, index, dim);
    }
    __syncthreads();
    int activeNodesCounter = *index;
    __syncthreads();
    if (threadIdx.x == 0)
        *index = 0;
    __syncthreads();


    while (activeNodesCounter != 0) {
        int num_batches = activeNodesCounter / blockDim.x + 1;
        if (threadIdx.x == 0 && blockIdx.x == 0)
            printf("numOfThreads: %d\n", activeNodesCounter);
        for (int i = 0; i < num_batches; ++i) { // Sample with batches
            int numOfThreads = min(blockDim.x, activeNodesCounter - i * blockDim.x);



            if (threadIdx.x < numOfThreads) {
                sampleNode(activeNodes[i * blockDim.x + threadIdx.x], sample, p, dim, nearestNeighbors1D, sampleSizeInt, &localState, q, sampleIdx);
            }
        }
        __syncthreads();
        for (int i = 0; i < num_batches; ++i) { // Add nearest neighbors with batches. We should add until our activeNodes memory is saturated. 
            int numOfThreads = min(blockDim.x, activeNodesCounter - i * blockDim.x);
            if (threadIdx.x < numOfThreads) {
                addNearestNeighbor(activeNodes, activeNodes[i * blockDim.x + threadIdx.x], nearestNeighbors1D, sampleSizeInt, sample, index, dim);
            }
        }
        __syncthreads();
        activeNodesCounter = *index;
        __syncthreads();
        if (threadIdx.x == 0) {
            *index = 0;
        }
        __syncthreads();
    }

}


extern "C" __global__ void max_distance_per_sample(int *binary_images, const float *distance, 
                                       float *max_distances, int img_size, int num_images, int currentIndex) {
    int img_idx = blockIdx.x;  // Index of the binary image
    int tid = threadIdx.x;     // Thread index within the block
    int stride = blockDim.x;   // Stride for processing

    if (img_idx >= num_images) return;

    // Shared memory for reduction
    extern __shared__ float shared_max[];  // Adjust for larger thread blocks if needed
    shared_max[tid] = -1.0;

    // Start index of the image in the binary_images array
    int start_idx = img_idx * img_size;

    // Compute max distance in parallel
    for (int i = tid; i < img_size; i += stride) {
            float d = distance[i] * binary_images[start_idx + i];
            if (d > shared_max[tid]) {
                shared_max[tid] = d;
            }

            if (binary_images[start_idx + i] != -2){
                binary_images[start_idx + i] = -1;
            }
    }

    // Synchronize threads
    __syncthreads();

    // Reduction to find maximum in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = max(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }

    // Write the result for this image
    if (tid == 0) {
        max_distances[img_idx + currentIndex] = shared_max[0];
    }
}


__device__ bool nearly_equal(float a, float b, float epsilon = 1e-6f) {
    return fabsf(a - b) < epsilon;
}


__device__ float neighborInteractionNotBack(const int newNode, const float* p, const int* sample, int* nearestNeighbors, const int dim, const int gridSize, float allowedProb) {
    float NN_interaction = 0.0f;
    int count = 0;

    // Loop through each nearest neighbor
    for (int i = 0; i < 2*dim; ++i) {  // Assuming shape[dim] gives the number of neighbors for this node
        int NN = nearestNeighbors[i];  // Get the offset for the nearest neighbor
        int sampledNode = newNode + NN;
        // if (nearly_equal(p[sampledNode],allowedProb))
        // {
        //     printf("p[sampledNode]: %f\n", p[sampledNode]);
        // }
        // Check if the sampledNode is within bounds and the sample is valid
        if (sampledNode >= 0 && sampledNode < gridSize && sample[sampledNode] >= 0 && (nearly_equal(p[sampledNode],p[newNode]) || nearly_equal(p[sampledNode],allowedProb))) {
            // Calculate the interaction based on the probability values
            if (p[newNode] >= p[sampledNode]) {
                NN_interaction += (p[newNode] - p[sampledNode]) / (1.0f - p[sampledNode]) * (1 - sample[sampledNode]) + sample[sampledNode];
            } else {
                NN_interaction += p[newNode] / p[sampledNode] * sample[sampledNode];
            }
            count++;
        }
    }

    if (count == 0) return -1;
    return NN_interaction / count;
}

__device__ int findLayer(float p, float* p_layer, int numLayers)
{
    for (int i = 0; i < numLayers; ++i)
    {
        if (nearly_equal(p,p_layer[i]))
        {
            return i;
        }
    }
    printf("Error: Layer not found\n");
    printf("p: %f numLayers: %d\n", p, numLayers);
    return -1;

}

__device__ void fillTransitionLayer(float* transitionLayer, float* p_layer, int numLayers, int startLayer){
    for (int i = 0; i < numLayers; ++i)
    {
        if (i < startLayer)
            transitionLayer[i] = p_layer[i+1];
        else if (i>startLayer)
            transitionLayer[i] = p_layer[i-1];
        else
            transitionLayer[i] = 0.0;
    }
}



extern "C" __global__ void sampleKernelNotBack(
    int dim, int nOfElements, float q, int* sampleArray, float* p, int* nearestNeighbors1D, 
    int* gridSize, curandState* states, int numSamples, int memoryAllocated, float* p_layer, int numLayers) 
{
    // int sampleIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int sampleIdx = blockIdx.x;
    if (sampleIdx >= numSamples) return; 
    // if (sampleIdx >= 1) return;

    int sampleSizeInt = 1;
    for (int i = 0; i < dim; ++i) {
        sampleSizeInt *= gridSize[i];
    }

    int* sample = &sampleArray[sampleIdx * sampleSizeInt];
    int maxActiveNodes = int(memoryAllocated/sizeof(int)) - numLayers;  // Estimated max nodes

    extern __shared__ char sharedMemory[];  // Single shared memory block

    int* activeNodes = (int*)sharedMemory;
    float* transitionLayer = (float*)&activeNodes[maxActiveNodes];

    int randStart = getRandomStartIndex(sample, sampleSizeInt, states, sampleIdx);

    // if (sample[randStart]!=-1)
    // printf("randStart: %d sample[randStart]: %d\n", randStart, sample[randStart]);

    int head = 0;
    int tail = 0;
    int activeNodesCounter = 0;

    curandState localState = states[sampleIdx];
    sample[randStart] = curand_uniform(&localState) < p[randStart] ? 1 : 0;
    states[sampleIdx] = localState;

    int layer = findLayer(p[randStart], p_layer, numLayers);
    if (threadIdx.x == 0) fillTransitionLayer(transitionLayer, p_layer, numLayers, layer);
    __syncthreads();

    activeNodes[tail] = randStart;
    tail = (tail + 1) % maxActiveNodes;
    activeNodesCounter++;

    while (activeNodesCounter != 0) {
        int Node = activeNodes[head];

        for (int j = 0; j < dim * 2; ++j) {
            int NN = nearestNeighbors1D[j];
            int newNode = Node + NN;


            if (newNode < 0 || newNode >= sampleSizeInt || sample[newNode] != -1) continue;
            
            int layer = findLayer(p[newNode], p_layer, numLayers);
            float p_samples = neighborInteractionNotBack(newNode, p, sample, nearestNeighbors1D, dim, sampleSizeInt, transitionLayer[layer]);

            if (p_samples < -1e-6){
                continue;
            }

            curandState localState = states[sampleIdx];
            float randomValue = curand_uniform(&localState); 
            states[sampleIdx] = localState;
            sample[newNode] = (randomValue < (p_samples * q + (1.0 - q) * p[newNode])) ? 1 : 0;

            activeNodes[tail] = newNode;
            tail = (tail + 1) % maxActiveNodes;

            ++activeNodesCounter;

        }


        if (activeNodesCounter > 0) {
            head = (head + 1) % maxActiveNodes;
            --activeNodesCounter;
        }
    }
}