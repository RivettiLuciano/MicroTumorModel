import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from skimage import measure
import os
import imageio
from models.shellsModel import ShellModel
import copy
import SimpleITK as sitk
from matplotlib.colors import ListedColormap

def makeDir(path):
    if not os.path.isdir(path):
        os.makedirs(path)

def npToVTKData(sitk_image, horientation):
    array = np.transpose(sitk.GetArrayFromImage(sitk_image))
    
    if horientation == 1:
        array = array[:,::-1,:]  # Reverse the z-axis (depth) -- Lung plot

    if horientation == 2:
        array = array[::-1, :, :]  # Reverse the y-axis (height) -- Prostate plot

    size = sitk_image.GetSize()
    spacing = sitk_image.GetSpacing()
    origin = sitk_image.GetOrigin()

    # Create a vtkImageData object
    vtk_image = vtk.vtkImageData()
    vtk_image.SetDimensions(array.shape)  # Set dimensions
    vtk_image.SetSpacing(spacing)                       # Set spacing
    vtk_image.SetOrigin(origin)                         # Set origin
    
    # Convert numpy array to VTK array
    flat_data_array = array.ravel(order='F')
    vtk_data_array = numpy_to_vtk(flat_data_array, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_image.GetPointData().SetScalars(vtk_data_array)
    return vtk_image


def extractSurfaceMesh(vtkImageData,value):
    # Apply the marching cubes algorithm to extract the surface mesh
    marching_cubes = vtk.vtkMarchingCubes()
    marching_cubes.SetInputData(vtkImageData)
    marching_cubes.SetValue(0, value)
    marching_cubes.Update()

    # Create a mapper and actor for the mesh
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(marching_cubes.GetOutputPort())
    mapper.ScalarVisibilityOff()
    return mapper, marching_cubes

def extractSurfaceMeshSmooth(data, iso_value):
    # Create the contour filter to extract the surface
    contour_filter = vtk.vtkMarchingCubes()
    contour_filter.SetInputData(data)
    contour_filter.SetValue(0, iso_value)
    contour_filter.Update()

    # Apply smoothing filter
    smooth_filter = vtk.vtkSmoothPolyDataFilter()
    smooth_filter.SetInputConnection(contour_filter.GetOutputPort())
    smooth_filter.SetNumberOfIterations(30)  # Adjust iterations as needed
    smooth_filter.SetRelaxationFactor(0.1)   # Controls smoothing intensity, range [0,1]
    smooth_filter.FeatureEdgeSmoothingOff()
    smooth_filter.BoundarySmoothingOn()
    smooth_filter.Update()

    # Create the mapper
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(smooth_filter.GetOutputPort())

    return mapper, smooth_filter.GetOutput()

def writeVTKfile(sampling_mc, samplingSpace_mc, path):
    # Create a multi-block dataset
    multi_block = vtk.vtkMultiBlockDataSet()

    # Add the surface mesh to the multi-block dataset
    multi_block.SetBlock(0, samplingSpace_mc.GetOutputDataObject(0))

    # Add the volume data to the multi-block dataset
    multi_block.SetBlock(1, sampling_mc.GetOutputDataObject(0))

    # Save the multi-block dataset to a VTK file
    multi_block_writer = vtk.vtkXMLMultiBlockDataWriter()
    multi_block_writer.SetFileName(path+'.vtm')
    multi_block_writer.SetInputData(multi_block)
    multi_block_writer.Write()  

def savePNG(render_window, path):
    # Capture the render as an image
    window_to_image_filter = vtk.vtkWindowToImageFilter()
    window_to_image_filter.SetInput(render_window)
    window_to_image_filter.Update()

    # Convert the image to PNG format
    png_writer = vtk.vtkPNGWriter()
    png_writer.SetFileName(path + ".png")
    png_writer.SetInputConnection(window_to_image_filter.GetOutputPort())
    png_writer.Write()

def plot3D_surface(sample, samplingSpace, GTV, path, plotPNG=True, plotSpace = False, horientation = 1):
    # Convert the numpy array to a vtkImageData object
    data_sample = npToVTKData(sample, horientation)
    data_samplingSpace = npToVTKData(samplingSpace, horientation)
    data_gtv = npToVTKData(GTV, horientation)
    

    samplingSpace_mapper, samplingSpace_mc  = extractSurfaceMesh(data_samplingSpace, 0.5)
    sampling_mapper, sampling_mc = extractSurfaceMesh(data_sample, 1)
    gtv_mapper, sampling_mc = extractSurfaceMesh(data_gtv, 0.5)
    opacity_space = 0

    if plotSpace:
        opacity_space = 0.2
    if plotPNG:
        os.environ['DISPLAY'] = ':99'
        samplingSpace_actor = vtk.vtkActor()
        samplingSpace_actor.SetMapper(samplingSpace_mapper)
        samplingSpace_actor.GetProperty().SetColor(0.1, 0.2, 0.9)  # Blue color
        samplingSpace_actor.GetProperty().SetOpacity(opacity_space)  # 50% transparency
        
        gtv_actor = vtk.vtkActor()
        gtv_actor.SetMapper(gtv_mapper)
        gtv_actor.GetProperty().SetColor(0.9, 0.1, 0.1)  # Blue color
        gtv_actor.GetProperty().SetOpacity(1)  # 50% transparency
        
        sampling_actor = vtk.vtkActor()
        sampling_actor.SetMapper(sampling_mapper)
        sampling_actor.GetProperty().SetColor(0.9, 0.9, 0.1)  
        sampling_actor.GetProperty().SetOpacity(0.5)  # 50% transparency

        # Create a renderer, render window, and interactor
        renderer = vtk.vtkRenderer()
        renderer.AddActor(samplingSpace_actor)
        renderer.AddActor(gtv_actor)
        renderer.AddActor(sampling_actor)
        renderer.SetBackground(1.0, 1.0, 1.0)  # White background  
        
        render_window = vtk.vtkRenderWindow()
        render_window.SetOffScreenRendering(1)  # Enable offscreen rendering
        render_window.AddRenderer(renderer)
        render_window.SetSize(1600, 1200)  # Example size, adjust as needed
        # # Render and interact
        render_window.Render()

        savePNG(render_window, path)
        render_window.Finalize()
        del render_window  # Ensure proper cleanup
        del renderer

def plotBackground(ax, samplingSpace, alpha = 0.2):
    # Define colormap for background (samplingSpace)
    background_cmap = ListedColormap(['lightblue', 'lightyellow'])

    # Create a binary mask for consecutive regions
    unique_vals = np.unique(samplingSpace)
    background_mask = np.zeros_like(samplingSpace)

    # Assign alternating 0/1 values to different regions
    for i, val in enumerate(unique_vals):
        background_mask[samplingSpace == val] = i % 2  # Alternates between 0 and 1

    # Plot samplingSpace as a semi-transparent background
    ax.imshow(background_mask, cmap=background_cmap, alpha=alpha, interpolation='none')



def plot2D(sample, samplingSpace = False, GTV = False, path = '', title = '', index = False):
    fig, ax = plt.subplots()

            
    if GTV is not False:
        cax = ax.imshow(sample + GTV * 2, cmap= ListedColormap(['white', 'red', 'green']), interpolation='none')
    else:
        cax = ax.imshow(sample, cmap='gray', interpolation='none')
    # fig.colorbar(cax, ax=ax)
    ax.set_xticks(np.arange(-.5, sample.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, sample.shape[0], 1), minor=True)

    plotBackground(ax, samplingSpace)

    # ax.grid(which='minor', color='red', linestyle='-', linewidth=1)
    ax.tick_params(which='minor', size=0)
    ax.tick_params(axis='both', which='major', length=0)
    shape = sample.shape
    ax.text(shape[0]//2, shape[1]//2, 'GTV', ha='center', va='center', fontsize=12, color='black')
    
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis('off')  # Turn off the axis
    if samplingSpace is not None:
        
        contours = measure.find_contours(samplingSpace>0, level=0.5) 
        radius = [(contour[:,0]**2 + contour[:,1]**2)[0] for contour in contours]
        for contour in contours:
            # if (contour[:,0]**2 + contour[:,1]**2)[0] == min(radius):
            #     continue
            ax.plot(contour[:, 1], contour[:, 0], linewidth=2, color='blue')
    # if index is not None:
    #     rect = Rectangle((index[1] - 0.5, index[0] - 0.5), 1, 1, linewidth=3, edgecolor='blue', facecolor='none')
    #     ax.add_patch(rect)
    #     rect.set_zorder(10)
    
    # if GTV is not None:
    #     contours = measure.find_contours(GTV, level=0.5) 
    #     for contour in contours:
    #         ax.plot(contour[:, 1], contour[:, 0], linewidth=2, color='blue')


    
    # ax.set_title(title)
    fig.savefig(path, bbox_inches='tight', pad_inches=0)
    plt.close(fig) 

def generate_colors(n, colormap='viridis'):
    cmap = plt.get_cmap(colormap)
    colors = [cmap(i) for i in np.linspace(0, 1, n)]
    return colors

def plotLayers(p_shell, probabilties, spacing, path, VoxelProb = None):
    fig, ax = plt.subplots()
    p_shell_sorted = np.sort(p_shell)[::-1]
    colors = generate_colors(len(p_shell_sorted))
    for i, p in enumerate(p_shell_sorted):
        if i != 0:
            continue
        if p == 0:
            p+=1e-6
        mask = probabilties >= p
        contours = measure.find_contours(mask, level=0.5) 
        for contour in contours:
            ax.plot(contour[:, 1], contour[:, 0], linewidth=2, color=colors[i])
        
        ax.plot(contour[:, 1], contour[:, 0], linewidth=2, color=colors[i], label=f'{p:.2f}')
        # if i == 0:
        #     vertical = contour[0, 1]
        # ax.text(contour[0, 0], vertical, i+1 , ha='center', va='center', fontsize=12, color='red')

    VoxelProb = probabilties
    if VoxelProb is not None:
        from matplotlib.colors import LogNorm
        VoxelProb_copy = copy.deepcopy(VoxelProb)
        min = np.min(VoxelProb[VoxelProb>0]) / 10
        VoxelProb_copy[VoxelProb_copy == 0] = min
        im = ax.imshow(VoxelProb_copy, cmap='gray', interpolation='nearest')
        # im = ax.imshow(VoxelProb_copy, cmap='gray', interpolation='nearest', norm=LogNorm(vmin=min, vmax=VoxelProb_copy.max()))
        fig.colorbar(im)
        
    indices = np.argwhere(probabilties == 1)
    centroid = indices.mean(axis=0).astype(int)
    ax.text(centroid[0], centroid[1], 'GTV', ha='center', va='center', fontsize=12, color='red')
    ax.set_xticklabels(((ax.get_xticks() - centroid[0]) * spacing[0]).astype(int))
    ax.set_yticklabels(((ax.get_yticks() - centroid[1]) * spacing[1]).astype(int))
    
    plt.title('Shell Probabilities')
    plt.xlabel('Distance Centroid [mm]')
    plt.ylabel('Distance Centroid [mm]')
    # ax.legend()
    fig.savefig(path)
    plt.close(fig)


def makeGIF(generation, path, timePerFrame = 0.1):
    makeDir(f"{path}/temp")
    intialState = np.zeros((generation[0][1].shape))
    plot2D(intialState, path=f"{path}/temp/sample_{0}.png", index=generation[0][0])
    for i in range(len(generation)):
        if i < len(generation) - 2:
            plot2D(generation[i][1], path=f"{path}/temp/sample_{i+1}.png", index=generation[i+1][0])
        else:
            plot2D(generation[i][1], path=f"{path}/temp/sample_{i+1}.png")
            
    png_files = [f"{path}/temp/sample_{i}.png" for i in range(len(generation))]
    with imageio.get_writer(f"{path}/output.gif", mode='I', duration = timePerFrame) as writer:
        for filename in png_files:
            image = imageio.imread(filename)
            writer.append_data(image)
            
def plotPixelProbabilitiesVsPShell(p, p_shell, path):
    fig, ax = plt.subplots()
    # Calculate the bin centers
    bin_centers = 0.5 * (np.array(p_shell[1:]) + np.array(p_shell[:-1]))
    bin_width = p_shell[1] - p_shell[0]
    # Create the bar plot
    fig, ax = plt.subplots()
    ax.bar(bin_centers, p, width=bin_width, edgecolor='black')
    ax.set_ylabel('Pixel Probability')
    ax.set_xlabel('Shell Probability')
    ax.invert_xaxis()
    ax.set_xticks(p_shell)
    ax.set_xticklabels([f'{edge:.1f}' for edge in p_shell])
    ax.text(-.07, -0.1, 'GTV', horizontalalignment='center', verticalalignment='bottom', fontdict={'size': 12, 'color': 'red'}, transform=ax.transAxes)
    fig.savefig(path)
    plt.clf()
    
def plotPixelProbabilitiesVsDistance(p, d_shell, path):
    fig, ax = plt.subplots()
    # Calculate the bin centers
    bin_centers = 0.5 * (np.array(d_shell[1:]) + np.array(d_shell[:-1]))
    bin_width = (np.array(d_shell[:-1])- np.array(d_shell[1:]))
    # Create the bar plot
    fig, ax = plt.subplots()
    ax.bar(bin_centers, p, width=bin_width, edgecolor='black')
    ax.set_ylabel('Pixel Probability')
    ax.set_xlabel('distance [mm]')
    ax.set_xticks(d_shell)
    ax.set_xticklabels([f'{edge:.1f}' for edge in d_shell])
    ax.text(-.07, -0.1, 'GTV', horizontalalignment='center', verticalalignment='bottom', fontdict={'size': 12, 'color': 'red'}, transform=ax.transAxes)
    fig.savefig(path)
    plt.clf()

def plotVolumeHistogram(df, output, dim, numOfSim):
    makeDir(output)
    if dim == 2:
        feature = 'area'
        units = '$mm^2$'
    if dim == 3:
        feature = 'volume'
        units = '$mm^3$'
        
    df['totalVolume_mm3'] = df['totalVolume_mm3'][df['totalVolume_mm3']!=0]
    if np.sum(df['totalVolume_mm3']) ==0:
        return

    min = df['totalVolume_mm3'][df['totalVolume_mm3']>0].min()
    max = df['totalVolume_mm3'].max()
    log_bins = np.logspace(np.log10(min), np.log10(max), 20)
    plt.hist(df['totalVolume_mm3'], bins=log_bins,edgecolor='black')
    plt.xlabel(f'Total {feature} [{units}]')
    plt.ylabel('Frequency')
    plt.xscale('log')
    plt.title(f'{feature.capitalize()} of Islets in {dim}D Samples {numOfSim} simulations')
    plt.savefig(os.path.join(output, 'volumeHistogram.png'))
    plt.close()
    
def plotDistanceHistogram(df, output, dim, numOfSim):
    makeDir(output)
    distance_columns = [col for col in df.columns if 'distance' in col]
    distance_values = df[distance_columns].values.ravel()
    distance_values = distance_values[~np.isnan(distance_values)]
    
    max_distance = int(np.ceil(np.max(distance_values)))
    bins = np.arange(0, max_distance + 2)  # +2 to include the max value itself as a bin edge
    
    plt.hist(distance_values, bins= bins, edgecolor='black')
    plt.xlabel('Distance to the GTV [mm]')
    plt.ylabel('Frequency')
    plt.title(f'Distance of Islets in {dim}D Samples {numOfSim} simulations')
    plt.savefig(os.path.join(output, 'distanceHistogram.png'))
    plt.close()

def plotNumberIsletHistogram(df, output, dim, numOfSim):
    makeDir(output)
    plt.hist(df['numberOfIslets'], bins=max(np.max(df['numberOfIslets']),1), edgecolor='black')
    plt.xlabel('Number of Islets')
    plt.ylabel('Frequency')
    plt.title(f'Number of Islets in {dim}D Samples {numOfSim} simulations')
    plt.savefig(os.path.join(output, 'numberIsletHistogram.png'))
    plt.close()
    
def plotInfiltrationModel(shellModel: ShellModel, path):
    scale = 1.3
    fontSizeAxisLabels = 24
    fig, ax = plt.subplots(figsize=(6.4 * scale, 4.8 * scale))
    x = np.linspace(0, shellModel.extention_mm, 100)
    pdf = [shellModel.pdf(d) for d in x]
    ax.plot(x, pdf, label='PDF')
    ax.set_xlabel('Distance [mm]', fontdict={'size': fontSizeAxisLabels})
    ax.set_ylabel('f', fontdict={'size': fontSizeAxisLabels})
    ax.legend(fontsize = fontSizeAxisLabels)
    ax.tick_params(axis='both', which='major', labelsize=fontSizeAxisLabels)
    plt.tight_layout()
    # plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
    fig.savefig(os.path.join(path, 'pdf.png'))
    plt.clf()
    
    probability = shellModel.probability(x)
    fig, ax = plt.subplots(figsize=(6.4 * scale, 4.8 * scale))
    ax.plot(x, probability, label='Probability')
    ax.set_xlabel('Distance [mm]', fontdict={'size': fontSizeAxisLabels})
    ax.set_ylabel('$P_{shell}$', fontdict={'size': fontSizeAxisLabels})
    ax.legend(fontsize = fontSizeAxisLabels)
    ax.tick_params(axis='both', which='major', labelsize=fontSizeAxisLabels)
    plt.tight_layout()
    # plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
    fig.savefig(os.path.join(path, 'probability.png'))
    plt.clf()
    
    